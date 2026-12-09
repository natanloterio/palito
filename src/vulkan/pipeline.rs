//! WGSL -> SPIR-V shader compilation via `naga` and Vulkan compute pipeline management.

use super::device::{Buffer, VkInner, failure};
use crate::Result;
use ash::vk::{self, Handle};
use std::{
    collections::HashMap,
    ffi::CString,
    sync::{Arc, Mutex},
};

const SHADER_SOURCE: &str = include_str!("shaders.wgsl");

const ENTRY_POINTS: &[&str] = &[
    "embedding",
    "embedding_batch",
    "rmsnorm",
    "rmsnorm_batch",
    "residual_rmsnorm",
    "residual_rmsnorm_batch",
    "matvec",
    "matmul_batch",
    "add_row_bias",
    "add_row_bias_batch",
    "head_norm",
    "head_norm_batch",
    "rotary",
    "rotary_batch",
    "rotary_kv_cache",
    "rotary_kv_cache_batch",
    "cache_kv",
    "cache_kv_batch",
    "attention",
    "attention_split",
    "attention_reduce",
    "attention_batch",
    "swiglu",
    "residual",
    "scale_vec",
    "softcap",
    "router",
    "combine_experts",
    "combine_experts_rmsnorm",
    "copy_last_token",
    "argmax_partials",
    "argmax_final",
    "plt1_r1_enter",
    "plt1_r1_exit",
    "plt1_prep_input",
    "plt1_swiglu_prep",
    "plt1_hyb_matmul",
    "plt1_hyb_matmul_batch",
    "plt1_splitk_reduce",
];

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct PushParams {
    pub p: [u32; 8],
    pub f: [f32; 4],
}

impl PushParams {
    pub(super) fn as_bytes(&self) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                (self as *const Self).cast::<u8>(),
                std::mem::size_of::<Self>(),
            )
        }
    }
}

const POOL_CHUNK_SETS: u32 = 2048;

struct DescriptorCache {
    pools: Vec<vk::DescriptorPool>,
    current_used: u32,
    pool_cap: u32,
    sets: HashMap<[(u64, u64); 6], vk::DescriptorSet>,
}

pub(super) struct Pipelines {
    inner: Arc<VkInner>,
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    pub(super) layout: vk::PipelineLayout,
    cache: Mutex<DescriptorCache>,
    pipelines: HashMap<&'static str, vk::Pipeline>,
}

impl Drop for Pipelines {
    fn drop(&mut self) {
        unsafe {
            let device = &self.inner.device;
            let _ = device.device_wait_idle();
            for &pipeline in self.pipelines.values() {
                device.destroy_pipeline(pipeline, None);
            }
            if let Ok(cache) = self.cache.lock() {
                for &pool in &cache.pools {
                    device.destroy_descriptor_pool(pool, None);
                }
            }
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_shader_module(self.module, None);
        }
    }
}

pub(super) fn parse_and_validate_wgsl() -> Result<(naga::Module, naga::valid::ModuleInfo)> {
    let wgsl = naga::front::wgsl::parse_str(SHADER_SOURCE)
        .map_err(|e| failure(format!("WGSL parse error: {}", e.emit_to_string(SHADER_SOURCE))))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::PUSH_CONSTANT,
    );
    let module_info = validator
        .validate(&wgsl)
        .map_err(|e| failure(format!("WGSL validation error: {e}")))?;
    Ok((wgsl, module_info))
}

impl Pipelines {
    pub(super) fn compile(inner: Arc<VkInner>, initial_sets: u32) -> Result<Self> {
        let (wgsl, module_info) = parse_and_validate_wgsl()?;
        let spv_options = naga::back::spv::Options {
            lang_version: (1, 3),
            flags: naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE,
            ..Default::default()
        };
        let words = naga::back::spv::write_vec(&wgsl, &module_info, &spv_options, None)
            .map_err(|e| failure(format!("SPIR-V codegen error: {e}")))?;

        let device = &inner.device;
        let shader_info = vk::ShaderModuleCreateInfo::default().code(&words);
        let module = unsafe { device.create_shader_module(&shader_info, None) }
            .map_err(|e| failure(format!("vkCreateShaderModule failed: {e}")))?;

        let bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = (0..6u32)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let set_layout = unsafe { device.create_descriptor_set_layout(&set_layout_info, None) }
            .map_err(|e| failure(format!("vkCreateDescriptorSetLayout failed: {e}")))?;

        let push_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<PushParams>() as u32)];
        let set_layouts = [set_layout];
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_range);
        let layout = unsafe { device.create_pipeline_layout(&layout_info, None) }
            .map_err(|e| failure(format!("vkCreatePipelineLayout failed: {e}")))?;

        let pool_cap = initial_sets.max(POOL_CHUNK_SETS);
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(pool_cap * 6)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(pool_cap)
            .pool_sizes(&pool_sizes);
        let descriptor_pool = unsafe { device.create_descriptor_pool(&pool_info, None) }
            .map_err(|e| failure(format!("vkCreateDescriptorPool failed: {e}")))?;

        let mut pipelines = HashMap::with_capacity(ENTRY_POINTS.len());
        for &name in ENTRY_POINTS {
            let cname = CString::new(name).unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(&cname);
            let info = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout)];
            let pipeline = unsafe {
                device.create_compute_pipelines(vk::PipelineCache::null(), &info, None)
            }
            .map_err(|(_, e)| failure(format!("vkCreateComputePipelines({name}) failed: {e}")))?[0];
            pipelines.insert(name, pipeline);
        }

        Ok(Self {
            inner,
            module,
            set_layout,
            layout,
            cache: Mutex::new(DescriptorCache {
                pools: vec![descriptor_pool],
                current_used: 0,
                pool_cap,
                sets: HashMap::with_capacity(pool_cap as usize),
            }),
            pipelines,
        })
    }

    /// Clears cached descriptor sets (only needed in unit tests that destroy/recreate buffers).
    #[cfg(test)]
    pub(super) fn reset_descriptors(&self) -> Result<()> {
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| failure("poisoned descriptor cache"))?;
        cache.sets.clear();
        for (idx, &pool) in cache.pools.iter().enumerate() {
            unsafe {
                self.inner
                    .device
                    .reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty())
                    .map_err(|e| failure(format!("vkResetDescriptorPool failed: {e}")))?;
                if idx > 0 {
                    self.inner.device.destroy_descriptor_pool(pool, None);
                }
            }
        }
        cache.pools.truncate(1);
        cache.current_used = 0;
        Ok(())
    }

    fn get_or_create_set(&self, buffers: [&Buffer; 6]) -> Result<vk::DescriptorSet> {
        let key: [(u64, u64); 6] =
            std::array::from_fn(|i| (buffers[i].handle.as_raw(), buffers[i].size));
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| failure("poisoned descriptor cache"))?;
        if let Some(&set) = cache.sets.get(&key) {
            return Ok(set);
        }
        let device = &self.inner.device;
        if cache.current_used >= cache.pool_cap {
            let cap = cache.pool_cap;
            let pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(cap * 6)];
            let pool_info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(cap)
                .pool_sizes(&pool_sizes);
            let new_pool = unsafe { device.create_descriptor_pool(&pool_info, None) }
                .map_err(|e| failure(format!("vkCreateDescriptorPool(grow) failed: {e}")))?;
            cache.pools.push(new_pool);
            cache.current_used = 0;
        }
        let active_pool = *cache.pools.last().expect("at least one descriptor pool");
        let layouts = [self.set_layout];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(active_pool)
            .set_layouts(&layouts);
        let set = unsafe { device.allocate_descriptor_sets(&alloc_info) }
            .map_err(|e| failure(format!("vkAllocateDescriptorSets failed: {e}")))?[0];
        cache.current_used += 1;

        let infos: [vk::DescriptorBufferInfo; 6] = std::array::from_fn(|i| {
            vk::DescriptorBufferInfo::default()
                .buffer(buffers[i].handle)
                .offset(0)
                .range(buffers[i].size)
        });
        let writes: [vk::WriteDescriptorSet<'_>; 6] = std::array::from_fn(|i| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&infos[i]))
        });
        unsafe {
            device.update_descriptor_sets(&writes, &[]);
        }
        cache.sets.insert(key, set);
        Ok(set)
    }

    #[inline]
    pub(super) fn barrier(&self, cmd: vk::CommandBuffer) {
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        unsafe {
            self.inner.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_with_bound(
        &self,
        cmd: vk::CommandBuffer,
        bound_pipeline: &mut Option<vk::Pipeline>,
        name: &str,
        buffers: [&Buffer; 6],
        params: PushParams,
        grid: (u32, u32, u32),
        emit_barrier: bool,
    ) -> Result<()> {
        let device = &self.inner.device;
        let pipeline = *self
            .pipelines
            .get(name)
            .ok_or_else(|| failure(format!("unknown Vulkan pipeline {name}")))?;
        let set = self.get_or_create_set(buffers)?;
        unsafe {
            if *bound_pipeline != Some(pipeline) {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                *bound_pipeline = Some(pipeline);
            }
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[set],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                params.as_bytes(),
            );
            device.cmd_dispatch(cmd, grid.0, grid.1, grid.2);
        }
        if emit_barrier {
            self.barrier(cmd);
        }
        Ok(())
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch(
        &self,
        cmd: vk::CommandBuffer,
        name: &str,
        buffers: [&Buffer; 6],
        params: PushParams,
        grid: (u32, u32, u32),
    ) -> Result<()> {
        let mut bound = None;
        self.dispatch_with_bound(cmd, &mut bound, name, buffers, params, grid, true)
    }
}
