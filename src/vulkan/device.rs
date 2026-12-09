//! Vulkan device, memory allocator, buffer upload/download, and command submission.

use crate::{Error, Result};
use ash::{Entry, vk};
use std::{ffi::CStr, sync::Arc};

pub(super) fn failure(message: impl std::fmt::Display) -> Error {
    Error::Backend(format!("Vulkan: {message}"))
}

pub(super) struct VkInner {
    pub(super) _entry: Entry,
    pub(super) instance: ash::Instance,
    pub(super) device: ash::Device,
    pub(super) queue: vk::Queue,
    pub(super) command_pool: vk::CommandPool,
    pub(super) memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub(super) device_name: String,
}

impl Drop for VkInner {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

pub(super) struct Buffer {
    inner: Arc<VkInner>,
    pub(super) handle: vk::Buffer,
    memory: vk::DeviceMemory,
    pub(super) size: u64,
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            self.inner.device.destroy_buffer(self.handle, None);
            self.inner.device.free_memory(self.memory, None);
        }
    }
}

/// Persistently mapped `HOST_VISIBLE | HOST_COHERENT` transfer buffer.
/// Eliminates per-token `vkMapMemory`/`vkUnmapMemory` syscalls and bounds
/// streaming upload host staging to a single reusable buffer.
pub(super) struct MappedBuffer {
    pub(super) buf: Buffer,
    ptr: *mut u8,
}

unsafe impl Send for MappedBuffer {}
unsafe impl Sync for MappedBuffer {}

impl Drop for MappedBuffer {
    fn drop(&mut self) {
        unsafe {
            self.buf.inner.device.unmap_memory(self.buf.memory);
        }
    }
}

impl MappedBuffer {
    #[inline]
    pub(super) fn write_bytes(&mut self, dst_off: usize, src: &[u8]) {
        if src.is_empty() {
            return;
        }
        assert!(dst_off + src.len() <= self.buf.size as usize);
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.add(dst_off), src.len());
        }
    }

    #[inline]
    pub(super) fn write_i32(&mut self, src: &[i32]) {
        if src.is_empty() {
            return;
        }
        let bytes = src.len() * 4;
        assert!(bytes <= self.buf.size as usize);
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), self.ptr, bytes);
        }
    }

    #[inline]
    pub(super) fn read_i32(&self, dst: &mut [i32]) {
        if dst.is_empty() {
            return;
        }
        let bytes = dst.len() * 4;
        assert!(bytes <= self.buf.size as usize);
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr, dst.as_mut_ptr().cast::<u8>(), bytes);
        }
    }

    #[inline]
    pub(super) fn read_f32(&self, dst: &mut [f32]) {
        if dst.is_empty() {
            return;
        }
        let bytes = dst.len() * 4;
        assert!(bytes <= self.buf.size as usize);
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr, dst.as_mut_ptr().cast::<u8>(), bytes);
        }
    }
}

pub(super) struct VkContext {
    pub(super) inner: Arc<VkInner>,
    pub(super) fence: vk::Fence,
    pub(super) cmd: vk::CommandBuffer,
    pub(super) dummy: Buffer,
}

impl Drop for VkContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.inner.device.device_wait_idle();
            self.inner.device.destroy_fence(self.fence, None);
        }
    }
}

impl VkContext {
    pub(super) fn new(device_index: usize) -> Result<Self> {
        let entry = unsafe { Entry::load() }
            .map_err(|e| failure(format!("failed to load Vulkan library: {e}")))?;
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"palito")
            .api_version(vk::make_api_version(0, 1, 1, 0));
        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&create_info, None) }
            .map_err(|e| failure(format!("vkCreateInstance failed: {e}")))?;

        let physical_devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| failure(format!("vkEnumeratePhysicalDevices failed: {e}")))?;
        if physical_devices.is_empty() {
            unsafe { instance.destroy_instance(None) };
            return Err(failure("no Vulkan GPU devices found"));
        }

        // Prefer discrete GPUs first, then integrated, then others, preserving order within each class.
        let mut ranked: Vec<(u8, usize, vk::PhysicalDevice, String)> = physical_devices
            .into_iter()
            .enumerate()
            .filter_map(|(idx, pd)| {
                let props = unsafe { instance.get_physical_device_properties(pd) };
                let queues = unsafe { instance.get_physical_device_queue_family_properties(pd) };
                let has_compute = queues
                    .iter()
                    .any(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE));
                if !has_compute {
                    return None;
                }
                let rank = match props.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                    vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                    _ => 3,
                };
                let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                Some((rank, idx, pd, name))
            })
            .collect();
        ranked.sort_by_key(|&(rank, idx, _, _)| (rank, idx));
        let (_, _, physical_device, device_name) = ranked
            .into_iter()
            .nth(device_index)
            .ok_or_else(|| failure(format!("Vulkan device index {device_index} out of range")))?;

        let queue_families =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let queue_family = queue_families
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or_else(|| failure("no compute queue family on Vulkan device"))?
            as u32;

        let priorities = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];
        let device_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_info);
        let device = unsafe { instance.create_device(physical_device, &device_info, None) }
            .map_err(|e| failure(format!("vkCreateDevice failed: {e}")))?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(|e| failure(format!("vkCreateCommandPool failed: {e}")))?;

        let cmd_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { device.allocate_command_buffers(&cmd_info) }
            .map_err(|e| failure(format!("vkAllocateCommandBuffers failed: {e}")))?[0];

        let fence_info = vk::FenceCreateInfo::default();
        let fence = unsafe { device.create_fence(&fence_info, None) }
            .map_err(|e| failure(format!("vkCreateFence failed: {e}")))?;

        let inner = Arc::new(VkInner {
            _entry: entry,
            instance,
            device,
            queue,
            command_pool,
            memory_properties,
            device_name,
        });
        let dummy = Self::alloc_buffer_inner(
            &inner,
            16,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        Ok(Self {
            inner,
            fence,
            cmd,
            dummy,
        })
    }

    pub(super) fn device_name(&self) -> &str {
        &self.inner.device_name
    }

    fn find_memory_type(
        props: &vk::PhysicalDeviceMemoryProperties,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        for i in 0..props.memory_type_count {
            let ok_type = (type_bits & (1 << i)) != 0;
            let ok_flags = props.memory_types[i as usize]
                .property_flags
                .contains(required);
            if ok_type && ok_flags {
                return Some(i);
            }
        }
        None
    }

    fn alloc_buffer_inner(
        inner: &Arc<VkInner>,
        size: u64,
        usage: vk::BufferUsageFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Result<Buffer> {
        let size = size.max(4).div_ceil(4) * 4;
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let handle = unsafe { inner.device.create_buffer(&info, None) }
            .map_err(|e| failure(format!("vkCreateBuffer({size}) failed: {e}")))?;
        let reqs = unsafe { inner.device.get_buffer_memory_requirements(handle) };
        let memory_type =
            Self::find_memory_type(&inner.memory_properties, reqs.memory_type_bits, preferred)
                .or_else(|| {
                    Self::find_memory_type(
                        &inner.memory_properties,
                        reqs.memory_type_bits,
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )
                })
                .ok_or_else(|| failure("no suitable Vulkan memory type"))?;
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(memory_type);
        let memory = unsafe { inner.device.allocate_memory(&alloc_info, None) }
            .map_err(|e| {
                unsafe { inner.device.destroy_buffer(handle, None) };
                failure(format!("vkAllocateMemory({}) failed: {e}", reqs.size))
            })?;
        unsafe { inner.device.bind_buffer_memory(handle, memory, 0) }.map_err(|e| {
            unsafe {
                inner.device.destroy_buffer(handle, None);
                inner.device.free_memory(memory, None);
            }
            failure(format!("vkBindBufferMemory failed: {e}"))
        })?;
        Ok(Buffer {
            inner: inner.clone(),
            handle,
            memory,
            size,
        })
    }

    /// Allocates a device-local storage buffer with 16 zeroed tail-padding bytes so
    /// unaligned `u32` reads near the end of packed blocks remain strictly in-bounds.
    /// `buf.size` reflects the logical 4-byte-aligned payload size for accounting.
    fn alloc_device_padded(&self, logical_bytes: u64) -> Result<(Buffer, u64)> {
        let logical = logical_bytes.max(4).div_ceil(4) * 4;
        let phys = logical + 16;
        let mut buf = Self::alloc_buffer_inner(
            &self.inner,
            phys,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        buf.size = logical;
        Ok((buf, phys))
    }

    pub(super) fn alloc_zeros(&self, size: u64) -> Result<Buffer> {
        let (buf, phys) = self.alloc_device_padded(size)?;
        self.submit_one_shot(|device, cmd| unsafe {
            device.cmd_fill_buffer(cmd, buf.handle, 0, phys, 0);
        })?;
        Ok(buf)
    }

    pub(super) fn alloc_mapped(&self, size: u64) -> Result<MappedBuffer> {
        let size = size.max(4).div_ceil(4) * 4;
        let buf = Self::alloc_buffer_inner(
            &self.inner,
            size,
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let ptr = unsafe {
            self.inner
                .device
                .map_memory(buf.memory, 0, buf.size, vk::MemoryMapFlags::empty())
                .map_err(|e| failure(format!("vkMapMemory failed: {e}")))?
                as *mut u8
        };
        unsafe {
            std::ptr::write_bytes(ptr, 0, buf.size as usize);
        }
        Ok(MappedBuffer { buf, ptr })
    }

    /// Streams `data` into a new `DEVICE_LOCAL` buffer using a bounded `staging` buffer.
    pub(super) fn upload_bytes_streaming(
        &self,
        staging: &mut MappedBuffer,
        data: &[u8],
    ) -> Result<Buffer> {
        let (dst, phys) = self.alloc_device_padded(data.len() as u64)?;
        let tail_start = (data.len() as u64) & !3u64;
        self.submit_one_shot(|device, cmd| unsafe {
            device.cmd_fill_buffer(cmd, dst.handle, tail_start, phys - tail_start, 0);
        })?;
        let chunk_cap = staging.buf.size as usize;
        let mut copied = 0usize;
        while copied < data.len() {
            let chunk = (data.len() - copied).min(chunk_cap);
            staging.write_bytes(0, &data[copied..copied + chunk]);
            self.submit_one_shot(|device, cmd| unsafe {
                let region = [vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(copied as u64)
                    .size(chunk as u64)];
                device.cmd_copy_buffer(cmd, staging.buf.handle, dst.handle, &region);
            })?;
            copied += chunk;
        }
        Ok(dst)
    }

    /// Streams `length` bytes produced chunk-by-chunk into a new `DEVICE_LOCAL` buffer
    /// without allocating full-tensor host memory.
    pub(super) fn upload_chunks_streaming(
        &self,
        staging: &mut MappedBuffer,
        host_scratch: &mut [u8],
        length: usize,
        chunk_granularity: usize,
        mut fill_chunk: impl FnMut(&mut [u8]) -> Result<()>,
    ) -> Result<Buffer> {
        let (dst, phys) = self.alloc_device_padded(length as u64)?;
        let tail_start = (length as u64) & !3u64;
        self.submit_one_shot(|device, cmd| unsafe {
            device.cmd_fill_buffer(cmd, dst.handle, tail_start, phys - tail_start, 0);
        })?;
        let max_cap = host_scratch.len().min(staging.buf.size as usize);
        let gran = chunk_granularity.max(1);
        let step = ((max_cap / gran).max(1)) * gran;
        let mut copied = 0usize;
        while copied < length {
            let chunk = (length - copied).min(step);
            let slice = &mut host_scratch[..chunk];
            fill_chunk(slice)?;
            staging.write_bytes(0, slice);
            self.submit_one_shot(|device, cmd| unsafe {
                let region = [vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(copied as u64)
                    .size(chunk as u64)];
                device.cmd_copy_buffer(cmd, staging.buf.handle, dst.handle, &region);
            })?;
            copied += chunk;
        }
        Ok(dst)
    }

    #[cfg(test)]
    pub(super) fn upload_bytes(&self, data: &[u8]) -> Result<Buffer> {
        let mut staging = self.alloc_mapped((data.len() as u64).clamp(4096, 8 << 20))?;
        self.upload_bytes_streaming(&mut staging, data)
    }

    pub(super) fn submit_one_shot(
        &self,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<()> {
        let device = &self.inner.device;
        unsafe {
            device
                .reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| failure(format!("vkResetCommandBuffer failed: {e}")))?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            device
                .begin_command_buffer(self.cmd, &begin)
                .map_err(|e| failure(format!("vkBeginCommandBuffer failed: {e}")))?;
            record(device, self.cmd);
            device
                .end_command_buffer(self.cmd)
                .map_err(|e| failure(format!("vkEndCommandBuffer failed: {e}")))?;
            device
                .reset_fences(&[self.fence])
                .map_err(|e| failure(format!("vkResetFences failed: {e}")))?;
            let cmds = [self.cmd];
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
            device
                .queue_submit(self.inner.queue, &submit, self.fence)
                .map_err(|e| failure(format!("vkQueueSubmit failed: {e}")))?;
            device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(|e| failure(format!("vkWaitForFences failed: {e}")))?;
        }
        Ok(())
    }
}
