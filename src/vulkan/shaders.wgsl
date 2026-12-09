// Palito Vulkan compute shaders (WGSL -> SPIR-V via naga).
// Supports all 14 GGUF formats: F32 (0), F16 (1), Q4_0 (2), Q4_1 (3), Q5_0 (6),
// Q5_1 (7), Q8_0 (8), Q2_K (10), Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14),
// IQ4_NL (20), BF16 (30), plus native .palito (PLT1 HYB Q=5) execution.

struct Params {
    p0: u32,
    p1: u32,
    p2: u32,
    p3: u32,
    p4: u32,
    p5: u32,
    p6: u32,
    p7: u32,
    f0: f32,
    f1: f32,
    f2: f32,
    f3: f32,
}

var<push_constant> pc: Params;

@group(0) @binding(0) var<storage, read> buf_w: array<u32>;
@group(0) @binding(1) var<storage, read> buf_a: array<f32>;
@group(0) @binding(2) var<storage, read> buf_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> buf_c: array<f32>;
@group(0) @binding(4) var<storage, read_write> buf_d: array<f32>;
@group(0) @binding(5) var<storage, read_write> buf_i: array<i32>;

var<workgroup> shared_f32: array<f32, 256>;
var<workgroup> shared_i32: array<i32, 256>;
var<workgroup> shared_v4: array<vec4<f32>, 256>;
var<workgroup> attn_m: array<f32, 8>;
var<workgroup> attn_l: array<f32, 8>;
var<workgroup> shared_scratch: array<f32, 2048>;
var<workgroup> shared_lut: array<vec2<f32>, 32>;

fn read_u8(byte_off: u32) -> u32 {
    let word = buf_w[byte_off >> 2u];
    return (word >> ((byte_off & 3u) * 8u)) & 0xffu;
}

fn read_i8(byte_off: u32) -> i32 {
    let v = read_u8(byte_off);
    return select(i32(v), i32(v) - 256, v >= 128u);
}

// Fast single-load u16 read when byte_off is 2-byte aligned (true for all f16/bf16 scales).
fn read_u16_even(byte_off: u32) -> u32 {
    return (buf_w[byte_off >> 2u] >> ((byte_off & 2u) * 8u)) & 0xffffu;
}

fn read_u16(byte_off: u32) -> u32 {
    if ((byte_off & 1u) == 0u) {
        return read_u16_even(byte_off);
    }
    let lo = read_u8(byte_off);
    let hi = read_u8(byte_off + 1u);
    return lo | (hi << 8u);
}

fn read_u32_unaligned(byte_off: u32) -> u32 {
    let shift = (byte_off & 3u) * 8u;
    let idx = byte_off >> 2u;
    if (shift == 0u) {
        return buf_w[idx];
    }
    return (buf_w[idx] >> shift) | (buf_w[idx + 1u] << ((32u - shift) & 31u));
}

fn half_to_f32(bits: u32) -> f32 {
    return unpack2x16float(bits & 0xffffu).x;
}

fn bf16_to_f32(bits: u32) -> f32 {
    return bitcast<f32>((bits & 0xffffu) << 16u);
}

// IQ4_NL 16-entry signed codebook:
// [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
fn iq4_nl_lookup(code: u32) -> f32 {
    let grp = code >> 2u;
    var word = 0x71594535u;
    if (grp == 0u) {
        word = 0xBFAD9881u;
    } else if (grp == 1u) {
        word = 0xF6EADDCFu;
    } else if (grp == 2u) {
        word = 0x26190D01u;
    }
    let b = (word >> ((code & 3u) * 8u)) & 0xffu;
    return f32(select(i32(b), i32(b) - 256, b >= 128u));
}

fn decode_weight(kind: u32, elem: u32) -> f32 {
    if (kind == 0u) {
        return bitcast<f32>(buf_w[elem]);
    }
    if (kind == 1u) {
        return half_to_f32(read_u16_even(elem * 2u));
    }
    if (kind == 30u) {
        return bf16_to_f32(read_u16_even(elem * 2u));
    }
    if (kind == 2u) {
        // Q4_0: 18 bytes per 32 elements (2B f16 scale + 16B nibbles).
        let base = (elem >> 5u) * 18u;
        let i = elem & 31u;
        let d = half_to_f32(read_u16_even(base));
        let q = i32((read_u8(base + 2u + (i & 15u)) >> (4u * (i >> 4u))) & 15u) - 8;
        return d * f32(q);
    }
    if (kind == 3u) {
        // Q4_1: 20 bytes per 32 elements (2B f16 scale + 2B f16 min + 16B nibbles).
        let base = (elem >> 5u) * 20u;
        let i = elem & 31u;
        let d = half_to_f32(read_u16_even(base));
        let m = half_to_f32(read_u16_even(base + 2u));
        let q = (read_u8(base + 4u + (i & 15u)) >> (4u * (i >> 4u))) & 15u;
        return d * f32(q) + m;
    }
    if (kind == 6u) {
        // Q5_0: 22 bytes per 32 elements (2B f16 scale + 4B qh + 16B qs).
        let base = (elem >> 5u) * 22u;
        let i = elem & 31u;
        let high = read_u32_unaligned(base + 2u);
        let low = (read_u8(base + 6u + (i & 15u)) >> (4u * (i >> 4u))) & 15u;
        let q = i32(low | (((high >> i) & 1u) << 4u)) - 16;
        return half_to_f32(read_u16_even(base)) * f32(q);
    }
    if (kind == 7u) {
        // Q5_1: 24 bytes per 32 elements (2B f16 scale + 2B f16 min + 4B qh + 16B qs).
        let base = (elem >> 5u) * 24u;
        let i = elem & 31u;
        let d = half_to_f32(read_u16_even(base));
        let m = half_to_f32(read_u16_even(base + 2u));
        let high = read_u32_unaligned(base + 4u);
        let low = (read_u8(base + 8u + (i & 15u)) >> (4u * (i >> 4u))) & 15u;
        let q = low | (((high >> i) & 1u) << 4u);
        return d * f32(q) + m;
    }
    if (kind == 8u) {
        // Q8_0: 34 bytes per 32 elements (2B f16 scale + 32 i8 values).
        let base = (elem >> 5u) * 34u;
        let i = elem & 31u;
        let d = half_to_f32(read_u16_even(base));
        return d * f32(read_i8(base + 2u + i));
    }
    if (kind == 10u) {
        // Q2_K: 84 bytes per 256 elements (16B scales + 64B qs + 2B d + 2B dmin).
        let base = (elem >> 8u) * 84u;
        let i = elem & 255u;
        let d = half_to_f32(read_u16_even(base + 80u));
        let dm = half_to_f32(read_u16_even(base + 82u));
        let grp = read_u8(base + (i >> 4u));
        let shift = 2u * ((i & 127u) >> 5u);
        let q = (read_u8(base + 16u + (i >> 7u) * 32u + (i & 31u)) >> shift) & 3u;
        return d * f32(grp & 15u) * f32(q) - dm * f32(grp >> 4u);
    }
    if (kind == 11u) {
        // Q3_K: 110 bytes per 256 elements (32B hmask + 64B qs + 12B scales + 2B d).
        let base = (elem >> 8u) * 110u;
        let i = elem & 255u;
        let d = half_to_f32(read_u16_even(base + 108u));
        let grp = i >> 4u;
        let low_sc = (read_u8(base + 96u + (grp & 7u)) >> (4u * (grp >> 3u))) & 15u;
        let hi_sc = (read_u8(base + 104u + (grp & 3u)) >> (2u * (grp >> 2u))) & 3u;
        let mult = i32(low_sc | (hi_sc << 4u)) - 32;
        let shift = i >> 5u;
        let low = (read_u8(base + 32u + (i >> 7u) * 32u + (i & 31u)) >> (2u * (shift & 3u))) & 3u;
        let hbit = (read_u8(base + (i & 31u)) >> shift) & 1u;
        let q = i32(low) - select(4, 0, hbit != 0u);
        return d * f32(mult) * f32(q);
    }
    if (kind == 12u || kind == 13u) {
        // Q4_K (144 B) or Q5_K (176 B) per 256 elements.
        let blk = elem >> 8u;
        let i = elem & 255u;
        let stride = select(176u, 144u, kind == 12u);
        let base = blk * stride;
        let d = half_to_f32(read_u16_even(base));
        let dm = half_to_f32(read_u16_even(base + 2u));
        let s_base = base + 4u;
        let g = i >> 5u;
        var scale: u32;
        var minimum: u32;
        if (g < 4u) {
            scale = read_u8(s_base + g) & 63u;
            minimum = read_u8(s_base + g + 4u) & 63u;
        } else {
            let s_hi = read_u8(s_base + g + 4u);
            let s_lo = read_u8(s_base + g - 4u);
            let m_lo = read_u8(s_base + g);
            scale = (s_hi & 15u) | ((s_lo >> 6u) << 4u);
            minimum = (s_hi >> 4u) | ((m_lo >> 6u) << 4u);
        }
        let low_off = select(48u, 16u, kind == 12u);
        let q_byte = read_u8(base + low_off + (i >> 6u) * 32u + (i & 31u));
        var q = (q_byte >> (4u * (g & 1u))) & 15u;
        if (kind == 13u) {
            let qh = (read_u8(base + 16u + (i & 31u)) >> g) & 1u;
            q = q | (qh << 4u);
        }
        return d * f32(scale) * f32(q) - dm * f32(minimum);
    }
    if (kind == 20u) {
        // IQ4_NL: 18 bytes per 32 elements (2B f16 scale + 16B 4-bit codebook indices).
        let base = (elem >> 5u) * 18u;
        let i = elem & 31u;
        let d = half_to_f32(read_u16_even(base));
        let code = (read_u8(base + 2u + (i & 15u)) >> (4u * (i >> 4u))) & 15u;
        return d * iq4_nl_lookup(code);
    }
    if (kind == 42u) {
        // Q2_0: 18 bytes per 64 elements (2B f16 scale + 16B 2-bit codes in {0,1,2,3} -> {-1,0,+1,+2}).
        let base = (elem >> 6u) * 18u;
        let i = elem & 63u;
        let d = half_to_f32(read_u16_even(base));
        let q = i32((read_u8(base + 2u + (i >> 2u)) >> (2u * (i & 3u))) & 3u) - 1;
        return d * f32(q);
    }
    // Q6_K (kind == 14): 210 bytes per 256 elements.
    let blk = elem >> 8u;
    let i = elem & 255u;
    let base = blk * 210u;
    let h = i >> 7u;
    let lane = i & 31u;
    let quarter = (i & 127u) >> 5u;
    let low_byte = read_u8(base + h * 64u + lane + (quarter & 1u) * 32u);
    let low = (low_byte >> (4u * (quarter >> 1u))) & 15u;
    let hi_byte = read_u8(base + 128u + h * 32u + lane);
    let high = (hi_byte >> (2u * quarter)) & 3u;
    let q = i32(low | (high << 4u)) - 32;
    let sc = read_i8(base + 192u + (i >> 4u));
    let d = half_to_f32(read_u16_even(base + 208u));
    return d * f32(sc) * f32(q);
}

fn workgroup_sum(tid: u32, val: f32) -> f32 {
    shared_f32[tid] = val;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            shared_f32[tid] = shared_f32[tid] + shared_f32[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let res = shared_f32[0];
    workgroupBarrier();
    return res;
}

// 32-lane sub-group sum inside a 256-thread workgroup (8 independent warps).
fn lane32_sum(tid: u32, lane: u32, val: f32) -> f32 {
    shared_f32[tid] = val;
    workgroupBarrier();
    if (lane < 16u) { shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 2u]; }
    workgroupBarrier();
    if (lane == 0u) { shared_f32[tid] = shared_f32[tid] + shared_f32[tid + 1u]; }
    workgroupBarrier();
    let res = shared_f32[tid & ~31u];
    workgroupBarrier();
    return res;
}

fn lane32_sum_v4(tid: u32, lane: u32, val: vec4<f32>) -> vec4<f32> {
    shared_v4[tid] = val;
    workgroupBarrier();
    if (lane < 16u) { shared_v4[tid] = shared_v4[tid] + shared_v4[tid + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { shared_v4[tid] = shared_v4[tid] + shared_v4[tid + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { shared_v4[tid] = shared_v4[tid] + shared_v4[tid + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { shared_v4[tid] = shared_v4[tid] + shared_v4[tid + 2u]; }
    workgroupBarrier();
    if (lane == 0u) { shared_v4[tid] = shared_v4[tid] + shared_v4[tid + 1u]; }
    workgroupBarrier();
    let res = shared_v4[tid & ~31u];
    workgroupBarrier();
    return res;
}

// Fast packed row dot product for 32 lanes (1 warp) over a single row.
fn packed_row_dot(kind: u32, row_elem: u32, width: u32, x_base: u32, lane: u32) -> f32 {
    var acc = 0.0;
    if (kind == 12u && (width & 255u) == 0u) {
        let chunk = lane >> 3u;
        let sub = lane & 7u;
        let g_lo = chunk * 2u;
        let g_hi = g_lo + 1u;
        let num_blocks = width >> 8u;
        let row_blk = row_elem >> 8u;
        for (var b = 0u; b < num_blocks; b = b + 1u) {
            let base = (row_blk + b) * 144u;
            let dd = buf_w[base >> 2u];
            let d = half_to_f32(dd & 0xffffu);
            let dm = half_to_f32(dd >> 16u);
            let s0 = buf_w[(base >> 2u) + 1u];
            let s1 = buf_w[(base >> 2u) + 2u];
            let s2 = buf_w[(base >> 2u) + 3u];
            let sh_lo = (g_lo & 3u) * 8u;
            let lo0 = (s0 >> sh_lo) & 255u;
            let mid0 = (s1 >> sh_lo) & 255u;
            let hi0 = (s2 >> sh_lo) & 255u;
            let sc0 = select((hi0 & 15u) | ((lo0 >> 6u) << 4u), lo0 & 63u, g_lo < 4u);
            let mn0 = select((hi0 >> 4u) | ((mid0 >> 6u) << 4u), mid0 & 63u, g_lo < 4u);
            let sh_hi = (g_hi & 3u) * 8u;
            let lo1 = (s0 >> sh_hi) & 255u;
            let mid1 = (s1 >> sh_hi) & 255u;
            let hi1 = (s2 >> sh_hi) & 255u;
            let sc1 = select((hi1 & 15u) | ((lo1 >> 6u) << 4u), lo1 & 63u, g_hi < 4u);
            let mn1 = select((hi1 >> 4u) | ((mid1 >> 6u) << 4u), mid1 & 63u, g_hi < 4u);
            let ds0 = d * f32(sc0);
            let ms0 = dm * f32(mn0);
            let ds1 = d * f32(sc1);
            let ms1 = dm * f32(mn1);
            let qw = buf_w[(base + 16u + chunk * 32u + sub * 4u) >> 2u];
            let xb0 = x_base + (b << 8u) + g_lo * 32u + sub * 4u;
            let xb1 = x_base + (b << 8u) + g_hi * 32u + sub * 4u;
            for (var k = 0u; k < 4u; k = k + 1u) {
                let byte_v = (qw >> (k * 8u)) & 255u;
                acc = acc + (ds0 * f32(byte_v & 15u) - ms0) * buf_a[xb0 + k];
                acc = acc + (ds1 * f32(byte_v >> 4u) - ms1) * buf_a[xb1 + k];
            }
        }
        return acc;
    }
    if (kind == 13u && (width & 255u) == 0u) {
        let chunk = lane >> 3u;
        let sub = lane & 7u;
        let g_lo = chunk * 2u;
        let g_hi = g_lo + 1u;
        let num_blocks = width >> 8u;
        let row_blk = row_elem >> 8u;
        for (var b = 0u; b < num_blocks; b = b + 1u) {
            let base = (row_blk + b) * 176u;
            let dd = buf_w[base >> 2u];
            let d = half_to_f32(dd & 0xffffu);
            let dm = half_to_f32(dd >> 16u);
            let s0 = buf_w[(base >> 2u) + 1u];
            let s1 = buf_w[(base >> 2u) + 2u];
            let s2 = buf_w[(base >> 2u) + 3u];
            let sh_lo = (g_lo & 3u) * 8u;
            let lo0 = (s0 >> sh_lo) & 255u;
            let mid0 = (s1 >> sh_lo) & 255u;
            let hi0 = (s2 >> sh_lo) & 255u;
            let sc0 = select((hi0 & 15u) | ((lo0 >> 6u) << 4u), lo0 & 63u, g_lo < 4u);
            let mn0 = select((hi0 >> 4u) | ((mid0 >> 6u) << 4u), mid0 & 63u, g_lo < 4u);
            let sh_hi = (g_hi & 3u) * 8u;
            let lo1 = (s0 >> sh_hi) & 255u;
            let mid1 = (s1 >> sh_hi) & 255u;
            let hi1 = (s2 >> sh_hi) & 255u;
            let sc1 = select((hi1 & 15u) | ((lo1 >> 6u) << 4u), lo1 & 63u, g_hi < 4u);
            let mn1 = select((hi1 >> 4u) | ((mid1 >> 6u) << 4u), mid1 & 63u, g_hi < 4u);
            let ds0 = d * f32(sc0);
            let ms0 = dm * f32(mn0);
            let ds1 = d * f32(sc1);
            let ms1 = dm * f32(mn1);
            let qw = buf_w[(base + 48u + chunk * 32u + sub * 4u) >> 2u];
            let qhw = buf_w[(base + 16u + sub * 4u) >> 2u];
            let xb0 = x_base + (b << 8u) + g_lo * 32u + sub * 4u;
            let xb1 = x_base + (b << 8u) + g_hi * 32u + sub * 4u;
            for (var k = 0u; k < 4u; k = k + 1u) {
                let byte_v = (qw >> (k * 8u)) & 255u;
                let h_byte = (qhw >> (k * 8u)) & 255u;
                let q0 = (byte_v & 15u) | (((h_byte >> g_lo) & 1u) << 4u);
                let q1 = (byte_v >> 4u) | (((h_byte >> g_hi) & 1u) << 4u);
                acc = acc + (ds0 * f32(q0) - ms0) * buf_a[xb0 + k];
                acc = acc + (ds1 * f32(q1) - ms1) * buf_a[xb1 + k];
            }
        }
        return acc;
    }
    if (kind == 14u && (width & 255u) == 0u) {
        let h = lane >> 4u;
        let col = (lane & 15u) * 2u;
        let num_blocks = width >> 8u;
        let row_blk = row_elem >> 8u;
        for (var b = 0u; b < num_blocks; b = b + 1u) {
            let base = (row_blk + b) * 210u;
            let d = half_to_f32(read_u16_even(base + 208u));
            let lo0 = read_u16_even(base + h * 64u + col);
            let lo1 = read_u16_even(base + h * 64u + 32u + col);
            let hi = read_u16_even(base + 128u + h * 32u + col);
            let xb = x_base + (b << 8u) + h * 128u + col;
            for (var quarter = 0u; quarter < 4u; quarter = quarter + 1u) {
                let low = select(lo0, lo1, (quarter & 1u) != 0u);
                let grp = h * 8u + quarter * 2u + (col >> 4u);
                let sc_i8 = read_i8(base + 192u + grp);
                let ds = d * f32(sc_i8);
                let lsh = (quarter >> 1u) * 4u;
                let hsh = quarter * 2u;
                let q0 = i32(((low >> lsh) & 15u) | (((hi >> hsh) & 3u) << 4u)) - 32;
                let q1 = i32(((low >> (8u + lsh)) & 15u) | (((hi >> (8u + hsh)) & 3u) << 4u)) - 32;
                acc = acc + ds * (f32(q0) * buf_a[xb + quarter * 32u] + f32(q1) * buf_a[xb + quarter * 32u + 1u]);
            }
        }
        return acc;
    }
    if (kind == 8u && (width & 31u) == 0u) {
        let num_blocks = width >> 5u;
        let row_blk = row_elem >> 5u;
        let sub = lane >> 3u;
        let elem = (lane & 7u) * 4u;
        var b = sub;
        loop {
            if (b >= num_blocks) { break; }
            let base = (row_blk + b) * 34u;
            let d = half_to_f32(read_u16_even(base));
            let qw = read_u32_unaligned(base + 2u + elem);
            let xb = x_base + (b << 5u) + elem;
            let b0 = qw & 255u;
            let b1 = (qw >> 8u) & 255u;
            let b2 = (qw >> 16u) & 255u;
            let b3 = (qw >> 24u) & 255u;
            let q0 = select(i32(b0), i32(b0) - 256, b0 >= 128u);
            let q1 = select(i32(b1), i32(b1) - 256, b1 >= 128u);
            let q2 = select(i32(b2), i32(b2) - 256, b2 >= 128u);
            let q3 = select(i32(b3), i32(b3) - 256, b3 >= 128u);
            acc = acc + d * (
                f32(q0) * buf_a[xb]
                + f32(q1) * buf_a[xb + 1u]
                + f32(q2) * buf_a[xb + 2u]
                + f32(q3) * buf_a[xb + 3u]
            );
            b = b + 4u;
        }
        return acc;
    }
    if (kind == 2u && (width & 31u) == 0u) {
        // Q4_0: 8 lanes per 32-element block (2 bytes = 4 nibbles/lane), 4 blocks/step.
        let num_blocks = width >> 5u;
        let row_blk = row_elem >> 5u;
        let sub = lane >> 3u;
        let pair = (lane & 7u) * 2u;
        var b = sub;
        loop {
            if (b >= num_blocks) { break; }
            let base = (row_blk + b) * 18u;
            let d = half_to_f32(read_u16_even(base));
            let packed = read_u16_even(base + 2u + pair);
            let xb = x_base + (b << 5u) + pair;
            let q0 = i32(packed & 15u) - 8;
            let q1 = i32((packed >> 8u) & 15u) - 8;
            let q2 = i32((packed >> 4u) & 15u) - 8;
            let q3 = i32((packed >> 12u) & 15u) - 8;
            acc = acc + d * (
                f32(q0) * buf_a[xb]
                + f32(q1) * buf_a[xb + 1u]
                + f32(q2) * buf_a[xb + 16u]
                + f32(q3) * buf_a[xb + 17u]
            );
            b = b + 4u;
        }
        return acc;
    }
    if ((kind == 1u || kind == 30u) && (width & 1u) == 0u && (row_elem & 1u) == 0u) {
        // F16 / BF16: 1 u32 load = 2 elements per lane (64 elements/step).
        var i = lane * 2u;
        loop {
            if (i >= width) { break; }
            let w = buf_w[(row_elem + i) >> 1u];
            if (kind == 1u) {
                let p = unpack2x16float(w);
                acc = acc + p.x * buf_a[x_base + i] + p.y * buf_a[x_base + i + 1u];
            } else {
                let v0 = bitcast<f32>((w & 0xffffu) << 16u);
                let v1 = bitcast<f32>(w & 0xffff0000u);
                acc = acc + v0 * buf_a[x_base + i] + v1 * buf_a[x_base + i + 1u];
            }
            i = i + 64u;
        }
        return acc;
    }
    var i = lane;
    loop {
        if (i >= width) { break; }
        acc = acc + decode_weight(kind, row_elem + i) * buf_a[x_base + i];
        i = i + 32u;
    }
    return acc;
}

// p0 = token_id, p1 = width, p2 = kind
@compute @workgroup_size(256)
fn embedding(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let width = pc.p1;
    if (i < width) {
        buf_c[i] = decode_weight(pc.p2, pc.p0 * width + i);
    }
}

// buf_a = x, buf_w = norm weight (f32), buf_c = y; p0 = width, p1 = in_off, p2 = out_off, f0 = epsilon
@compute @workgroup_size(256)
fn rmsnorm(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let width = pc.p0;
    let in_off = pc.p1;
    let out_off = pc.p2;
    var sum = 0.0;
    var i = tid;
    loop {
        if (i >= width) { break; }
        let v = buf_a[in_off + i];
        sum = sum + v * v;
        i = i + 256u;
    }
    let total = workgroup_sum(tid, sum);
    let inv = inverseSqrt(total / f32(width) + pc.f0);
    i = tid;
    loop {
        if (i >= width) { break; }
        buf_c[out_off + i] = buf_a[in_off + i] * inv * bitcast<f32>(buf_w[i]);
        i = i + 256u;
    }
}

// Fused residual + rmsnorm: buf_d[x_off + i] += buf_a[delta_off + i], then buf_c[out_off + i] = rmsnorm(buf_d, buf_w)
// p0 = width, p1 = x_off, p2 = delta_off, p3 = out_off, f0 = epsilon
@compute @workgroup_size(256)
fn residual_rmsnorm(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let width = pc.p0;
    let x_off = pc.p1;
    let d_off = pc.p2;
    let out_off = pc.p3;
    var sum = 0.0;
    var i = tid;
    loop {
        if (i >= width) { break; }
        let xi = buf_d[x_off + i] + buf_a[d_off + i];
        buf_d[x_off + i] = xi;
        sum = sum + xi * xi;
        i = i + 256u;
    }
    let total = workgroup_sum(tid, sum);
    let inv = inverseSqrt(total / f32(width) + pc.f0);
    i = tid;
    loop {
        if (i >= width) { break; }
        buf_c[out_off + i] = buf_d[x_off + i] * inv * bitcast<f32>(buf_w[i]);
        i = i + 256u;
    }
}

// Batched fused residual + rmsnorm: grid = (n, 1, 1); p0 = width, f0 = epsilon
@compute @workgroup_size(256)
fn residual_rmsnorm_batch(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let width = pc.p0;
    let base = wg.x * width;
    var sum = 0.0;
    var i = tid;
    loop {
        if (i >= width) { break; }
        let xi = buf_d[base + i] + buf_a[base + i];
        buf_d[base + i] = xi;
        sum = sum + xi * xi;
        i = i + 256u;
    }
    let total = workgroup_sum(tid, sum);
    let inv = inverseSqrt(total / f32(width) + pc.f0);
    i = tid;
    loop {
        if (i >= width) { break; }
        buf_c[base + i] = buf_d[base + i] * inv * bitcast<f32>(buf_w[i]);
        i = i + 256u;
    }
}

// buf_w = weight, buf_a = x, buf_c = y, buf_i = expert ids
// 8 rows per 256-thread workgroup (32 lanes per row).
// workgroup_id.x = row / 8, workgroup_id.y = selected
// p0 = kind, p1 = width, p2 = rows, p3 = moe, p4 = batched, p5 = x_tok_off, p6 = y_tok_off
@compute @workgroup_size(256)
fn matvec(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let warp = tid >> 5u;
    let lane = tid & 31u;
    let row = wg.x * 8u + warp;
    let selected = wg.y;
    let kind = pc.p0;
    let width = pc.p1;
    let rows = pc.p2;
    let expert = select(0u, u32(buf_i[selected]), pc.p3 != 0u);
    let x_base = pc.p5 + select(0u, selected * width, pc.p4 != 0u);
    var sum = 0.0;
    if (row < rows) {
        let row_elem = (expert * rows + row) * width;
        sum = packed_row_dot(kind, row_elem, width, x_base, lane);
    }
    let total = lane32_sum(tid, lane, sum);
    if (lane == 0u && row < rows) {
        buf_c[pc.p6 + selected * rows + row] = total;
    }
}

// buf_c += bitcast<f32>(buf_w); p0 = width
@compute @workgroup_size(256)
fn add_row_bias(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < pc.p0) {
        buf_c[i] = buf_c[i] + bitcast<f32>(buf_w[i]);
    }
}

// In-place per-head (or full-vector) RMSNorm on buf_c using buf_w (f32).
// workgroup_id.x = head; p0 = norm_width, f0 = epsilon
@compute @workgroup_size(256)
fn head_norm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let dim = pc.p0;
    let base = wg.x * dim;
    var sum = 0.0;
    var i = tid;
    loop {
        if (i >= dim) { break; }
        let v = buf_c[base + i];
        sum = sum + v * v;
        i = i + 256u;
    }
    let total = workgroup_sum(tid, sum);
    let inv = inverseSqrt(total / f32(dim) + pc.f0);
    i = tid;
    loop {
        if (i >= dim) { break; }
        buf_c[base + i] = buf_c[base + i] * inv * bitcast<f32>(buf_w[i]);
        i = i + 256u;
    }
}

// In-place RoPE on buf_c (optional factors in buf_b when p5 != 0).
// p0 = size, p1 = dim, p2 = position, p3 = neox, p4 = rotary_dim, p5 = has_factors
// f0 = rope_base, f1 = attn_factor
@compute @workgroup_size(256)
fn rotary(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    let size = pc.p0;
    let dim = pc.p1;
    let rotated = pc.p4;
    let half = rotated >> 1u;
    let num_heads = size / dim;
    if (p >= num_heads * half) { return; }
    let pair = p % half;
    let head = p / half;
    let a = head * dim + select(2u * pair, pair, pc.p3 != 0u);
    let b = select(a + 1u, a + half, pc.p3 != 0u);
    var angle = f32(pc.p2) * pow(pc.f0, -f32(2u * pair) / f32(rotated));
    if (pc.p5 != 0u) {
        angle = angle / buf_b[pair];
    }
    let s = sin(angle) * pc.f1;
    let c = cos(angle) * pc.f1;
    let u = buf_c[a];
    let v = buf_c[b];
    buf_c[a] = u * c - v * s;
    buf_c[b] = u * s + v * c;
}

// Fused K-RoPE + KV cache write (runs in parallel with rotary(q)!).
// buf_a = k (read-only), buf_b = v (read-only), buf_w = factors (bitcast f32),
// buf_c = keys_cache, buf_d = values_cache
// p0 = kw, p1 = dim, p2 = position, p3 = neox, p4 = rotary_dim, p5 = has_factors
// f0 = rope_base, f1 = attn_factor
@compute @workgroup_size(256)
fn rotary_kv_cache(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let kw = pc.p0;
    if (i >= kw) { return; }
    let dst = pc.p2 * kw + i;
    buf_d[dst] = buf_b[i];
    let dim = pc.p1;
    let rotated = pc.p4;
    let in_head = i % dim;
    if (in_head >= rotated) {
        buf_c[dst] = buf_a[i];
        return;
    }
    let head_base = (i / dim) * dim;
    let half = rotated >> 1u;
    let neox = pc.p3 != 0u;
    let is_second = select((in_head & 1u) != 0u, in_head >= half, neox);
    let pair = select(in_head >> 1u, select(in_head, in_head - half, in_head >= half), neox);
    let a = head_base + select(2u * pair, pair, neox);
    let b = select(a + 1u, a + half, neox);
    var angle = f32(pc.p2) * pow(pc.f0, -f32(2u * pair) / f32(rotated));
    if (pc.p5 != 0u) {
        angle = angle / bitcast<f32>(buf_w[pair]);
    }
    let s = sin(angle) * pc.f1;
    let c = cos(angle) * pc.f1;
    let u = buf_a[a];
    let v = buf_a[b];
    buf_c[dst] = select(u * c - v * s, u * s + v * c, is_second);
}

// Batched fused K-RoPE + KV cache write: grid = (ceil(kw / 256), n, 1)
@compute @workgroup_size(256)
fn rotary_kv_cache_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let t = gid.y;
    let kw = pc.p0;
    if (i >= kw) { return; }
    let src_base = t * kw;
    let dst = (pc.p2 + t) * kw + i;
    buf_d[dst] = buf_b[src_base + i];
    let dim = pc.p1;
    let rotated = pc.p4;
    let in_head = i % dim;
    if (in_head >= rotated) {
        buf_c[dst] = buf_a[src_base + i];
        return;
    }
    let head_base = src_base + (i / dim) * dim;
    let half = rotated >> 1u;
    let neox = pc.p3 != 0u;
    let is_second = select((in_head & 1u) != 0u, in_head >= half, neox);
    let pair = select(in_head >> 1u, select(in_head, in_head - half, in_head >= half), neox);
    let a = head_base + select(2u * pair, pair, neox);
    let b = select(a + 1u, a + half, neox);
    var angle = f32(pc.p2 + t) * pow(pc.f0, -f32(2u * pair) / f32(rotated));
    if (pc.p5 != 0u) {
        angle = angle / bitcast<f32>(buf_w[pair]);
    }
    let s = sin(angle) * pc.f1;
    let c = cos(angle) * pc.f1;
    let u = buf_a[a];
    let v = buf_a[b];
    buf_c[dst] = select(u * c - v * s, u * s + v * c, is_second);
}

// buf_a = k, buf_b = v, buf_c = keys_cache, buf_d = values_cache
// p0 = kv_width, p1 = position
@compute @workgroup_size(256)
fn cache_kv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let kw = pc.p0;
    if (i < kw) {
        let off = pc.p1 * kw + i;
        buf_c[off] = buf_a[i];
        buf_d[off] = buf_b[i];
    }
}

// 8-warp parallel online-softmax attention over [t_start, t_end) for one query head (dim <= 256).
// Returns (global_max, global_sum) and leaves merged unnormalized o[0..dim] in shared_f32[tid].
fn attention_8warp_range(
    tid: u32,
    q_off: u32,
    kv_head: u32,
    kv_heads: u32,
    dim: u32,
    t_start: u32,
    t_end: u32,
    q_scale: f32,
    softcap_val: f32,
) -> vec2<f32> {
    let warp = tid >> 5u;
    let lane = tid & 31u;

    var q0 = 0.0; var q1 = 0.0; var q2 = 0.0; var q3 = 0.0;
    var q4 = 0.0; var q5 = 0.0; var q6 = 0.0; var q7 = 0.0;
    if (lane < dim)        { q0 = buf_a[q_off + lane] * q_scale; }
    if (lane + 32u < dim)  { q1 = buf_a[q_off + lane + 32u] * q_scale; }
    if (lane + 64u < dim)  { q2 = buf_a[q_off + lane + 64u] * q_scale; }
    if (lane + 96u < dim)  { q3 = buf_a[q_off + lane + 96u] * q_scale; }
    if (lane + 128u < dim) { q4 = buf_a[q_off + lane + 128u] * q_scale; }
    if (lane + 160u < dim) { q5 = buf_a[q_off + lane + 160u] * q_scale; }
    if (lane + 192u < dim) { q6 = buf_a[q_off + lane + 192u] * q_scale; }
    if (lane + 224u < dim) { q7 = buf_a[q_off + lane + 224u] * q_scale; }

    var o0 = 0.0; var o1 = 0.0; var o2 = 0.0; var o3 = 0.0;
    var o4 = 0.0; var o5 = 0.0; var o6 = 0.0; var o7 = 0.0;
    var max_s = -3.402823466e+38;
    var sum_exp = 0.0;

    var t_base = t_start;
    loop {
        if (t_base >= t_end) { break; }
        let t = t_base + warp;
        let valid = t < t_end;
        let kv_base = (t * kv_heads + kv_head) * dim;
        var dot_part = 0.0;
        if (valid) {
            if (lane < dim)        { dot_part = dot_part + q0 * buf_b[kv_base + lane]; }
            if (lane + 32u < dim)  { dot_part = dot_part + q1 * buf_b[kv_base + lane + 32u]; }
            if (lane + 64u < dim)  { dot_part = dot_part + q2 * buf_b[kv_base + lane + 64u]; }
            if (lane + 96u < dim)  { dot_part = dot_part + q3 * buf_b[kv_base + lane + 96u]; }
            if (lane + 128u < dim) { dot_part = dot_part + q4 * buf_b[kv_base + lane + 128u]; }
            if (lane + 160u < dim) { dot_part = dot_part + q5 * buf_b[kv_base + lane + 160u]; }
            if (lane + 192u < dim) { dot_part = dot_part + q6 * buf_b[kv_base + lane + 192u]; }
            if (lane + 224u < dim) { dot_part = dot_part + q7 * buf_b[kv_base + lane + 224u]; }
        }
        var score = lane32_sum(tid, lane, dot_part);
        if (valid) {
            if (softcap_val > 0.0) {
                score = softcap_val * tanh(score / softcap_val);
            }
            let new_max = max(max_s, score);
            let rescale = exp(max_s - new_max);
            let p = exp(score - new_max);
            sum_exp = sum_exp * rescale + p;
            if (lane < dim)        { o0 = o0 * rescale + p * bitcast<f32>(buf_w[kv_base + lane]); }
            if (lane + 32u < dim)  { o1 = o1 * rescale + p * bitcast<f32>(buf_w[kv_base + lane + 32u]); }
            if (lane + 64u < dim)  { o2 = o2 * rescale + p * bitcast<f32>(buf_w[kv_base + lane + 64u]); }
            if (lane + 96u < dim)  { o3 = o3 * rescale + p * bitcast<f32>(buf_w[kv_base + lane + 96u]); }
            if (lane + 128u < dim) { o4 = o4 * rescale + p * bitcast<f32>(buf_w[kv_base + lane + 128u]); }
            if (lane + 160u < dim) { o5 = o5 * rescale + p * bitcast<f32>(buf_w[kv_base + lane + 160u]); }
            if (lane + 192u < dim) { o6 = o6 * rescale + p * bitcast<f32>(buf_w[kv_base + lane + 192u]); }
            if (lane + 224u < dim) { o7 = o7 * rescale + p * bitcast<f32>(buf_w[kv_base + lane + 224u]); }
            max_s = new_max;
        }
        t_base = t_base + 8u;
    }

    if (lane == 0u) {
        attn_m[warp] = max_s;
        attn_l[warp] = sum_exp;
    }
    workgroupBarrier();

    var global_max = -3.402823466e+38;
    for (var w = 0u; w < 8u; w = w + 1u) {
        if (attn_l[w] > 0.0) {
            global_max = max(global_max, attn_m[w]);
        }
    }
    var global_sum = 0.0;
    for (var w = 0u; w < 8u; w = w + 1u) {
        let lw = attn_l[w];
        if (lw > 0.0) {
            global_sum = global_sum + lw * exp(attn_m[w] - global_max);
        }
    }

    let w_scale = select(0.0, exp(max_s - global_max), sum_exp > 0.0);
    let w_off = warp * 256u;
    shared_scratch[w_off + lane]        = o0 * w_scale;
    shared_scratch[w_off + lane + 32u]  = o1 * w_scale;
    shared_scratch[w_off + lane + 64u]  = o2 * w_scale;
    shared_scratch[w_off + lane + 96u]  = o3 * w_scale;
    shared_scratch[w_off + lane + 128u] = o4 * w_scale;
    shared_scratch[w_off + lane + 160u] = o5 * w_scale;
    shared_scratch[w_off + lane + 192u] = o6 * w_scale;
    shared_scratch[w_off + lane + 224u] = o7 * w_scale;
    workgroupBarrier();

    var total_o = 0.0;
    if (tid < dim) {
        for (var w = 0u; w < 8u; w = w + 1u) {
            total_o = total_o + shared_scratch[w * 256u + tid];
        }
    }
    shared_f32[tid] = total_o;
    workgroupBarrier();
    return vec2<f32>(global_max, global_sum);
}

// Single-split 8-warp causal GQA/MHA attention (dim <= 256).
// buf_a = q, buf_b = keys_cache, buf_w = values_cache (bitcast f32), buf_c = attended
// workgroup_id.x = head; p0 = dim, p1 = heads, p2 = kv_heads, p3 = count, p4 = window
// f0 = scale, f1 = softcap
@compute @workgroup_size(256)
fn attention(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head = wg.x;
    let tid = lid.x;
    let dim = pc.p0;
    let heads = pc.p1;
    let kv_heads = pc.p2;
    let count = pc.p3;
    let window = pc.p4;
    let kv_head = head / (heads / kv_heads);
    let start = select(0u, count - window, window > 0u && count > window);
    let ml = attention_8warp_range(tid, head * dim, kv_head, kv_heads, dim, start, count, pc.f0, pc.f1);
    if (tid < dim) {
        buf_c[head * dim + tid] = select(0.0, shared_f32[tid] / ml.y, ml.y > 0.0);
    }
}

// Split-KV causal attention stage 1: grid = (heads, splits, 1)
// p0 = dim, p1 = heads, p2 = kv_heads, p3 = count, p4 = window, p5 = kv_per_split, p6 = splits
@compute @workgroup_size(256)
fn attention_split(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head = wg.x;
    let split = wg.y;
    let tid = lid.x;
    let dim = pc.p0;
    let heads = pc.p1;
    let kv_heads = pc.p2;
    let count = pc.p3;
    let window = pc.p4;
    let kv_per_split = pc.p5;
    let splits = pc.p6;
    let kv_head = head / (heads / kv_heads);
    let start = select(0u, count - window, window > 0u && count > window);
    let t_start = min(count, start + split * kv_per_split);
    let t_end = min(count, t_start + kv_per_split);

    let ml = attention_8warp_range(tid, head * dim, kv_head, kv_heads, dim, t_start, t_end, pc.f0, pc.f1);
    let out_base = (head * splits + split) * (2u + dim);
    if (tid == 0u) {
        buf_c[out_base] = ml.x;
        buf_c[out_base + 1u] = ml.y;
    }
    if (tid < dim) {
        buf_c[out_base + 2u + tid] = shared_f32[tid];
    }
}

// Split-KV causal attention stage 2: grid = (heads, 1, 1)
// buf_a = attn_partials, buf_c = attended; p0 = dim, p1 = splits
@compute @workgroup_size(256)
fn attention_reduce(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head = wg.x;
    let tid = lid.x;
    let dim = pc.p0;
    let splits = pc.p1;
    let stride = 2u + dim;
    let head_base = head * splits * stride;

    if (tid < dim) {
        var global_max = -3.402823466e+38;
        for (var s = 0u; s < splits; s = s + 1u) {
            let l_s = buf_a[head_base + s * stride + 1u];
            if (l_s > 0.0) {
                global_max = max(global_max, buf_a[head_base + s * stride]);
            }
        }
        var global_sum = 0.0;
        var acc_o = 0.0;
        for (var s = 0u; s < splits; s = s + 1u) {
            let p_off = head_base + s * stride;
            let l_s = buf_a[p_off + 1u];
            if (l_s > 0.0) {
                let w = exp(buf_a[p_off] - global_max);
                global_sum = global_sum + l_s * w;
                acc_o = acc_o + buf_a[p_off + 2u + tid] * w;
            }
        }
        buf_c[head * dim + tid] = select(0.0, acc_o / global_sum, global_sum > 0.0);
    }
}

// buf_c = silu(buf_c) * buf_a (or geglu when p1 != 0); p0 = count, p1 = geglu
@compute @workgroup_size(256)
fn swiglu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < pc.p0) {
        let g = buf_c[i];
        var act: f32;
        if (pc.p1 != 0u) {
            act = 0.5 * g * (1.0 + tanh(0.7978846 * g * (1.0 + 0.044715 * g * g)));
        } else {
            act = g / (1.0 + exp(-g));
        }
        buf_c[i] = act * buf_a[i];
    }
}

// buf_c[p1 + i] += buf_a[p2 + i]; p0 = count, p1 = c_off, p2 = a_off
@compute @workgroup_size(256)
fn residual(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < pc.p0) {
        buf_c[pc.p1 + i] = buf_c[pc.p1 + i] + buf_a[pc.p2 + i];
    }
}

// buf_c *= f0; p0 = count, f0 = scale (Gemma embedding scale)
@compute @workgroup_size(256)
fn scale_vec(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < pc.p0) {
        buf_c[i] = buf_c[i] * pc.f0;
    }
}

// buf_c = f0 * tanh(buf_c / f0); p0 = count, f0 = cap (Gemma final softcap)
@compute @workgroup_size(256)
fn softcap(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < pc.p0) {
        buf_c[i] = pc.f0 * tanh(buf_c[i] / pc.f0);
    }
}

// Top-k MoE router: buf_a = router logits, buf_i = selected ids, buf_c = probabilities
// p0 = experts, p1 = used, p2 = full_softmax
@compute @workgroup_size(256)
fn router(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let experts = pc.p0;
    let used = pc.p1;
    let full_softmax = pc.p2 != 0u;
    if (tid != 0u) { return; }

    var max_val = -3.402823466e+38;
    for (var e = 0u; e < experts; e = e + 1u) {
        max_val = max(max_val, buf_a[e]);
    }
    var full_denom = 0.0;
    if (full_softmax) {
        for (var e = 0u; e < experts; e = e + 1u) {
            full_denom = full_denom + exp(buf_a[e] - max_val);
        }
    }
    for (var s = 0u; s < used; s = s + 1u) {
        var best_v = -3.402823466e+38;
        var best_i = 0u;
        for (var e = 0u; e < experts; e = e + 1u) {
            var taken = false;
            for (var p = 0u; p < s; p = p + 1u) {
                if (u32(buf_i[p]) == e) { taken = true; }
            }
            if (!taken) {
                let v = buf_a[e];
                if (v > best_v) {
                    best_v = v;
                    best_i = e;
                }
            }
        }
        buf_i[s] = i32(best_i);
        buf_c[s] = best_v;
    }
    if (full_softmax) {
        for (var s = 0u; s < used; s = s + 1u) {
            buf_c[s] = exp(buf_c[s] - max_val) / full_denom;
        }
    } else {
        var top_max = buf_c[0];
        for (var s = 1u; s < used; s = s + 1u) {
            top_max = max(top_max, buf_c[s]);
        }
        var denom = 0.0;
        for (var s = 0u; s < used; s = s + 1u) {
            let e = exp(buf_c[s] - top_max);
            buf_c[s] = e;
            denom = denom + e;
        }
        for (var s = 0u; s < used; s = s + 1u) {
            buf_c[s] = buf_c[s] / denom;
        }
    }
}

// Batched token embedding: buf_i[0..n] = token IDs, buf_c[t * width + i] = embedding.
// grid = (ceil(width / 256), n, 1); p0 = width, p1 = kind
@compute @workgroup_size(256)
fn embedding_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let t = gid.y;
    let width = pc.p0;
    if (i < width) {
        let tok = u32(buf_i[t]);
        buf_c[t * width + i] = decode_weight(pc.p1, tok * width + i);
    }
}

// Batched RMSNorm: grid = (n, 1, 1); p0 = width, f0 = epsilon
@compute @workgroup_size(256)
fn rmsnorm_batch(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let width = pc.p0;
    let base = wg.x * width;
    var sum = 0.0;
    var i = tid;
    loop {
        if (i >= width) { break; }
        let v = buf_a[base + i];
        sum = sum + v * v;
        i = i + 256u;
    }
    let total = workgroup_sum(tid, sum);
    let inv = inverseSqrt(total / f32(width) + pc.f0);
    i = tid;
    loop {
        if (i >= width) { break; }
        buf_c[base + i] = buf_a[base + i] * inv * bitcast<f32>(buf_w[i]);
        i = i + 256u;
    }
}

// Batched matmul: 8 rows x 8 tokens per workgroup (decodes each weight block ONCE for 8 tokens!).
// grid = (ceil(rows / 8), ceil(tokens / 8), 1)
// p0 = kind, p1 = width, p2 = rows, p3 = tokens
@compute @workgroup_size(256)
fn matmul_batch(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let warp = tid >> 5u;
    let lane = tid & 31u;
    let row = wg.x * 8u + warp;
    let t0 = wg.y * 8u;
    let kind = pc.p0;
    let width = pc.p1;
    let rows = pc.p2;
    let tokens = pc.p3;
    let n = min(8u, tokens - t0);
    var acc_lo = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var acc_hi = vec4<f32>(0.0, 0.0, 0.0, 0.0);

    if (row < rows) {
        let row_elem = row * width;
        let x0 = t0 * width;
        let x1 = select(x0, (t0 + 1u) * width, n > 1u);
        let x2 = select(x0, (t0 + 2u) * width, n > 2u);
        let x3 = select(x0, (t0 + 3u) * width, n > 3u);
        let x4 = select(x0, (t0 + 4u) * width, n > 4u);
        let x5 = select(x0, (t0 + 5u) * width, n > 5u);
        let x6 = select(x0, (t0 + 6u) * width, n > 6u);
        let x7 = select(x0, (t0 + 7u) * width, n > 7u);
        let has_hi = n > 4u;

        if ((kind == 12u || kind == 13u) && (width & 255u) == 0u) {
            let chunk = lane >> 3u;
            let sub = lane & 7u;
            let g_lo = chunk * 2u;
            let g_hi = g_lo + 1u;
            let num_blocks = width >> 8u;
            let row_blk = row_elem >> 8u;
            let stride = select(176u, 144u, kind == 12u);
            let low_off = select(48u, 16u, kind == 12u);
            for (var b = 0u; b < num_blocks; b = b + 1u) {
                let base = (row_blk + b) * stride;
                let dd = buf_w[base >> 2u];
                let d = half_to_f32(dd & 0xffffu);
                let dm = half_to_f32(dd >> 16u);
                let s0 = buf_w[(base >> 2u) + 1u];
                let s1 = buf_w[(base >> 2u) + 2u];
                let s2 = buf_w[(base >> 2u) + 3u];
                let sh_lo = (g_lo & 3u) * 8u;
                let lo0 = (s0 >> sh_lo) & 255u;
                let mid0 = (s1 >> sh_lo) & 255u;
                let hi0 = (s2 >> sh_lo) & 255u;
                let sc0 = select((hi0 & 15u) | ((lo0 >> 6u) << 4u), lo0 & 63u, g_lo < 4u);
                let mn0 = select((hi0 >> 4u) | ((mid0 >> 6u) << 4u), mid0 & 63u, g_lo < 4u);
                let sh_hi = (g_hi & 3u) * 8u;
                let lo1 = (s0 >> sh_hi) & 255u;
                let mid1 = (s1 >> sh_hi) & 255u;
                let hi1 = (s2 >> sh_hi) & 255u;
                let sc1 = select((hi1 & 15u) | ((lo1 >> 6u) << 4u), lo1 & 63u, g_hi < 4u);
                let mn1 = select((hi1 >> 4u) | ((mid1 >> 6u) << 4u), mid1 & 63u, g_hi < 4u);
                let ds0 = d * f32(sc0);
                let ms0 = dm * f32(mn0);
                let ds1 = d * f32(sc1);
                let ms1 = dm * f32(mn1);
                let qw = buf_w[(base + low_off + chunk * 32u + sub * 4u) >> 2u];
                var qhw = 0u;
                if (kind == 13u) {
                    qhw = buf_w[(base + 16u + sub * 4u) >> 2u];
                }
                let off0 = (b << 8u) + g_lo * 32u + sub * 4u;
                let off1 = (b << 8u) + g_hi * 32u + sub * 4u;
                for (var k = 0u; k < 4u; k = k + 1u) {
                    let byte_v = (qw >> (k * 8u)) & 255u;
                    var q0 = byte_v & 15u;
                    var q1 = byte_v >> 4u;
                    if (kind == 13u) {
                        let hb = (qhw >> (k * 8u)) & 255u;
                        q0 = q0 | (((hb >> g_lo) & 1u) << 4u);
                        q1 = q1 | (((hb >> g_hi) & 1u) << 4u);
                    }
                    let w0 = ds0 * f32(q0) - ms0;
                    let w1 = ds1 * f32(q1) - ms1;
                    let c0 = off0 + k;
                    let c1 = off1 + k;
                    let a_lo0 = vec4<f32>(buf_a[x0 + c0], buf_a[x1 + c0], buf_a[x2 + c0], buf_a[x3 + c0]);
                    let a_lo1 = vec4<f32>(buf_a[x0 + c1], buf_a[x1 + c1], buf_a[x2 + c1], buf_a[x3 + c1]);
                    acc_lo = acc_lo + w0 * a_lo0 + w1 * a_lo1;
                    if (has_hi) {
                        let a_hi0 = vec4<f32>(buf_a[x4 + c0], buf_a[x5 + c0], buf_a[x6 + c0], buf_a[x7 + c0]);
                        let a_hi1 = vec4<f32>(buf_a[x4 + c1], buf_a[x5 + c1], buf_a[x6 + c1], buf_a[x7 + c1]);
                        acc_hi = acc_hi + w0 * a_hi0 + w1 * a_hi1;
                    }
                }
            }
        } else if (kind == 14u && (width & 255u) == 0u) {
            let h = lane >> 4u;
            let col = (lane & 15u) * 2u;
            let num_blocks = width >> 8u;
            let row_blk = row_elem >> 8u;
            for (var b = 0u; b < num_blocks; b = b + 1u) {
                let base = (row_blk + b) * 210u;
                let d = half_to_f32(read_u16_even(base + 208u));
                let lo0 = read_u16_even(base + h * 64u + col);
                let lo1 = read_u16_even(base + h * 64u + 32u + col);
                let hi = read_u16_even(base + 128u + h * 32u + col);
                let off_base = (b << 8u) + h * 128u + col;
                for (var quarter = 0u; quarter < 4u; quarter = quarter + 1u) {
                    let low = select(lo0, lo1, (quarter & 1u) != 0u);
                    let grp = h * 8u + quarter * 2u + (col >> 4u);
                    let ds = d * f32(read_i8(base + 192u + grp));
                    let lsh = (quarter >> 1u) * 4u;
                    let hsh = quarter * 2u;
                    let w0 = ds * f32(i32(((low >> lsh) & 15u) | (((hi >> hsh) & 3u) << 4u)) - 32);
                    let w1 = ds * f32(i32(((low >> (8u + lsh)) & 15u) | (((hi >> (8u + hsh)) & 3u) << 4u)) - 32);
                    let c0 = off_base + quarter * 32u;
                    let c1 = c0 + 1u;
                    let a_lo0 = vec4<f32>(buf_a[x0 + c0], buf_a[x1 + c0], buf_a[x2 + c0], buf_a[x3 + c0]);
                    let a_lo1 = vec4<f32>(buf_a[x0 + c1], buf_a[x1 + c1], buf_a[x2 + c1], buf_a[x3 + c1]);
                    acc_lo = acc_lo + w0 * a_lo0 + w1 * a_lo1;
                    if (has_hi) {
                        let a_hi0 = vec4<f32>(buf_a[x4 + c0], buf_a[x5 + c0], buf_a[x6 + c0], buf_a[x7 + c0]);
                        let a_hi1 = vec4<f32>(buf_a[x4 + c1], buf_a[x5 + c1], buf_a[x6 + c1], buf_a[x7 + c1]);
                        acc_hi = acc_hi + w0 * a_hi0 + w1 * a_hi1;
                    }
                }
            }
        } else if (kind == 8u && (width & 31u) == 0u) {
            let num_blocks = width >> 5u;
            let row_blk = row_elem >> 5u;
            let sub = lane >> 3u;
            let elem = (lane & 7u) * 4u;
            var b = sub;
            loop {
                if (b >= num_blocks) { break; }
                let base = (row_blk + b) * 34u;
                let d = half_to_f32(read_u16_even(base));
                let qw = read_u32_unaligned(base + 2u + elem);
                let col_off = (b << 5u) + elem;
                for (var k = 0u; k < 4u; k = k + 1u) {
                    let bv = (qw >> (k * 8u)) & 255u;
                    let wv = d * f32(select(i32(bv), i32(bv) - 256, bv >= 128u));
                    let c = col_off + k;
                    acc_lo = acc_lo + wv * vec4<f32>(buf_a[x0 + c], buf_a[x1 + c], buf_a[x2 + c], buf_a[x3 + c]);
                    if (has_hi) {
                        acc_hi = acc_hi + wv * vec4<f32>(buf_a[x4 + c], buf_a[x5 + c], buf_a[x6 + c], buf_a[x7 + c]);
                    }
                }
                b = b + 4u;
            }
        } else {
            var i = lane;
            loop {
                if (i >= width) { break; }
                let wv = decode_weight(kind, row_elem + i);
                acc_lo = acc_lo + wv * vec4<f32>(buf_a[x0 + i], buf_a[x1 + i], buf_a[x2 + i], buf_a[x3 + i]);
                if (has_hi) {
                    acc_hi = acc_hi + wv * vec4<f32>(buf_a[x4 + i], buf_a[x5 + i], buf_a[x6 + i], buf_a[x7 + i]);
                }
                i = i + 32u;
            }
        }
    }

    let s_lo = lane32_sum_v4(tid, lane, acc_lo);
    let s_hi = lane32_sum_v4(tid, lane, acc_hi);
    if (lane == 0u && row < rows) {
        buf_c[t0 * rows + row] = s_lo.x;
        if (n > 1u) { buf_c[(t0 + 1u) * rows + row] = s_lo.y; }
        if (n > 2u) { buf_c[(t0 + 2u) * rows + row] = s_lo.z; }
        if (n > 3u) { buf_c[(t0 + 3u) * rows + row] = s_lo.w; }
        if (n > 4u) { buf_c[(t0 + 4u) * rows + row] = s_hi.x; }
        if (n > 5u) { buf_c[(t0 + 5u) * rows + row] = s_hi.y; }
        if (n > 6u) { buf_c[(t0 + 6u) * rows + row] = s_hi.z; }
        if (n > 7u) { buf_c[(t0 + 7u) * rows + row] = s_hi.w; }
    }
}

// Batched row bias: grid = (ceil(width / 256), n, 1); p0 = width
@compute @workgroup_size(256)
fn add_row_bias_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let t = gid.y;
    let w = pc.p0;
    if (i < w) {
        buf_c[t * w + i] = buf_c[t * w + i] + bitcast<f32>(buf_w[i]);
    }
}

// Batched head_norm: grid = (heads_per_token, n, 1); p0 = norm_width, p1 = total_size
@compute @workgroup_size(256)
fn head_norm_batch(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let dim = pc.p0;
    let base = wg.y * pc.p1 + wg.x * dim;
    var sum = 0.0;
    var i = tid;
    loop {
        if (i >= dim) { break; }
        let v = buf_c[base + i];
        sum = sum + v * v;
        i = i + 256u;
    }
    let total = workgroup_sum(tid, sum);
    let inv = inverseSqrt(total / f32(dim) + pc.f0);
    i = tid;
    loop {
        if (i >= dim) { break; }
        buf_c[base + i] = buf_c[base + i] * inv * bitcast<f32>(buf_w[i]);
        i = i + 256u;
    }
}

// Batched RoPE: grid = (ceil(pairs / 256), n, 1)
// p0 = size, p1 = dim, p2 = base_position, p3 = neox, p4 = rotary_dim, p5 = has_factors
@compute @workgroup_size(256)
fn rotary_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    let t = gid.y;
    let size = pc.p0;
    let dim = pc.p1;
    let rotated = pc.p4;
    let half = rotated >> 1u;
    let num_heads = size / dim;
    if (p >= num_heads * half) { return; }
    let pair = p % half;
    let head = p / half;
    let base = t * size + head * dim;
    let a = base + select(2u * pair, pair, pc.p3 != 0u);
    let b = select(a + 1u, a + half, pc.p3 != 0u);
    var angle = f32(pc.p2 + t) * pow(pc.f0, -f32(2u * pair) / f32(rotated));
    if (pc.p5 != 0u) {
        angle = angle / buf_b[pair];
    }
    let s = sin(angle) * pc.f1;
    let c = cos(angle) * pc.f1;
    let u = buf_c[a];
    let v = buf_c[b];
    buf_c[a] = u * c - v * s;
    buf_c[b] = u * s + v * c;
}

// Batched KV cache write: grid = (ceil(kw / 256), n, 1); p0 = kw, p1 = base_position
@compute @workgroup_size(256)
fn cache_kv_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let t = gid.y;
    let kw = pc.p0;
    if (i < kw) {
        let src = t * kw + i;
        let dst = (pc.p1 + t) * kw + i;
        buf_c[dst] = buf_a[src];
        buf_d[dst] = buf_b[src];
    }
}

// Batched 8-warp causal attention: grid = (heads, n, 1)
// p0 = dim, p1 = heads, p2 = kv_heads, p3 = base_count, p4 = window
@compute @workgroup_size(256)
fn attention_batch(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head = wg.x;
    let tok = wg.y;
    let tid = lid.x;
    let dim = pc.p0;
    let heads = pc.p1;
    let kv_heads = pc.p2;
    let count = pc.p3 + tok;
    let window = pc.p4;
    let kv_head = head / (heads / kv_heads);
    let q_off = (tok * heads + head) * dim;
    let start = select(0u, count - window, window > 0u && count > window);
    let ml = attention_8warp_range(tid, q_off, kv_head, kv_heads, dim, start, count, pc.f0, pc.f1);
    if (tid < dim) {
        buf_c[q_off + tid] = select(0.0, shared_f32[tid] / ml.y, ml.y > 0.0);
    }
}

// Copy last token's hidden state buf_a[p1 * width + i] -> buf_c[i]; p0 = width, p1 = n - 1
@compute @workgroup_size(256)
fn copy_last_token(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let w = pc.p0;
    if (i < w) {
        buf_c[i] = buf_a[pc.p1 * w + i];
    }
}

// buf_c[p2 + i] += sum_s(buf_b[s] * buf_a[s * width + i]); p0 = width, p1 = used, p2 = x_off
@compute @workgroup_size(256)
fn combine_experts(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let width = pc.p0;
    if (i < width) {
        var sum = 0.0;
        for (var s = 0u; s < pc.p1; s = s + 1u) {
            sum = sum + buf_b[s] * buf_a[s * width + i];
        }
        buf_c[pc.p2 + i] = buf_c[pc.p2 + i] + sum;
    }
}

// Fused MoE combine + next-layer RMSNorm:
// buf_d[x_off + i] += sum_s(buf_b[s] * buf_a[s * width + i]), buf_c[out_off + i] = rmsnorm(buf_d, buf_w)
// p0 = width, p1 = used, p2 = x_off, p3 = out_off, f0 = epsilon
@compute @workgroup_size(256)
fn combine_experts_rmsnorm(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let width = pc.p0;
    let used = pc.p1;
    let x_off = pc.p2;
    let out_off = pc.p3;
    var sq_sum = 0.0;
    var i = tid;
    loop {
        if (i >= width) { break; }
        var delta = 0.0;
        for (var s = 0u; s < used; s = s + 1u) {
            delta = delta + buf_b[s] * buf_a[s * width + i];
        }
        let xi = buf_d[x_off + i] + delta;
        buf_d[x_off + i] = xi;
        sq_sum = sq_sum + xi * xi;
        i = i + 256u;
    }
    let total = workgroup_sum(tid, sq_sum);
    let inv = inverseSqrt(total / f32(width) + pc.f0);
    i = tid;
    loop {
        if (i >= width) { break; }
        buf_c[out_off + i] = buf_d[x_off + i] * inv * bitcast<f32>(buf_w[i]);
        i = i + 256u;
    }
}

// ---------------------------------------------------------------------------
// 2-Stage On-Device Greedy Argmax (with exact tie-breaking & NaN/Inf check)
// ---------------------------------------------------------------------------

// Stage 1: grid = (256, 1, 1); buf_a = logits, buf_c = partial_vals[256], buf_i = partial_ids_and_bad[512]
// p0 = vocab
@compute @workgroup_size(256)
fn argmax_partials(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let vocab = pc.p0;
    var best_val = -3.402823466e+38;
    var best_idx = i32(vocab);
    var bad = 0u;

    var i = wg.x * 256u + tid;
    loop {
        if (i >= vocab) { break; }
        let v = buf_a[i];
        let bits = bitcast<u32>(v);
        if ((bits & 0x7f800000u) == 0x7f800000u) {
            bad = 1u;
        } else if (best_idx == i32(vocab) || v > best_val || (v == best_val && i32(i) < best_idx)) {
            best_val = v;
            best_idx = i32(i);
        }
        i = i + 65536u;
    }

    shared_f32[tid] = best_val;
    shared_i32[tid] = best_idx;
    shared_scratch[tid] = bitcast<f32>(bad);
    workgroupBarrier();

    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            let va = shared_f32[tid];
            let vb = shared_f32[tid + stride];
            let ia = shared_i32[tid];
            let ib = shared_i32[tid + stride];
            let ba = bitcast<u32>(shared_scratch[tid]);
            let bb = bitcast<u32>(shared_scratch[tid + stride]);
            shared_scratch[tid] = bitcast<f32>(ba | bb);
            let b_valid = ib < i32(vocab);
            let a_valid = ia < i32(vocab);
            if (b_valid && (!a_valid || vb > va || (vb == va && ib < ia))) {
                shared_f32[tid] = vb;
                shared_i32[tid] = ib;
            }
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid == 0u) {
        buf_c[wg.x] = shared_f32[0];
        buf_i[wg.x] = shared_i32[0];
        buf_i[256u + wg.x] = i32(bitcast<u32>(shared_scratch[0]));
    }
}

// Stage 2: grid = (1, 1, 1); buf_a = partial_vals[256], buf_i = partial_ids_and_bad[512]
// Writes buf_i[0] = best_token_id, buf_i[1] = non_finite_flag; p0 = vocab
@compute @workgroup_size(256)
fn argmax_final(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let vocab = pc.p0;
    let v = buf_a[tid];
    let idx = buf_i[tid];
    let bad = u32(buf_i[256u + tid]);

    shared_f32[tid] = v;
    shared_i32[tid] = idx;
    shared_scratch[tid] = bitcast<f32>(bad);
    workgroupBarrier();

    var stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            let va = shared_f32[tid];
            let vb = shared_f32[tid + stride];
            let ia = shared_i32[tid];
            let ib = shared_i32[tid + stride];
            let ba = bitcast<u32>(shared_scratch[tid]);
            let bb = bitcast<u32>(shared_scratch[tid + stride]);
            shared_scratch[tid] = bitcast<f32>(ba | bb);
            let b_valid = ib < i32(vocab);
            let a_valid = ia < i32(vocab);
            if (b_valid && (!a_valid || vb > va || (vb == va && ib < ia))) {
                shared_f32[tid] = vb;
                shared_i32[tid] = ib;
            }
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid == 0u) {
        buf_i[0] = shared_i32[0];
        buf_i[1] = i32(bitcast<u32>(shared_scratch[0]));
    }
}

// ---------------------------------------------------------------------------
// Native .palito (PLT1 HYB Q=5) Compute Shaders
// ---------------------------------------------------------------------------

// In-place unnormalized 256-point Fast Walsh-Hadamard Transform on shared_f32[0..256].
fn fwht256_shared(tid: u32) {
    var span = 1u;
    for (var stage = 0u; stage < 8u; stage = stage + 1u) {
        if (tid < 128u) {
            let lo = tid & (span - 1u);
            let idx0 = ((tid - lo) << 1u) | lo;
            let idx1 = idx0 | span;
            let a = shared_f32[idx0];
            let b = shared_f32[idx1];
            shared_f32[idx0] = a + b;
            shared_f32[idx1] = a - b;
        }
        workgroupBarrier();
        span = span << 1u;
    }
}

// Residual-stream R_1 enter: x <- (H_256 * S_res / 16) * x.
// buf_a = r1_signs, buf_c = x (in-place)
// grid = ((width / 256) * tokens, 1, 1); p0 = chunks_per_token (width / 256), p1 = x_off
@compute @workgroup_size(256)
fn plt1_r1_enter(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let chunk_in_tok = wg.x % pc.p0;
    let idx = pc.p1 + wg.x * 256u + tid;
    shared_f32[tid] = buf_c[idx] * buf_a[chunk_in_tok * 256u + tid];
    workgroupBarrier();
    fwht256_shared(tid);
    buf_c[idx] = shared_f32[tid] * 0.0625;
}

// Residual-stream R_1 exit: x <- S_res * (H_256 / 16) * x.
// buf_a = r1_signs, buf_c = x (in-place)
// grid = ((width / 256) * tokens, 1, 1); p0 = chunks_per_token (width / 256), p1 = x_off
@compute @workgroup_size(256)
fn plt1_r1_exit(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let chunk_in_tok = wg.x % pc.p0;
    let idx = pc.p1 + wg.x * 256u + tid;
    shared_f32[tid] = buf_c[idx];
    workgroupBarrier();
    fwht256_shared(tid);
    buf_c[idx] = shared_f32[tid] * buf_a[chunk_in_tok * 256u + tid] * 0.0625;
}

// Input RHT preparation (!skip_in): dst <- H_256 * (src .* col_signs).
// buf_a = src, buf_b = meta, buf_c = dst (work.plt1_x)
// grid = ((cols / 256) * items, 1, 1); p0 = chunks_per_item, p1 = col_signs_off, p2 = src_off
@compute @workgroup_size(256)
fn plt1_prep_input(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let chunk_in_item = wg.x % pc.p0;
    let sign = buf_b[pc.p1 + chunk_in_item * 256u + tid];
    let elem = wg.x * 256u + tid;
    shared_f32[tid] = buf_a[pc.p2 + elem] * sign;
    workgroupBarrier();
    fwht256_shared(tid);
    buf_c[elem] = shared_f32[tid];
}

// Fused SwiGLU/GeGLU + input RHT preparation for down projection (!skip_in):
// buf_a = gate, buf_b = meta, buf_c = dst (work.plt1_x), buf_d = up
// grid = ((cols / 256) * items, 1, 1); p0 = chunks_per_item, p1 = col_signs_off, p2 = geglu
@compute @workgroup_size(256)
fn plt1_swiglu_prep(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let chunk_in_item = wg.x % pc.p0;
    let sign = buf_b[pc.p1 + chunk_in_item * 256u + tid];
    let elem = wg.x * 256u + tid;
    let g = buf_a[elem];
    var act: f32;
    if (pc.p2 != 0u) {
        act = 0.5 * g * (1.0 + tanh(0.7978846 * g * (1.0 + 0.044715 * g * g)));
    } else {
        act = g / (1.0 + exp(-g));
    }
    shared_f32[tid] = act * buf_d[elem] * sign;
    workgroupBarrier();
    fwht256_shared(tid);
    buf_c[elem] = shared_f32[tid];
}

fn hyb_extract_state(t_base: u32, bit_pos: u32, wpt: u32, state_mask: u32) -> u32 {
    let w0 = (bit_pos >> 5u) % wpt;
    let w1 = select(w0 + 1u, 0u, w0 + 1u == wpt);
    let sh = bit_pos & 31u;
    let r0 = buf_w[t_base + w0];
    let r1 = buf_w[t_base + w1];
    let raw = select((r0 >> sh) | (r1 << ((32u - sh) & 31u)), r0, sh == 0u);
    return raw & state_mask;
}

fn hyb_decode_pair(state: u32) -> vec2<f32> {
    let h = state * 0x9E3779B1u;
    let pair = shared_lut[(h >> 5u) & 31u];
    let s0 = (h & 0x8000u) << 16u;
    let s1 = h & 0x80000000u;
    let w0 = bitcast<f32>(bitcast<u32>(pair.x) ^ s0);
    let w1 = bitcast<f32>(bitcast<u32>(pair.y) ^ s1);
    return vec2<f32>(w0, w1);
}

fn hyb_tile_states(t_base: u32, lane: u32, pair_bits: u32, wpt: u32, state_mask: u32) -> vec4<u32> {
    if (pair_bits == 6u) {
        let bit0 = lane * 24u;
        let w0 = bit0 >> 5u;
        let w1 = select(w0 + 1u, 0u, w0 + 1u == 24u);
        let w2 = select(w1 + 1u, 0u, w1 + 1u == 24u);
        let sh = bit0 & 31u;
        let r0 = buf_w[t_base + w0];
        let r1 = buf_w[t_base + w1];
        let r2 = buf_w[t_base + w2];
        let bits0 = select((r0 >> sh) | (r1 << ((32u - sh) & 31u)), r0, sh == 0u);
        let bits1 = select((r1 >> sh) | (r2 << ((32u - sh) & 31u)), r1, sh == 0u);
        return vec4<u32>(
            bits0 & state_mask,
            (bits0 >> 6u) & state_mask,
            (bits0 >> 12u) & state_mask,
            ((bits0 >> 18u) | (bits1 << 14u)) & state_mask,
        );
    }
    if (pair_bits == 4u) {
        let w0 = lane >> 1u;
        let w1 = (w0 + 1u) & 15u;
        let sh = (lane & 1u) * 16u;
        let r0 = buf_w[t_base + w0];
        let r1 = buf_w[t_base + w1];
        let bits0 = select((r0 >> 16u) | (r1 << 16u), r0, sh == 0u);
        return vec4<u32>(
            bits0 & state_mask,
            (bits0 >> 4u) & state_mask,
            (bits0 >> 8u) & state_mask,
            (bits0 >> 12u) & state_mask,
        );
    }
    return vec4<u32>(
        hyb_extract_state(t_base, (lane * 4u) * pair_bits, wpt, state_mask),
        hyb_extract_state(t_base, (lane * 4u + 1u) * pair_bits, wpt, state_mask),
        hyb_extract_state(t_base, (lane * 4u + 2u) * pair_bits, wpt, state_mask),
        hyb_extract_state(t_base, (lane * 4u + 3u) * pair_bits, wpt, state_mask),
    );
}

// Single-token / MoE HYB Q=5 matvec with 256 rows/workgroup, in-workgroup output FWHT-256,
// and Split-K across wg.z!
// buf_w = tiles, buf_a = x_in, buf_b = meta [lut_f32(64), row_signs(rows), col_signs(cols), scales(...)],
// buf_c = y_out (or partials when splits > 1), buf_i = expert_ids
// grid = (ceil(rows / 256), num_sel, splits)
// p0 = rows, p1 = cols, p2 = pair_bits | (state_bits << 8) | (skip_out << 16) | (moe << 17) | (x_per_sel << 18),
// p3 = tiles_per_split, p4 = splits, p5 = partial_base_off, p6 = x_tok_off, p7 = y_off_or_num_sel
@compute @workgroup_size(256)
fn plt1_hyb_matmul(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let warp = tid >> 5u;
    let lane = tid & 31u;
    let group_id = lane >> 2u;
    let tid4 = lane & 3u;

    if (tid < 32u) {
        shared_lut[tid] = vec2<f32>(buf_b[2u * tid], buf_b[2u * tid + 1u]);
    }
    workgroupBarrier();

    let rows = pc.p0;
    let cols = pc.p1;
    let cfg = pc.p2;
    let pair_bits = cfg & 0xffu;
    let state_bits = (cfg >> 8u) & 0xffu;
    let skip_out = ((cfg >> 16u) & 1u) != 0u;
    let moe = ((cfg >> 17u) & 1u) != 0u;
    let x_per_sel = ((cfg >> 18u) & 1u) != 0u;
    let tiles_per_split = pc.p3;
    let splits = pc.p4;

    let row_block = wg.x;
    let selected = wg.y;
    let split = wg.z;
    let expert = select(0u, u32(buf_i[selected]), moe);
    let x_base = pc.p6 + select(0u, selected * cols, x_per_sel);

    let rows_tiles = rows >> 4u;
    let col_tiles = cols >> 4u;
    let wpt = 4u * pair_bits;
    let state_mask = (1u << state_bits) - 1u;

    let g0 = row_block * 16u + warp * 2u;
    let g1 = g0 + 1u;
    let k_start = min(col_tiles, split * tiles_per_split);
    let k_end = min(col_tiles, k_start + tiles_per_split);

    var acc0_lo = 0.0;
    var acc0_hi = 0.0;
    var acc1_lo = 0.0;
    var acc1_hi = 0.0;

    var k_base = k_start;
    loop {
        if (k_base >= k_end) { break; }
        let n_tiles = min(16u, k_end - k_base);
        let c_col = k_base * 16u + tid;
        shared_f32[tid] = select(0.0, buf_a[x_base + c_col], c_col < cols);
        workgroupBarrier();

        for (var tk = 0u; tk < n_tiles; tk = tk + 1u) {
            let kk = k_base + tk;
            let x_off = tk * 16u;
            let x0 = shared_f32[x_off + 2u * tid4];
            let x1 = shared_f32[x_off + 2u * tid4 + 1u];
            let x2 = shared_f32[x_off + 2u * tid4 + 8u];
            let x3 = shared_f32[x_off + 2u * tid4 + 9u];

            if (g0 < rows_tiles) {
                let tb0 = ((expert * rows_tiles + g0) * col_tiles + kk) * wpt;
                let st0 = hyb_tile_states(tb0, lane, pair_bits, wpt, state_mask);
                let w_p0 = hyb_decode_pair(st0.x);
                let w_p1 = hyb_decode_pair(st0.y);
                let w_p2 = hyb_decode_pair(st0.z);
                let w_p3 = hyb_decode_pair(st0.w);
                acc0_lo = fma(w_p2.y, x3, fma(w_p2.x, x2, fma(w_p0.y, x1, fma(w_p0.x, x0, acc0_lo))));
                acc0_hi = fma(w_p3.y, x3, fma(w_p3.x, x2, fma(w_p1.y, x1, fma(w_p1.x, x0, acc0_hi))));
            }
            if (g1 < rows_tiles) {
                let tb1 = ((expert * rows_tiles + g1) * col_tiles + kk) * wpt;
                let st1 = hyb_tile_states(tb1, lane, pair_bits, wpt, state_mask);
                let w_p0 = hyb_decode_pair(st1.x);
                let w_p1 = hyb_decode_pair(st1.y);
                let w_p2 = hyb_decode_pair(st1.z);
                let w_p3 = hyb_decode_pair(st1.w);
                acc1_lo = fma(w_p2.y, x3, fma(w_p2.x, x2, fma(w_p0.y, x1, fma(w_p0.x, x0, acc1_lo))));
                acc1_hi = fma(w_p3.y, x3, fma(w_p3.x, x2, fma(w_p1.y, x1, fma(w_p1.x, x0, acc1_hi))));
            }
        }
        workgroupBarrier();
        k_base = k_base + 16u;
    }

    let r_g0_lo = (warp * 2u) * 16u + group_id;
    let r_g1_lo = (warp * 2u + 1u) * 16u + group_id;
    shared_scratch[r_g0_lo * 4u + tid4] = acc0_lo;
    shared_scratch[(r_g0_lo + 8u) * 4u + tid4] = acc0_hi;
    shared_scratch[r_g1_lo * 4u + tid4] = acc1_lo;
    shared_scratch[(r_g1_lo + 8u) * 4u + tid4] = acc1_hi;
    workgroupBarrier();

    var val = (shared_scratch[tid * 4u] + shared_scratch[tid * 4u + 1u])
            + (shared_scratch[tid * 4u + 2u] + shared_scratch[tid * 4u + 3u]);
    let global_row = row_block * 256u + tid;
    let scale = buf_b[64u + rows + cols + expert];

    if (!skip_out) {
        shared_f32[tid] = val;
        workgroupBarrier();
        fwht256_shared(tid);
        if (global_row < rows) {
            val = shared_f32[tid] * buf_b[64u + global_row] * scale;
        }
    } else {
        val = val * scale;
    }

    if (global_row < rows) {
        if (splits == 1u) {
            buf_c[pc.p7 + selected * rows + global_row] = val;
        } else {
            let num_sel = pc.p7;
            buf_c[pc.p5 + (split * num_sel + selected) * rows + global_row] = val;
        }
    }
}

// Batched 2D HYB Q=5 matmul: 256 rows x 4 tokens per workgroup (decodes each tile ONCE for 4 tokens!).
// grid = (ceil(rows / 256), ceil(tokens / 4), 1)
// p0 = rows, p1 = cols, p2 = pair_bits | (state_bits << 8) | (skip_out << 16), p3 = tokens
@compute @workgroup_size(256)
fn plt1_hyb_matmul_batch(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let warp = tid >> 5u;
    let lane = tid & 31u;
    let group_id = lane >> 2u;
    let tid4 = lane & 3u;

    if (tid < 32u) {
        shared_lut[tid] = vec2<f32>(buf_b[2u * tid], buf_b[2u * tid + 1u]);
    }
    workgroupBarrier();

    let rows = pc.p0;
    let cols = pc.p1;
    let cfg = pc.p2;
    let pair_bits = cfg & 0xffu;
    let state_bits = (cfg >> 8u) & 0xffu;
    let skip_out = ((cfg >> 16u) & 1u) != 0u;
    let tokens = pc.p3;

    let row_block = wg.x;
    let t0 = wg.y * 4u;
    let n_tok = min(4u, tokens - t0);
    let xb0 = t0 * cols;
    let xb1 = select(xb0, (t0 + 1u) * cols, n_tok > 1u);
    let xb2 = select(xb0, (t0 + 2u) * cols, n_tok > 2u);
    let xb3 = select(xb0, (t0 + 3u) * cols, n_tok > 3u);

    let rows_tiles = rows >> 4u;
    let col_tiles = cols >> 4u;
    let wpt = 4u * pair_bits;
    let state_mask = (1u << state_bits) - 1u;
    let g0 = row_block * 16u + warp * 2u;
    let g1 = g0 + 1u;

    var acc0_lo = vec4<f32>(0.0);
    var acc0_hi = vec4<f32>(0.0);
    var acc1_lo = vec4<f32>(0.0);
    var acc1_hi = vec4<f32>(0.0);

    var k_base = 0u;
    loop {
        if (k_base >= col_tiles) { break; }
        let n_tiles = min(16u, col_tiles - k_base);
        let c_col = k_base * 16u + tid;
        if (c_col < cols) {
            shared_v4[tid] = vec4<f32>(
                buf_a[xb0 + c_col],
                buf_a[xb1 + c_col],
                buf_a[xb2 + c_col],
                buf_a[xb3 + c_col],
            );
        } else {
            shared_v4[tid] = vec4<f32>(0.0);
        }
        workgroupBarrier();

        for (var tk = 0u; tk < n_tiles; tk = tk + 1u) {
            let kk = k_base + tk;
            let x_off = tk * 16u;
            let x0 = shared_v4[x_off + 2u * tid4];
            let x1 = shared_v4[x_off + 2u * tid4 + 1u];
            let x2 = shared_v4[x_off + 2u * tid4 + 8u];
            let x3 = shared_v4[x_off + 2u * tid4 + 9u];

            if (g0 < rows_tiles) {
                let tb0 = (g0 * col_tiles + kk) * wpt;
                let st0 = hyb_tile_states(tb0, lane, pair_bits, wpt, state_mask);
                let w_p0 = hyb_decode_pair(st0.x);
                let w_p1 = hyb_decode_pair(st0.y);
                let w_p2 = hyb_decode_pair(st0.z);
                let w_p3 = hyb_decode_pair(st0.w);
                acc0_lo = acc0_lo + w_p0.x * x0 + w_p0.y * x1 + w_p2.x * x2 + w_p2.y * x3;
                acc0_hi = acc0_hi + w_p1.x * x0 + w_p1.y * x1 + w_p3.x * x2 + w_p3.y * x3;
            }
            if (g1 < rows_tiles) {
                let tb1 = (g1 * col_tiles + kk) * wpt;
                let st1 = hyb_tile_states(tb1, lane, pair_bits, wpt, state_mask);
                let w_p0 = hyb_decode_pair(st1.x);
                let w_p1 = hyb_decode_pair(st1.y);
                let w_p2 = hyb_decode_pair(st1.z);
                let w_p3 = hyb_decode_pair(st1.w);
                acc1_lo = acc1_lo + w_p0.x * x0 + w_p0.y * x1 + w_p2.x * x2 + w_p2.y * x3;
                acc1_hi = acc1_hi + w_p1.x * x0 + w_p1.y * x1 + w_p3.x * x2 + w_p3.y * x3;
            }
        }
        workgroupBarrier();
        k_base = k_base + 16u;
    }

    let r_g0_lo = (warp * 2u) * 16u + group_id;
    let r_g1_lo = (warp * 2u + 1u) * 16u + group_id;
    let global_row = row_block * 256u + tid;
    let scale = buf_b[64u + rows + cols];
    let r_sign = select(1.0, buf_b[64u + global_row], !skip_out && global_row < rows);

    for (var tok = 0u; tok < 4u; tok = tok + 1u) {
        var c0_lo = acc0_lo.x; var c0_hi = acc0_hi.x; var c1_lo = acc1_lo.x; var c1_hi = acc1_hi.x;
        if (tok == 1u) {
            c0_lo = acc0_lo.y; c0_hi = acc0_hi.y; c1_lo = acc1_lo.y; c1_hi = acc1_hi.y;
        } else if (tok == 2u) {
            c0_lo = acc0_lo.z; c0_hi = acc0_hi.z; c1_lo = acc1_lo.z; c1_hi = acc1_hi.z;
        } else if (tok == 3u) {
            c0_lo = acc0_lo.w; c0_hi = acc0_hi.w; c1_lo = acc1_lo.w; c1_hi = acc1_hi.w;
        }
        shared_scratch[r_g0_lo * 4u + tid4] = c0_lo;
        shared_scratch[(r_g0_lo + 8u) * 4u + tid4] = c0_hi;
        shared_scratch[r_g1_lo * 4u + tid4] = c1_lo;
        shared_scratch[(r_g1_lo + 8u) * 4u + tid4] = c1_hi;
        workgroupBarrier();

        var val = (shared_scratch[tid * 4u] + shared_scratch[tid * 4u + 1u])
                + (shared_scratch[tid * 4u + 2u] + shared_scratch[tid * 4u + 3u]);
        if (!skip_out) {
            shared_f32[tid] = val;
            workgroupBarrier();
            fwht256_shared(tid);
            val = shared_f32[tid] * r_sign * scale;
        } else {
            val = val * scale;
        }
        if (tok < n_tok && global_row < rows) {
            buf_c[(t0 + tok) * rows + global_row] = val;
        }
        workgroupBarrier();
    }
}

// Deterministic Split-K reduction: buf_a = partials, buf_c = y_out
// grid = (ceil(item_elems / 256), 1, 1)
// p0 = item_elems (num_sel * rows), p1 = splits, p2 = partial_base_off, p3 = add_to_c, p4 = y_out_off
@compute @workgroup_size(256)
fn plt1_splitk_reduce(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let item_elems = pc.p0;
    if (i < item_elems) {
        let splits = pc.p1;
        let base = pc.p2 + i;
        var sum = 0.0;
        for (var s = 0u; s < splits; s = s + 1u) {
            sum = sum + buf_a[base + s * item_elems];
        }
        let dst = pc.p4 + i;
        if (pc.p3 != 0u) {
            buf_c[dst] = buf_c[dst] + sum;
        } else {
            buf_c[dst] = sum;
        }
    }
}
