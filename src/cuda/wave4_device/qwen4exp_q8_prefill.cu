// Grouped Q8_0 (kind 8) MoE prefill for offloaded experts.
//
// Reads each expert row ONCE for all the tokens of a chunk that use the expert. Experts
// outside VRAM are read over PCIe, so reading them once per token made the bus the limit.
//
// Same bits as `w4_q8_0_row_part` with one warp per row: lane = (block & 3, elements
// 4j..4j+3), blocks added in increasing order, then a warp sum. STEPS = blocks per lane
// = width / 128.
// Grid: (ceil(rows / 8), n_expert, 1), Block: (256, 1, 1) (8 warps = 8 rows).

template <int STEPS>
__device__ __forceinline__ void q4e_q8_0_load(const u8 *row, int lane, float *d, unsigned int *q) {
    const int sub = lane >> 3, elem = (lane & 7) * 4;
#pragma unroll
    for (int i = 0; i < STEPS; ++i) {
        const u8 *p = row + (sub + i * 4) * 34;
        d[i] = q4e_half_to_f32(__ldg((const unsigned short *)p));
        q[i] = (unsigned int)__ldg((const unsigned short *)(p + 2 + elem))
             | ((unsigned int)__ldg((const unsigned short *)(p + 4 + elem)) << 16);
    }
}

__device__ __forceinline__ float q4e_q8_0_term(float d, unsigned int q, float4 x) {
    return d * ((float)(signed char)(q & 0xff) * x.x
        + (float)(signed char)((q >> 8) & 0xff) * x.y
        + (float)(signed char)((q >> 16) & 0xff) * x.z
        + (float)(signed char)(q >> 24) * x.w);
}

template <int STEPS>
__device__ __forceinline__ void q4e_grouped_q8_0_gate_up(
    const u8 *gate, const u8 *up, const float *__restrict__ x, float *__restrict__ y,
    int width, int rows, const int *__restrict__ exp_sel, int start, int end, int k_used) {
    const int lane = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int first = (lane >> 3) * 32 + (lane & 7) * 4;
    const u64 off = (u64)row * (width / 32) * 34;
    float dg[STEPS], du[STEPS];
    unsigned int qg[STEPS], qu[STEPS];
    q4e_q8_0_load<STEPS>(gate + off, lane, dg, qg);
    q4e_q8_0_load<STEPS>(up + off, lane, du, qu);
    for (int idx = start; idx < end; ++idx) {
        const int sel = __ldg(exp_sel + idx);
        const float *in = x + (u64)(sel / k_used) * width + first;
        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (int i = 0; i < STEPS; ++i) {
            const float4 xv = __ldg((const float4 *)(in + i * 128));
            g += q4e_q8_0_term(dg[i], qg[i], xv);
            u += q4e_q8_0_term(du[i], qu[i], xv);
        }
        g = q4e_warp_sum_xor(g);
        u = q4e_warp_sum_xor(u);
        if (lane == 0) y[(u64)sel * rows + row] = g / (1.0f + expf(-g)) * u;
    }
}

template <int STEPS>
__device__ __forceinline__ void q4e_grouped_q8_0_down(
    const u8 *down, const float *__restrict__ x, float *__restrict__ y,
    int width, int rows, const int *__restrict__ exp_sel, int start, int end) {
    const int lane = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int first = (lane >> 3) * 32 + (lane & 7) * 4;
    float d[STEPS];
    unsigned int q[STEPS];
    q4e_q8_0_load<STEPS>(down + (u64)row * (width / 32) * 34, lane, d, q);
    for (int idx = start; idx < end; ++idx) {
        const int sel = __ldg(exp_sel + idx);
        const float *in = x + (u64)sel * width + first;
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < STEPS; ++i)
            acc += q4e_q8_0_term(d[i], q[i], __ldg((const float4 *)(in + i * 128)));
        acc = q4e_warp_sum_xor(acc);
        if (lane == 0) y[(u64)sel * rows + row] = acc;
    }
}

extern "C" __global__ void q4e_grouped_q8_0_gate_up_ptrs(
    const u8 *const *__restrict__ gate_ptrs, const u8 *const *__restrict__ up_ptrs,
    const float *__restrict__ x, float *__restrict__ y, int width, int rows,
    const int *__restrict__ exp_off, const int *__restrict__ exp_sel, int k_used) {
    const int expert = blockIdx.y, start = exp_off[expert], end = exp_off[expert + 1];
    if (start >= end) return;
    const u8 *gate = gate_ptrs[expert], *up = up_ptrs[expert];
    // Widths are checked on the host (`Q8_GROUPED_WIDTHS`).
    if (width == 2048)
        q4e_grouped_q8_0_gate_up<16>(gate, up, x, y, width, rows, exp_sel, start, end, k_used);
    else if (width == 1024)
        q4e_grouped_q8_0_gate_up<8>(gate, up, x, y, width, rows, exp_sel, start, end, k_used);
    else
        q4e_grouped_q8_0_gate_up<4>(gate, up, x, y, width, rows, exp_sel, start, end, k_used);
}

extern "C" __global__ void q4e_grouped_q8_0_down_ptrs(
    const u8 *const *__restrict__ down_ptrs, const float *__restrict__ x, float *__restrict__ y,
    int width, int rows, const int *__restrict__ exp_off, const int *__restrict__ exp_sel) {
    const int expert = blockIdx.y, start = exp_off[expert], end = exp_off[expert + 1];
    if (start >= end) return;
    const u8 *down = down_ptrs[expert];
    if (width == 2048)
        q4e_grouped_q8_0_down<16>(down, x, y, width, rows, exp_sel, start, end);
    else if (width == 1024)
        q4e_grouped_q8_0_down<8>(down, x, y, width, rows, exp_sel, start, end);
    else
        q4e_grouped_q8_0_down<4>(down, x, y, width, rows, exp_sel, start, end);
}
