#pragma once

#include "vecdotq.cuh"

template<>
struct ggml_cuda_type_traits<GGML_TYPE_TQ1_0> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR_TQ1_0;
    static constexpr int qi = QI_TQ1_0;
    static constexpr int bs = sizeof(block_tq1_0);
};

static __device__ __forceinline__ int ggml_cuda_tq1_0_pack_digits4(const int dlo, const int dhi) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return (((uint32_t) dlo >> 8) & 0x00FF00FF) | ((uint32_t) dhi & 0xFF00FF00);
#else
    return __byte_perm(dlo, dhi, 0x7351);
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

// Extract four TQ1_0 base-3 digits (0..2) as packed bytes.
static __device__ __forceinline__ int ggml_cuda_tq1_0_digits4(const int b4, const int p3n) {
    const int wlo = ((b4     ) & 0x00FF00FF) * p3n;
    const int whi = ((b4 >> 8) & 0x00FF00FF) * p3n;

    const int dlo = (wlo & 0x00FF00FF) * 3;
    const int dhi = (whi & 0x00FF00FF) * 3;

    return ggml_cuda_tq1_0_pack_digits4(dlo, dhi);
}

template<>
struct ggml_cuda_type_traits<GGML_TYPE_TQ2_0> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR_TQ2_0;
    static constexpr int qi = QI_TQ2_0;
    static constexpr int bs = sizeof(block_tq2_0);
};

#define VDR_TQ1_0_Q8_1_MMVQ 1
#define VDR_TQ1_0_Q8_1_MMQ  8

#define VDR_TQ2_0_Q8_1_MMVQ 1
#define VDR_TQ2_0_Q8_1_MMQ  8

static __device__ __forceinline__ int ggml_cuda_tq_funnelshift_r(
    const uint32_t lo, const uint32_t hi, const int odd) {
#if defined(GGML_USE_MUSA)
    return odd ? (int) ((lo >> 16) | (hi << 16)) : (int) lo;
#else
    return (int) __funnelshift_r(lo, hi, 16 * odd);
#endif // defined(GGML_USE_MUSA)
}

// Load 4 bytes from a 2-byte-aligned TQ block via 4-byte-aligned reads.
static __device__ __forceinline__ int ggml_cuda_tq_load_u32(
    const uint32_t * p, const int idx, const int odd) {
    const uint32_t p0 = p[idx];
    const uint32_t p1 = odd ? p[idx + 1] : 0u;
    return ggml_cuda_tq_funnelshift_r(p0, p1, odd);
}

static __device__ __forceinline__ float vec_dot_tq1_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_tq1_0 * bq = (const block_tq1_0 *) vbq + kbx;
    const int odd = ((uintptr_t) bq->qs >> 1) & 1;
    const uint32_t * p = (const uint32_t *)((const char *) bq->qs - 2 * odd);

    const int w_04 = ggml_cuda_tq_load_u32(p, iqs, odd);
    const int w_56 = ggml_cuda_tq_load_u32(p, 8 + (iqs & 3), odd);
    const int w_7  = (iqs < 4) ? w_56 : ggml_cuda_tq_load_u32(p, 12, odd);

    int v_lo = w_04 & 0x00FF00FF;
    int v_hi = (w_04 >> 8) & 0x00FF00FF;

    float sumf = 0.0f;
    float sumy = 0.0f;

#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int u = get_int_b4(bq8_1[k].qs, iqs);
        const float2 ds8f = __half22float2(bq8_1[k].ds);
        sumy += ds8f.y;

        const int dlo = v_lo * 3;
        const int dhi = v_hi * 3;
        if (k < 4) {
            v_lo = dlo & 0x00FF00FF;
            v_hi = dhi & 0x00FF00FF;
        }
        const int s4 = ggml_cuda_tq1_0_pack_digits4(dlo, dhi);
        const int sumi = ggml_cuda_dp4a(s4, u, 0);
        sumf += ds8f.x * sumi;
    }

    {
        const int p3_5 = (iqs < 4) ? 1 : 3;
        const int u5 = get_int_b4(bq8_1[5].qs, iqs);
        const float2 ds8f = __half22float2(bq8_1[5].ds);
        sumy += ds8f.y;

        const int wlo5 = (w_56 & 0x00FF00FF) * p3_5;
        const int whi5 = ((w_56 >> 8) & 0x00FF00FF) * p3_5;
        const int dlo5 = (wlo5 & 0x00FF00FF) * 3;
        const int dhi5 = (whi5 & 0x00FF00FF) * 3;
        v_lo = dlo5 & 0x00FF00FF;
        v_hi = dhi5 & 0x00FF00FF;

        const int s4 = ggml_cuda_tq1_0_pack_digits4(dlo5, dhi5);
        const int sumi = ggml_cuda_dp4a(s4, u5, 0);
        sumf += ds8f.x * sumi;
    }

    {
        const int u6 = get_int_b4(bq8_1[6].qs, iqs);
        const float2 ds8f = __half22float2(bq8_1[6].ds);
        sumy += ds8f.y;

        const int v_lo6 = v_lo * 3;
        const int v_hi6 = v_hi * 3;
        const int dlo6 = (v_lo6 & 0x00FF00FF) * 3;
        const int dhi6 = (v_hi6 & 0x00FF00FF) * 3;

        const int s4 = ggml_cuda_tq1_0_pack_digits4(dlo6, dhi6);
        const int sumi = ggml_cuda_dp4a(s4, u6, 0);
        sumf += ds8f.x * sumi;
    }

    {
        static constexpr int p3_7_table[8] = {81, 81, 81, 81, 1, 3, 9, 27};
        const int u7 = get_int_b4(bq8_1[7].qs, iqs);
        const float2 ds8f = __half22float2(bq8_1[7].ds);
        sumy += ds8f.y;

        const int s4 = ggml_cuda_tq1_0_digits4(w_7, p3_7_table[iqs]);
        const int sumi = ggml_cuda_dp4a(s4, u7, 0);
        sumf += ds8f.x * sumi;
    }

    // Divide y bias by 8 (shared by 8 threads).
    return (float) bq->d * (sumf - 0.125f * sumy);
}

static __device__ __forceinline__ float vec_dot_tq2_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const int c    = iqs >> 2;
    const int lane = iqs & 3;
    const int j    = 2 * iqs;
    const block_q8_1 * bq8_half = bq8_1 + 4 * c;

    const block_tq2_0 * bq = (const block_tq2_0 *) vbq + kbx;
    const int odd = ((uintptr_t) bq->qs >> 1) & 1;
    const uint32_t * p = (const uint32_t *)((const char *) bq->qs - 2 * odd);

    const uint32_t p0 = p[j + 0];
    const uint32_t p1 = p[j + 1];
    const uint32_t p2 = odd ? p[j + 2] : 0u;

    const int my_w0 = ggml_cuda_tq_funnelshift_r(p0, p1, odd);
    const int my_w1 = ggml_cuda_tq_funnelshift_r(p1, p2, odd);

    float sumf = 0.0f;
    float sumy = 0.0f;

#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int u0 = get_int_b4(bq8_half[l].qs, 2 * lane + 0);
        const int u1 = get_int_b4(bq8_half[l].qs, 2 * lane + 1);
        const float2 ds8f = __half22float2(bq8_half[l].ds);
        sumy += ds8f.y;

        const int d4_a = (my_w0 >> (2 * l)) & 0x03030303;
        const int d4_b = (my_w1 >> (2 * l)) & 0x03030303;
        int sumi = ggml_cuda_dp4a(d4_a, u0, 0);
        sumi     = ggml_cuda_dp4a(d4_b, u1, sumi);
        sumf    += ds8f.x * sumi;
    }

    // Divide y bias by 4 (shared by 4 lanes).
    return (float) bq->d * (sumf - 0.25f * sumy);
}
