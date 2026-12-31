// The six-key AVX2 route recomputes the forward output in backward.
// Use the reference SDPA lane2 FMA schedules for every supported head dim.
// The reciprocal is applied once by the caller, after reducing E @ V.
float exact_mkl_dot_qk(uint q_base, uint k_base, uint dim) {
    precise float l0 = 0.0;
    precise float l1 = 0.0;
    for (uint d = 0u; d < dim; d += 2u) {
        l0 = fp32_fma_exact(q_values[q_base+d], k_values[k_base+d], l0);
        l1 = fp32_fma_exact(q_values[q_base+d+1u], k_values[k_base+d+1u], l1);
    }
    return l0 + l1;
}

float exact_mkl_value_parity(float raw[6], uint batch, uint stride, uint offset) {
    precise float even = 0.0;
    precise float odd = 0.0;
    for (uint k = 0u; k < 6u; k += 2u) {
        uint i = (batch * 6u + k) * stride + offset;
        even = fp32_fma_exact(raw[k], v_values[i], even);
        odd = fp32_fma_exact(raw[k+1u], v_values[i+stride], odd);
    }
    return even + odd;
}
