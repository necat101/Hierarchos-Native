// Switch top-1 uses the full expert denominator, including unselected experts.
// The including shader binds SWITCH_LOGITS to its read-only classifier input.
float switch_reciprocal(uint base, float peak) {
    precise float total = 0.0;
    for (uint e = 0u; e < pc.experts; ++e)
        total += sleef_expf_u10(SWITCH_LOGITS[base + e] - peak);
    return fp32_div(1.0, total);
}

float switch_probability(uint index, float peak, float reciprocal) {
    precise float p = sleef_expf_u10(SWITCH_LOGITS[index] - peak) * reciprocal;
    return p;
}
