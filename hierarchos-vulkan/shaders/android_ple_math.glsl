// Positive finite inputs after the PLE magnitude clamp.
float ple_sqrt(float x) {
    uint xb = floatBitsToUint(x);
    uint sb = floatBitsToUint(sqrt(x));
    while (fp32_square_compare(sb, xb, false) > 0) --sb;
    while (fp32_square_compare(sb + 1u, xb, false) <= 0) ++sb;
    int cmp = fp32_square_compare(sb, xb, true);
    if (cmp < 0 || (cmp == 0 && (sb & 1u) != 0u)) ++sb;
    return uintBitsToFloat(sb);
}
float ple_sigmoid(float gate) {
    return fp32_div(1.0, 1.0 + sleef_expf_u10(-gate));
}
