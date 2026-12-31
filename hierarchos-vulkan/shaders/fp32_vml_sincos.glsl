// Bounded sine/cosine contract of the pinned MKL VML 2026.1 HA FP32
// dispatcher used by the Windows AVX2 reference CPU build. The quadrant is
// FP32; the split-pi reduction and degree-nine sine polynomial use compensated
// FP32 pairs (hi, lo) that carry double precision without shader float64.
// Constants are library coefficients, not model values.
#ifndef HIERARCHOS_FP32_VML_SINCOS_GLSL
#define HIERARCHOS_FP32_VML_SINCOS_GLSL
#include "fp32_fma_exact.glsl"
vec2 df_two_sum(float a, float b) {
    precise float s = a + b;
    precise float bb = s - a;
    return vec2(s, (a - (s - bb)) + (b - bb));
}
vec2 df_quick_two_sum(float a, float b) {
    precise float s = a + b;
    return vec2(s, b - (s - a));
}
vec2 df_two_prod(float a, float b) {
    precise float p = a * b;
    return vec2(p, fp32_fma_exact(a, b, -p));
}
vec2 df_add(vec2 a, vec2 b) {
    vec2 sum = df_two_sum(a.x, b.x);
    precise float lo = a.y + b.y;
    return df_quick_two_sum(sum.x, sum.y + lo);
}
vec2 df_mul(vec2 a, vec2 b) {
    vec2 prod = df_two_prod(a.x, b.x);
    precise float lo = prod.y;
    lo = lo + (a.x * b.y);
    lo = lo + (b.x * a.y);
    return df_quick_two_sum(prod.x, lo);
}
vec2 df_fma(vec2 a, vec2 b, vec2 c) {
    vec2 prod = df_two_prod(a.x, b.x);
    precise float lo = prod.y;
    lo = lo + (a.x * b.y);
    lo = lo + (a.y * b.x);
    vec2 normalized = df_quick_two_sum(prod.x, lo);
    return df_add(normalized, c);
}
#define VML_PI_HI vec2(uintBitsToFloat(0x40490fdbu), uintBitsToFloat(0xb3bbc000u))
#define VML_PI_LO vec2(uintBitsToFloat(0x2cb4611au), uintBitsToFloat(0x2044c663u))
#define VML_C4 vec2(uintBitsToFloat(0x362edef8u), uintBitsToFloat(0x29e4c7dfu))
#define VML_C3 vec2(uintBitsToFloat(0xb94fb7ffu), uintBitsToFloat(0xacea7346u))
#define VML_C2 vec2(uintBitsToFloat(0x3c08876au), uintBitsToFloat(0xaf7f66adu))
#define VML_C1 vec2(uintBitsToFloat(0xbe2aaaa6u), uintBitsToFloat(0x30df269eu))
vec2 vml_reduce(float magnitude, float n) {
    vec2 nn = vec2(-n, 0.0);
    vec2 r = df_fma(nn, VML_PI_HI, vec2(magnitude, 0.0));
    return df_fma(nn, VML_PI_LO, r);
}
float vml_polynomial(vec2 r) {
    vec2 square = df_mul(r, r);
    vec2 p = df_fma(VML_C4, square, VML_C3);
    p = df_fma(p, square, VML_C2);
    p = df_fma(p, square, VML_C1);
    vec2 product = df_mul(p, square);
    vec2 result = df_fma(product, r, r);
    precise float out_value = result.x + result.y;
    return out_value;
}
float vml_cos_bounded(float input_value) {
    if (!(abs(input_value) <= 32.0)) return fp32_cos(input_value);
    float magnitude = abs(input_value);
    precise float shifted = magnitude + uintBitsToFloat(0x3fc90fdbu);
    float magic = fp32_fma_exact(shifted, uintBitsToFloat(0x3ea2f983u), -12582912.0);
    precise float quadrant = magic + 12582912.0;
    precise float n = quadrant - 0.5;
    float p = vml_polynomial(vml_reduce(magnitude, n));
    return uintBitsToFloat(floatBitsToUint(p) ^ (floatBitsToUint(magic) << 31u));
}
float vml_sin_bounded(float input_value) {
    if (!(abs(input_value) <= 32.0)) return fp32_sin(input_value);
    float magnitude = abs(input_value);
    float magic = fp32_fma_exact(magnitude, uintBitsToFloat(0x3ea2f983u), -12582912.0);
    precise float n = magic + 12582912.0;
    float p = vml_polynomial(vml_reduce(magnitude, n));
    return uintBitsToFloat(floatBitsToUint(p) ^ (floatBitsToUint(magic) << 31u)
        ^ (floatBitsToUint(input_value) & 0x80000000u));
}
#endif
