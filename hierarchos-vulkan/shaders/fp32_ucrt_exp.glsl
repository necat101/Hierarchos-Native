// Portable FP32 reproduction of the pinned Windows UCRT expf used by the
// scalar tail of PyTorch CPU flash-attention softmax (eight keys).
//
// Derived from the disassembly of C:\Windows\System32\ucrtbase.dll
// (SHA-256 dedb7611e1abc1ff3852dcac3d4c93a048d729e25b061973b9969f22698f14ca):
//   q = round_even(double(x) * (64 * log2(e)))
//   r = fma(-double(q), ln(2) / 64, double(x))
//   t = fma(1/6, r, 1/2)
//   poly = fma(r * r, t, r)
//   result = float(double(table[q mod 64]) * (poly + 1) * 2^(floor(q/64)))
// where table[i] = 2^(i/64) in double.  The reference computes the staged
// double-precision values above; this helper carries the same values in
// compensated double-float (hi, lo) pairs so no shaderFloat64 capability is
// required.  The table entries are the pinned UCRT doubles split into two
// FP32 words.  Normal-range results reproduce the pinned UCRT float words for
// the tested attention population; extreme subnormal outputs defer to the
// device exponential because their magnitude cannot change an FP32 sum here.
#ifndef HIERARCHOS_FP32_UCRT_EXP_GLSL
#define HIERARCHOS_FP32_UCRT_EXP_GLSL
#include "fp32_fma_exact.glsl"

vec2 ucrt_df_two_sum(float a, float b) {
    precise float s = a + b;
    precise float bb = s - a;
    return vec2(s, (a - (s - bb)) + (b - bb));
}

vec2 ucrt_df_quick_two_sum(float a, float b) {
    precise float s = a + b;
    return vec2(s, b - (s - a));
}

vec2 ucrt_df_two_prod(float a, float b) {
    precise float p = a * b;
    return vec2(p, fp32_fma_exact(a, b, -p));
}

vec2 ucrt_df_add(vec2 a, vec2 b) {
    vec2 sum = ucrt_df_two_sum(a.x, b.x);
    precise float lo = a.y + b.y;
    return ucrt_df_quick_two_sum(sum.x, sum.y + lo);
}

vec2 ucrt_df_mul(vec2 a, vec2 b) {
    precise vec2 prod = ucrt_df_two_prod(a.x, b.x);
    precise float lo = prod.y;
    precise float xy = a.x * b.y;
    precise float yx = b.x * a.y;
    lo = lo + xy;
    lo = lo + yx;
    return ucrt_df_quick_two_sum(prod.x, lo);
}

vec2 ucrt_df_fma(vec2 a, vec2 b, vec2 c) {
    precise vec2 prod = ucrt_df_two_prod(a.x, b.x);
    precise float lo = prod.y;
    precise float xy = a.x * b.y;
    precise float yx = a.y * b.x;
    lo = lo + xy;
    lo = lo + yx;
    precise vec2 normalized = ucrt_df_quick_two_sum(prod.x, lo);
    return ucrt_df_add(normalized, c);
}

const uint UCRT_EXP_TABLE_HI[64] = uint[64](
    0x3f800000u, 0x3f8164d2u, 0x3f82cd87u, 0x3f843a29u, 0x3f85aac3u, 0x3f871f62u, 0x3f88980fu, 0x3f8a14d5u,
    0x3f8b95c2u, 0x3f8d1adfu, 0x3f8ea43au, 0x3f9031dcu, 0x3f91c3d3u, 0x3f935a2bu, 0x3f94f4f0u, 0x3f96942du,
    0x3f9837f0u, 0x3f99e046u, 0x3f9b8d3au, 0x3f9d3edau, 0x3f9ef532u, 0x3fa0b051u, 0x3fa27043u, 0x3fa43516u,
    0x3fa5fed7u, 0x3fa7cd94u, 0x3fa9a15bu, 0x3fab7a3au, 0x3fad583fu, 0x3faf3b79u, 0x3fb123f6u, 0x3fb311c4u,
    0x3fb504f3u, 0x3fb6fd92u, 0x3fb8fbafu, 0x3fbaff5bu, 0x3fbd08a4u, 0x3fbf179au, 0x3fc12c4du, 0x3fc346cdu,
    0x3fc5672au, 0x3fc78d75u, 0x3fc9b9beu, 0x3fcbec15u, 0x3fce248cu, 0x3fd06334u, 0x3fd2a81eu, 0x3fd4f35bu,
    0x3fd744fdu, 0x3fd99d16u, 0x3fdbfbb8u, 0x3fde60f5u, 0x3fe0ccdfu, 0x3fe33f89u, 0x3fe5b907u, 0x3fe8396au,
    0x3feac0c7u, 0x3fed4f30u, 0x3fefe4bau, 0x3ff28177u, 0x3ff5257du, 0x3ff7d0dfu, 0x3ffa83b3u, 0x3ffd3e0cu
);
const uint UCRT_EXP_TABLE_LO[64] = uint[64](
    0x00000000u, 0xb1c43fd0u, 0xb34ea7a9u, 0xb2f14c87u, 0x334f9891u, 0xb352c2e6u, 0xb37eda4bu, 0x336a92deu,
    0xb260aba1u, 0x3336fcb7u, 0xb3697465u, 0x330628cdu, 0x33675624u, 0x32bc4f9cu, 0xb32e0212u, 0x32dc8061u,
    0x33231b71u, 0xb359be90u, 0xb30c5563u, 0xb331a601u, 0x33412342u, 0x31fb9715u, 0x30c3125au, 0xb323ec33u,
    0xb32c9d5eu, 0xb3162d36u, 0xb3162b08u, 0xb314ad82u, 0xb22deaf6u, 0xb3252decu, 0xb37c5aa8u, 0x32154889u,
    0x32cfe77au, 0xb266b974u, 0x330ec5f7u, 0xb31bd983u, 0xb3414fe8u, 0xb3130b1au, 0xb2d6663eu, 0xb2976da2u,
    0x320aa837u, 0xb2dd5119u, 0xb37323a2u, 0xb006c6c0u, 0x3228fc24u, 0xb2944353u, 0xb35c1daau, 0xb3286024u,
    0xb2d4a58au, 0xb2f61d41u, 0xb3504a1cu, 0xb37b43e3u, 0xb21eab59u, 0x33657d15u, 0xb2441be6u, 0x33207898u,
    0xb24116deu, 0x3276cca1u, 0xb348464au, 0x32f167ffu, 0x32292436u, 0x336615a2u, 0xb2923758u, 0x31cf486cu
);

float ucrt_expf_fp32(float x) {
    uint abs_bits = floatBitsToUint(x) & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) return x + x;
    if (abs_bits == 0x7f800000u) return x > 0.0 ? x : 0.0;
    if (x > uintBitsToFloat(0x42b17217u)) return uintBitsToFloat(0x7f800000u);
    if (x < uintBitsToFloat(0xc2cff1b4u)) return 0.0;
    // Extreme subnormal outputs cannot change an FP32 attention sum; retain the
    // normal-range UCRT equivalence when scaling the compensated pair.
    if (x < -87.0) return exp(x);

    precise vec2 xd = vec2(x, 0.0);
    precise vec2 c64 = vec2(uintBitsToFloat(0x42b8aa3bu), uintBitsToFloat(0x35a57060u));
    precise vec2 prod = ucrt_df_mul(xd, c64);
    precise float base = roundEven(prod.x);
    precise float prod_delta = prod.x - base;
    precise vec2 residual = ucrt_df_two_sum(prod_delta, prod.y);
    if (residual.x > 0.5 || (residual.x == 0.5 && residual.y > 0.0)) {
        base += 1.0;
    } else if (residual.x < -0.5 || (residual.x == -0.5 && residual.y < 0.0)) {
        base -= 1.0;
    }
    int q = int(base);
    int rem = q % 64;
    if (rem < 0) rem += 64;
    int shift = (q - rem) / 64;

    precise vec2 cln2 = vec2(uintBitsToFloat(0x3c317218u), uintBitsToFloat(0xae02e308u));
    precise vec2 ca = vec2(uintBitsToFloat(0x3e2aaaabu), uintBitsToFloat(0xb1aaaaabu));
    precise vec2 neg_base = vec2(-base, 0.0);
    precise vec2 cb = vec2(0.5, 0.0);
    precise vec2 r = ucrt_df_fma(neg_base, cln2, xd);
    precise vec2 t = ucrt_df_fma(ca, r, cb);
    precise vec2 r2 = ucrt_df_mul(r, r);
    precise vec2 polynomial = ucrt_df_fma(r2, t, r);
    precise vec2 hi = vec2(
        uintBitsToFloat(UCRT_EXP_TABLE_HI[rem]),
        uintBitsToFloat(UCRT_EXP_TABLE_LO[rem]));
    precise vec2 value = ucrt_df_fma(polynomial, hi, hi);
    precise float scale = uintBitsToFloat(uint(shift + 127) << 23u);
    precise float scaled_hi = value.x * scale;
    precise float scaled_lo = value.y * scale;
    return scaled_hi + scaled_lo;
}
#endif
