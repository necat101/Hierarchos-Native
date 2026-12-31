#include "android_fp32.glsl"

layout(local_size_x=16, local_size_y=16) in;
layout(binding=0, std430) readonly buffer A { float a[]; };
layout(binding=1, std430) readonly buffer B { float b[]; };
layout(binding=2, std430) writeonly buffer C { float c[]; };
layout(push_constant) uniform Shape { uint rows; uint inputs; uint outputs; } pc;

// Same descriptors and launch geometry as linear_{input,weight}_grad.
// The scaled CPU matrix product splits the measured large K in two panels.
bool split_output_panels() {
    return pc.outputs == 320u;
}

void main() {
    uint x = gl_GlobalInvocationID.x, y = gl_GlobalInvocationID.y;
    if (x >= pc.inputs) return;
#ifdef WEIGHT_GRAD
    if (y >= pc.outputs) return;
    float sum = 0.0;
#ifdef ANDROID_AVX2_PROJECTOR
    // Three-row outer products. Sum the first two rounded products,
    // then accumulate the odd tail with a single FMA.
    precise float p0 = a[x] * b[y];
    precise float p1 = a[pc.inputs + x] * b[pc.outputs + y];
    precise float pair = p0 + p1;
    sum = madd(a[2u * pc.inputs + x], b[2u * pc.outputs + y], pair);
#elif defined(ANDROID_AVX2_WEIGHT_GRAD_TAIL)
    // Pinned ATen AVX2 SGEMM: six output rows per microkernel; a two-row
    // remainder uses the two-accumulator scalar tail with separate mul+add.
    // The two-row remainder path exists only after at least one full
    // six-row microkernel block, and only in columns covered by a full
    // sixteen-wide vector body; smaller matrices and column remainders use
    // the ordinary reduction. Only the projected-training AVX2 oracle
    // contract selects this variant; shared-image and full-training jobs use
    // the serial FMA reduction below.
    uint vector_body = (pc.inputs / 16u) * 16u;
    // The panelled GEMM uses serial FMA for the full weight tile,
    // including its last two rows. Only the small GEMM uses this tail.
    if (!split_output_panels() && pc.outputs >= 8u && pc.outputs % 6u == 2u
        && x < vector_body && y >= pc.outputs - 2u) {
        precise float even = 0.0;
        precise float odd = 0.0;
        for (uint r = 0u; r + 1u < pc.rows; r += 2u) {
            precise float pe = a[r * pc.inputs + x] * b[r * pc.outputs + y];
            precise float po = a[(r + 1u) * pc.inputs + x] * b[(r + 1u) * pc.outputs + y];
            even = even + pe;
            odd = odd + po;
        }
        if ((pc.rows & 1u) != 0u) {
            uint r = pc.rows - 1u;
            precise float p = a[r * pc.inputs + x] * b[r * pc.outputs + y];
            even = even + p;
        }
        precise float result = even + odd;
        sum = result;
    } else {
        for (uint r = 0u; r < pc.rows; ++r)
            sum = madd(a[r * pc.inputs + x], b[r * pc.outputs + y], sum);
    }
#else
    for (uint r = 0u; r < pc.rows; ++r)
        sum = madd(a[r * pc.inputs + x], b[r * pc.outputs + y], sum);
#endif
#else
    if (y >= pc.rows) return;
#ifdef ANDROID_AVX2_PROJECTOR
    // The narrow three-row GEMM has two independent accumulator chains.
    precise float even = 0.0;
    precise float odd = 0.0;
    for (uint k = 0u; k < pc.outputs; k += 2u) {
        even = madd(a[y * pc.outputs + k], b[k * pc.inputs + x], even);
        odd = madd(a[y * pc.outputs + k + 1u], b[(k + 1u) * pc.inputs + x], odd);
    }
    precise float sum = even + odd;
#else
    // The reference linear input-gradient reduction is one serial FMA panel
    // for both source weight layouts, except K=320 which splits into two
    // 160-wide panels. Conv1D activations with intermediate width 256 keep
    // the single 256-wide panel; splitting it changes the reference words.
    uint panel = split_output_panels() ? pc.outputs / 2u : pc.outputs;
    precise float sum = 0.0;
    for (uint start = 0u; start < pc.outputs; start += panel) {
        float dot = 0.0;
        for (uint i = start; i < start + panel; ++i)
            dot = madd(a[y * pc.outputs + i], b[i * pc.inputs + x], dot);
        sum += dot;
    }
#endif
#endif
    c[y * pc.inputs + x] = sum;
}
