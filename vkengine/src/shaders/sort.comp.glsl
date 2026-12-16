#version 450
#extension GL_GOOGLE_include_directive : require
#include "sort.inc.glsl"
layout(binding = 2, std430) buffer Data { uint data[]; };
layout(local_size_x = 128) in;

// Scratch follows the fixed draw commands. Each batch has a disjoint
// range containing [depth scale, ranks, block histograms].

shared uint work[128];
void main() {
    uint lane = gl_LocalInvocationIndex;
    uint block = groupIndex();
    uint blocks = (count + 127u) / 128u;
    if (block >= blocks) return;
    uint i = block * 128u + lane;
    uint ranks = scratch + 1u;
    uint hist = ranks + count;
#if defined(REDUCE)
    uint key = 0u;
    for (uint j = lane; j < count; j += 128u) {
        uint cmd = (base + j) * 5u;
        uint k = data[cmd + 2u];
        if (data[cmd + 1u] != 0u && k < 0x7f800000u) key = max(key, k);
    }
    work[lane] = key;
    barrier();
    for (uint step = 64u; step > 0u; step >>= 1u) {
        if (lane < step) work[lane] = max(work[lane], work[lane + step]);
        barrier();
    }
    if (lane == 0u) {
        float farDepth = uintBitsToFloat(work[0]);
        farDepth = log2(1.0 + farDepth);
        data[scratch] = floatBitsToUint(30.0 / max(1e-6, farDepth));
    }
#elif defined(HISTOGRAM)
    // Four words per bin form a bit set of lanes. Counting lower bits gives
    // a deterministic rank even if the GPU schedules lanes out of order.
    work[lane] = 0u;
    barrier();
    uint bin = 31u;
    uint word = lane / 32u;
    uint bit = 1u << (lane % 32u);
    if (i < count) {
        uint cmd = (base + i) * 5u;
        if (data[cmd + 1u] != 0u) {
            float z = uintBitsToFloat(data[cmd + 2u]);
            // 30 logarithmic depth bins, plus a tail for nonfinite keys and culled draws.
            bin = isinf(z) || isnan(z) ? 30u : min(29u, uint(log2(1.0 + z) * uintBitsToFloat(data[scratch])));
        }
        atomicOr(work[bin * 4u + word], bit);
    }
    barrier();
    if (lane < 32u) {
        uint total = 0u;
        for (uint w = 0u; w < 4u; ++w) total += bitCount(work[lane * 4u + w]);
        data[hist + block * 32u + lane] = total;
    }
    if (i < count) {
        uint rank = bitCount(work[bin * 4u + word] & (bit - 1u));
        for (uint w = 0u; w < word; ++w) rank += bitCount(work[bin * 4u + w]);
        data[ranks + i] = bin * 128u + rank;
    }
#elif defined(PREFIX)
    // One lane per bin scans blocks in input order.
    if (lane < 32u) {
        uint sum = 0u;
        for (uint b = 0u; b < blocks; ++b) {
            uint pos = hist + b * 32u + lane;
            uint n = data[pos];
            data[pos] = sum;
            sum += n;
        }
        work[lane] = sum;
    }
    barrier();
    if (lane < 32u) {
        uint start = 0u;
        for (uint j = 0u; j < lane; ++j) start += work[j];
        for (uint b = 0u; b < blocks; ++b) data[hist + b * 32u + lane] += start;
    }
#elif defined(SCATTER)
    if (i >= count) return;
    uint packed = data[ranks + i];
    uint bin = packed / 128u;
    uint dst = (base + data[hist + block * 32u + bin] + packed % 128u) * 5u;
    Candidate c = candidates[base + i];
    data[dst] = c.index_count;
    data[dst + 1u] = uint(bin != 31u);
    data[dst + 2u] = c.first_index;
    data[dst + 3u] = uint(c.vertex_offset);
    data[dst + 4u] = base + i;
#endif
}
