#version 450

layout(local_size_x = 64) in;
layout(push_constant) uniform Params {
    uint transmissionCount;
    uint redrawCount;
    uint width;
    uint height;
    uint levels;
};

// A scalar array keeps VkDispatchIndirectCommand tightly packed (12 bytes).
layout(binding = 0, std430) buffer Visibility {
    uint visible;
    uint dispatchWords[];
};
layout(binding = 1, std430) buffer TransmissionIndices {
    uint visibleForHost;
    uint indices[];
};
struct IndexedCommand {
    uint indexCount;
    uint instanceCount;
    uint firstIndex;
    int vertexOffset;
    uint firstInstance;
};
layout(binding = 2, std430) writeonly buffer Late { IndexedCommand late[]; };
layout(binding = 3, std430) writeonly buffer Redraw { IndexedCommand redraw[]; };

void main() {
    uint lane = gl_LocalInvocationIndex;
    // Level zero stays reserved even when resolved by the opaque attachment.
    if (lane < levels) {
        dispatchWords[3u * lane] = (max(width >> lane, 1u) + 7u) / 8u;
        dispatchWords[3u * lane + 1u] = (max(height >> lane, 1u) + 7u) / 8u;
        dispatchWords[3u * lane + 2u] = visible;
    }
    if (lane == 0u) visibleForHost = visible;
    if (visible != 0u) return;

    // The late pass also contains ordinary blends. Preserve their commands.
    for (uint i = lane; i < transmissionCount; i += gl_WorkGroupSize.x)
        late[indices[i]].instanceCount = 0u;
    for (uint i = lane; i < redrawCount; i += gl_WorkGroupSize.x)
        redraw[i].instanceCount = 0u;
}
