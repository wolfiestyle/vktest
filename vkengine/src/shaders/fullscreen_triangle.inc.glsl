vec4 fullscreenTrianglePosition(int vertexIndex, float depth) {
    // The three vertices are (-1, -1), (3, -1), and (-1, 3).
    int x = (vertexIndex & 1) * 4 - 1;
    int y = ((vertexIndex >> 1) & 1) * 4 - 1;
    return vec4(x, y, depth, 1.0);
}
