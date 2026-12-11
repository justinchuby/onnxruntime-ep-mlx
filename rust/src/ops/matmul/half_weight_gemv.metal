uint local = thread_position_in_threadgroup.x;
uint subgroup = local / 32;
uint lane = local % 32;
uint column_in_tile = TRANSPOSE ? lane / 8 : lane % 4;
uint part = TRANSPOSE ? lane % 8 : lane / 4;
uint column = 4 * threadgroup_position_in_grid.x + column_in_tile;
threadgroup float partials[4][4];
float sum = 0.0f;
if (column < N) {
    for (uint i = subgroup * 8 + part; i < K; i += 32) {
        size_t index = TRANSPOSE ? size_t(column) * K + i : size_t(i) * N + column;
        sum = fma(float(x[i]), float(w[index]), sum);
    }
}
if (TRANSPOSE) {
    sum += simd_shuffle_down(sum, 4);
    sum += simd_shuffle_down(sum, 2);
    sum += simd_shuffle_down(sum, 1);
} else {
    sum += simd_shuffle_down(sum, 16);
    sum += simd_shuffle_down(sum, 8);
    sum += simd_shuffle_down(sum, 4);
}
if (part == 0) partials[subgroup][column_in_tile] = sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (local < 4 && 4 * threadgroup_position_in_grid.x + local < N) {
    y[4 * threadgroup_position_in_grid.x + local] = partials[0][local] +
        partials[1][local] + partials[2][local] + partials[3][local];
}
