// Four SIMD groups split the reduction for two adjacent packed rows.
// Each four-lane team consumes one 32-weight Q8_0 block and loads its
// activation elements once for both output columns.
uint local = thread_position_in_threadgroup.x;
uint group = local / 32;
uint lane = local % 32;
uint first_column = 2 * threadgroup_position_in_grid.x;
threadgroup float2 partial[4];
float2 total(0.0f);
for (uint block = 8 * group + lane / 4; block < BLOCKS; block += 32) {
    uint offset = 8 * (lane % 4);
    float activation[8];
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        activation[j] = float(x[block * 32 + offset + j]);
    }
    #pragma unroll
    for (uint col = 0; col < 2; ++col) {
        if (first_column + col < N) {
            size_t packed = (size_t(first_column + col) * BLOCKS + block) * 34;
            half scale = as_type<half>(ushort(ushort(w[packed]) | ushort(w[packed + 1]) << 8));
            float sum = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                sum = fma(float(as_type<char>(w[packed + 2 + offset + j])), activation[j], sum);
            }
            total[col] = fma(float(scale), sum, total[col]);
        }
    }
}
total = simd_sum(total);
if (lane == 0) partial[group] = total;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (local == 0) {
    float2 sum = partial[0] + partial[1] + partial[2] + partial[3];
    y[first_column] = WT(sum.x);
    if (first_column + 1 < N) y[first_column + 1] = WT(sum.y);
}
