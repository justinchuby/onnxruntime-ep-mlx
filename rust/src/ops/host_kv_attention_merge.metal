constexpr int per_lane = D / 32;
const uint lane = thread_index_in_simdgroup;
const uint head = threadgroup_position_in_grid.x;
const uint base = head * BLOCKS * (D + 2);
float peak = -INFINITY;
for (uint block = lane; block < BLOCKS; block += 32) {
    peak = max(peak, partial[base + block * (D + 2) + D + 1]);
}
peak = simd_max(peak);
float sum = 0;
float values[per_lane];
for (int j = 0; j < per_lane; ++j) values[j] = 0;
for (uint block = 0; block < BLOCKS; ++block) {
    const uint offset = base + block * (D + 2);
    const float count = partial[offset + D];
    if (count == 0) continue;
    const float weight = fast::exp(partial[offset + D + 1] - peak);
    sum += weight * count;
    for (int j = 0; j < per_lane; ++j) {
        values[j] += weight * partial[offset + lane * per_lane + j];
    }
}
for (int j = 0; j < per_lane; ++j) {
    y[head * D + lane * per_lane + j] = sum == 0 ? 0 : values[j] / sum;
}
