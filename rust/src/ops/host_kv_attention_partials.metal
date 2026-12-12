constexpr int per_lane = D / 32;
const uint lane = thread_index_in_simdgroup;
const uint head = threadgroup_position_in_grid.x;
const uint block = threadgroup_position_in_grid.y;
const uint kv_head = head / GROUP;
const float scale = as_type<float>(SCALE);
const long write_row = long(slot[0]);
float query[per_lane], sum_v[per_lane];
for (int j = 0; j < per_lane; ++j) {
    const uint d = lane * per_lane + j;
    query[j] = q[head * D + d] * scale;
    sum_v[j] = 0;
}
float peak = -INFINITY;
float sum = 0;
for (uint row = block; row < CAP; row += BLOCKS) {
    if (!mask[row]) continue;
    const bool updated = long(row) == write_row;
    const uint base = (kv_head * CAP + row) * D + lane * per_lane;
    const uint new_base = kv_head * D + lane * per_lane;
    float score = 0;
    for (int j = 0; j < per_lane; ++j) {
        const float key = updated ? float(kn[new_base + j]) : float(k[base + j]);
        score += query[j] * key;
    }
    score = simd_sum(score);
    const float next_peak = sum == 0 ? score : max(peak, score);
    const float keep = sum == 0 ? 0 : fast::exp(peak - next_peak);
    const float weight = fast::exp(score - next_peak);
    sum = sum * keep + weight;
    peak = next_peak;
    for (int j = 0; j < per_lane; ++j) {
        const float value = updated ? float(vn[new_base + j]) : float(v[base + j]);
        sum_v[j] = sum_v[j] * keep + value * weight;
    }
}
const uint offset = (head * BLOCKS + block) * (D + 2);
if (lane == 0) {
    y[offset + D] = sum;
    y[offset + D + 1] = peak;
}
for (int j = 0; j < per_lane; ++j) {
    y[offset + lane * per_lane + j] = sum_v[j];
}
