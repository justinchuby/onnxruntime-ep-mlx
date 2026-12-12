    constexpr int per_lane = D / 32;
    const uint lane = thread_index_in_simdgroup;
    const int head = threadgroup_position_in_grid.x;
    const int row = threadgroup_position_in_grid.y;
    const int kv_head = head / (q_shape[1] / history_k_shape[1]);
    const int mask_head = mask_shape[1] == 1 ? 0 : head;
    const int64_t mask_row = mask_head * mask_strides[1] + row * mask_strides[2];
    const int prefix = base[0];
    const int last = prefix + row;

    float query[per_lane], numerator[per_lane] = {};
    for (int j = 0; j < per_lane; ++j) {
        const uint col = lane + 32 * j;
        query[j] = q[head * q_strides[1] + row * q_strides[2] + col * q_strides[3]];
    }
    float high = 0.0f, mass = 0.0f;
    for (int key = 0; key <= last; ++key) {
        if (!mask[mask_row + key * mask_strides[3]]) {
            continue;
        }
        const bool retained = key < prefix;
        const int offset = retained ? key : key - prefix;
        const auto ks = retained ? history_k_strides : tail_k_strides;
        const auto vs = retained ? history_v_strides : tail_v_strides;
        const auto kp = (retained ? history_k : tail_k) + kv_head * ks[1] + offset * ks[2];
        const auto vp = (retained ? history_v : tail_v) + kv_head * vs[1] + offset * vs[2];
        float dot = 0.0f;
        for (int j = 0; j < per_lane; ++j) {
            dot += query[j] * float(kp[(lane + 32 * j) * ks[3]]);
        }
        const float score = simd_sum(dot) * scale[0];
        const float next_high = mass == 0.0f ? score : max(high, score);
        const float prev_weight = mass == 0.0f ? 0.0f : exp(high - next_high);
        const float weight = exp(score - next_high);
        for (int j = 0; j < per_lane; ++j) {
            numerator[j] = numerator[j] * prev_weight + weight * float(vp[(lane + 32 * j) * vs[3]]);
        }
        mass = mass * prev_weight + weight;
        high = next_high;
    }
    const int64_t out_row = (int64_t(head) * q_shape[2] + row) * D;
    for (int j = 0; j < per_lane; ++j) {
        y[out_row + lane + 32 * j] = mass == 0.0f ? 0.0f : numerator[j] / mass;
    }
