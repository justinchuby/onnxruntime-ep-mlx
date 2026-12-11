// Each SIMD group computes two output columns for one routed expert.
// Eight lanes share a block; their loaded activation elements are reused.
uint lane = thread_position_in_threadgroup.x;
uint route = threadgroup_position_in_grid.y;
uint expert = uint(indices[route]);
size_t row_offset = size_t(route / S) * BLOCKS * 256;
uint first_column = 2 * threadgroup_position_in_grid.x;
uint quarter = (lane % 8) / 4;
uint offset = (lane % 4) * 8;
float2 result(0.0f);
for (uint block = lane / 8; block < BLOCKS; block += 4) {
    float4 low[4];
    float4 high[4];
    float4 sums;
    #pragma unroll
    for (uint segment = 0; segment < 4; ++segment) {
        uint sub = 2 * quarter + 4 * (segment / 2) + segment % 2;
        size_t at = row_offset + block * 256 + sub * 32 + offset;
        low[segment] = float4(x[at], x[at + 1], x[at + 2], x[at + 3]);
        high[segment] = float4(x[at + 4], x[at + 5], x[at + 6], x[at + 7]);
        sums[segment] = dot(low[segment] + high[segment], float4(1.0f));
    }
    #pragma unroll
    for (uint col = 0; col < 2; ++col) {
        if (first_column + col < N) {
            const device uchar* packed = w + ((size_t(expert) * N + first_column + col)
                                              * BLOCKS + block) * 144;
            float d = float(as_type<half>(ushort(ushort(packed[0]) | ushort(packed[1]) << 8)));
            float m = float(as_type<half>(ushort(ushort(packed[2]) | ushort(packed[3]) << 8)));
            float scaled = 0.0f;
            float bias = 0.0f;
            #pragma unroll
            for (uint segment = 0; segment < 4; ++segment) {
                uint sub = 2 * quarter + 4 * (segment / 2) + segment % 2;
                uint scale = packed[4 + sub % 4];
                uint minimum = packed[8 + sub % 4];
                if (segment >= 2) {
                    uint upper = packed[12 + sub % 4];
                    scale = (upper & 15u) | ((scale >> 6) << 4);
                    minimum = (upper >> 4) | ((minimum >> 6) << 4);
                }
                const device uchar* codes = packed + 16 + (sub / 2) * 32 + offset;
                uint shift = 4 * (segment % 2);
                uchar4 q0(codes[0], codes[1], codes[2], codes[3]);
                uchar4 q1(codes[4], codes[5], codes[6], codes[7]);
                float4 a = float4((q0 >> shift) & uchar4(15));
                float4 b = float4((q1 >> shift) & uchar4(15));
                scaled += float(scale & 63u) * dot(low[segment] * a + high[segment] * b, float4(1.0f));
                bias += float(minimum & 63u) * sums[segment];
            }
            result[col] += d * scaled - m * bias;
        }
    }
}
result = simd_sum(result);
if (lane == 0) {
    size_t output = size_t(route) * N + first_column;
    y[output] = WT(result.x);
    if (first_column + 1 < N) y[output + 1] = WT(result.y);
}
