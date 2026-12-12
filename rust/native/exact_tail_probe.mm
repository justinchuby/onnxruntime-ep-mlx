// Test-only, synchronous Metal submission over retained original K/V buffers.
#import <Metal/Metal.h>
#include <mlx/c/array.h>
#include <mlx/mlx.h>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace mx = mlx::core;
namespace {
struct Submission {
  id<MTLCommandBuffer> command;
  id<MTLBuffer> result;
  // Retain MLX Data, not just the Metal buffers: an allocator may recycle
  // still-live MTLBuffer objects after its last array drops.
  std::vector<mx::array> inputs;
};

struct Arguments {
  int query_heads, kv_heads, rows, capacity, mask_heads, base;
  float scale;
};

std::string program(const char* body, int width) {
  return std::string(R"(
#include <metal_stdlib>
using namespace metal;
struct Arguments {
  int query_heads, kv_heads, rows, capacity, mask_heads, base;
  float scale;
};
kernel void exact_tail(device const float* q [[buffer(0)]],
                       device const half* history_k [[buffer(1)]],
                       device const half* history_v [[buffer(2)]],
                       device const half* tail_k [[buffer(3)]],
                       device const half* tail_v [[buffer(4)]],
                       device const uchar* mask [[buffer(5)]],
                       device float* y [[buffer(6)]],
                       constant Arguments& a [[buffer(7)]],
                       uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                       uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {
)") + "constexpr int D = " + std::to_string(width) + ";\n" + R"(
    const int q_shape[] = {1, a.query_heads, a.rows, D};
    const int history_k_shape[] = {1, a.kv_heads, a.capacity, D};
    const int mask_shape[] = {1, a.mask_heads, a.rows, a.capacity};
    const long4 q_strides = long4(0, long(a.rows) * D, D, 1);
    const long4 history_k_strides = long4(0, long(a.capacity) * D, D, 1);
    const long4 history_v_strides = history_k_strides;
    const long4 tail_k_strides = q_strides;
    const long4 tail_v_strides = tail_k_strides;
    const long4 mask_strides = long4(0, long(a.rows) * a.capacity, a.capacity, 1);
    const int base[] = {a.base};
    const float scale[] = {a.scale};
)" + body + "\n}\n";
}
}

extern "C" int nxrt_mlx_exact_retained_tail(
    const mlx_array* handles, const char* body, int base, float scale,
    int fault, float* output, size_t output_count,
    char* error, size_t error_capacity) noexcept {
  @autoreleasepool {
    std::unique_ptr<Submission> submission;
    bool may_have_submitted = false;
    auto failure = [&](const char* reason) {
      if (error_capacity) std::snprintf(error, error_capacity, "%s", reason);
      if (!may_have_submitted) return 1;
      @try {
        auto status = submission->command.status;
        if (status == MTLCommandBufferStatusCommitted ||
            status == MTLCommandBufferStatusScheduled) {
          [submission->command waitUntilCompleted];
          status = submission->command.status;
        }
        if (status == MTLCommandBufferStatusCompleted ||
            status == MTLCommandBufferStatusError) return 1;
      } @catch (NSException* exception) {
        if (error_capacity) std::snprintf(error, error_capacity,
            "%s; cannot join private Metal command: %s", reason,
            exception.reason.UTF8String ?: "unknown Metal exception");
      }
      // No callback, status or exception gives us a terminal receipt. Never
      // give the allocator back storage that the command might still access.
      (void)submission.release();
      return 2;
    };
    @try {
     try {
      std::array<id<MTLBuffer>, 6> buffers;
      std::array<NSUInteger, 6> offsets;
      for (size_t i = 0; i < buffers.size(); ++i) {
        const auto& array = *static_cast<const mx::array*>(handles[i].ctx);
        if (!array.flags().row_contiguous || array.offset() < 0 ||
            ((i == 1 || i == 2) && array.is_donatable())) {
          throw std::runtime_error("exact tail requires contiguous storage and non-donatable retained history");
        }
        buffers[i] = (__bridge id<MTLBuffer>)array.buffer().ptr();
        offsets[i] = array.offset();
        if (!buffers[i] || offsets[i] > buffers[i].length ||
            array.nbytes() > buffers[i].length - offsets[i]) {
          throw std::runtime_error("exact tail input is outside its original Metal buffer");
        }
      }
      const auto& query = *static_cast<const mx::array*>(handles[0].ctx);
      const auto& history = *static_cast<const mx::array*>(handles[1].ctx);
      const auto& mask = *static_cast<const mx::array*>(handles[5].ctx);
      if (query.size() != output_count) {
        throw std::runtime_error("exact tail output does not match the query volume");
      }
      auto device = buffers[1].device;
      for (auto buffer : buffers) {
        if (buffer.device != device) {
          throw std::runtime_error("exact tail inputs must share one Metal device");
        }
      }
      auto source = program(body, query.shape(3));
      NSError* failure = nil;
      auto library = [device newLibraryWithSource:@(source.c_str()) options:nil error:&failure];
      auto function = [library newFunctionWithName:@"exact_tail"];
      if (!function) {
        throw std::runtime_error(failure ? failure.localizedDescription.UTF8String
                                          : "exact tail Metal function is missing");
      }
      auto pipeline = [device newComputePipelineStateWithFunction:function error:&failure];
      auto result = [device newBufferWithLength:output_count * sizeof(float)
                                         options:MTLResourceStorageModeShared];
      auto queue = [device newCommandQueue];
      auto command = [queue commandBuffer];
      if (!pipeline || !result || !command) {
        throw std::runtime_error(failure ? failure.localizedDescription.UTF8String
                                          : "exact tail could not create pipeline, output or command");
      }
      submission = std::make_unique<Submission>();
      submission->command = command;
      submission->result = result;
      submission->inputs.reserve(buffers.size());
      for (size_t i = 0; i < buffers.size(); ++i)
        submission->inputs.push_back(*static_cast<const mx::array*>(handles[i].ctx));
      auto encoder = [command computeCommandEncoder];
      if (!encoder) throw std::runtime_error("exact tail could not create a compute encoder");
      [encoder setComputePipelineState:pipeline];
      for (size_t i = 0; i < buffers.size(); ++i) {
        [encoder setBuffer:buffers[i] offset:offsets[i] atIndex:i];
      }
      Arguments args{query.shape(1), history.shape(1), query.shape(2),
                     history.shape(2), mask.shape(1), base, scale};
      [encoder setBuffer:result offset:0 atIndex:6];
      [encoder setBytes:&args length:sizeof(args) atIndex:7];
      [encoder dispatchThreadgroups:MTLSizeMake(args.query_heads, args.rows, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      [encoder endEncoding];
      may_have_submitted = true;
      [command commit];
#ifdef NXRT_COMPACT_TAIL_TEST_PROBE
      if (fault == 2) {
        // A genuine submit, then lose the receipt: do not wait or read status.
        if (error_capacity) std::snprintf(error, error_capacity,
            "injected lost exact retained-tail receipt after Metal commit");
        (void)submission.release();
        return 2;
      }
      if (fault == 1) throw std::runtime_error("injected exact retained-tail failure after Metal commit");
#else
      (void)fault;
#endif
      [command waitUntilCompleted];
      if (command.status != MTLCommandBufferStatusCompleted) {
        throw std::runtime_error(command.error ? command.error.localizedDescription.UTF8String
                                                : "exact tail Metal command ended without completing");
      }
      std::memcpy(output, result.contents, output_count * sizeof(float));
      return 0;
     } catch (const std::exception& cause) {
       return failure(cause.what());
     } catch (...) {
       return failure("unknown exact tail Metal error");
     }
    } @catch (NSException* exception) {
      return failure(exception.reason.UTF8String ?: "unknown Metal exception");
    }
  }
}
