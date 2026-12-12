// Explicit test-feature fixture. Never linked into a production plugin.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mlx/c/array.h>
#include <mlx/c/stream.h>
#include <mlx/mlx.h>
#include <mlx/primitives.h>
#include <mlx/backend/metal/device.h>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <stdexcept>

namespace mx = mlx::core;
namespace {
struct Control {
  id<MTLSharedEvent> gate;
  std::atomic<bool> encoded{false};
  std::atomic<bool> completed{false};
  std::atomic<float> value{0};
  std::atomic<int> output_donatable{-1};
  std::atomic<int> donation_reused{-1};
  int mode;
  explicit Control(int selected_mode) : mode(selected_mode) {
    gate = [MTLCreateSystemDefaultDevice() newSharedEvent];
    if (!gate) throw std::runtime_error("completion probe requires Metal shared events");
  }
};
using ProbeControlRef = std::shared_ptr<Control>;
class Read final : public mx::Primitive {
 public:
  Read(mx::Stream stream, ProbeControlRef control, bool publish_result = true)
      : mx::Primitive(stream), control_(std::move(control)), publish_result_(publish_result) {}
  const char* name() const override { return "CompletionTestRead"; }
  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("completion probe requires a GPU stream");
  }
  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    auto& output = outputs.at(0);
    output.set_data(mx::allocator::malloc(output.nbytes()));
    auto& encoder = mx::metal::get_command_encoder(stream());
    encoder.end_encoding();
    auto command = (__bridge id<MTLCommandBuffer>)(void*)encoder.get_command_buffer();
    auto input = (__bridge id<MTLBuffer>)inputs.at(0).buffer().ptr();
    auto destination = (__bridge id<MTLBuffer>)output.buffer().ptr();
    [command encodeWaitForEvent:control_->gate value:1];
    auto blit = [command blitCommandEncoder];
    [blit copyFromBuffer:input sourceOffset:inputs.at(0).offset()
               toBuffer:destination destinationOffset:0 size:output.nbytes()];
    [blit endEncoding];
    // Every submitted command buffer pins its own Control/shared event,
    // including first Read if a later submission fails before final Read.
    auto control = control_;
    const bool publish = publish_result_;
    [command addCompletedHandler:^(id<MTLCommandBuffer> done) {
      // Only the final independent copy may read CPU bytes. Reading the first
      // output here could race the later in-place negative GPU write.
      if (publish && done.status == MTLCommandBufferStatusCompleted) {
        control->value.store(*static_cast<const float*>(destination.contents), std::memory_order_release);
        control->completed.store(true, std::memory_order_release);
      }
    }];
    if (publish_result_) {
      // Publish encoded only after the whole donation chain was submitted.
      control_->encoded.store(true, std::memory_order_release);
    }
    if (control_->mode == 4) throw std::runtime_error("injected completion primitive error after encode");
  }
 private:
  ProbeControlRef control_;
  bool publish_result_;
};
}
extern "C" void* nxrt_mlx_probe_create(int mode) noexcept {
  try { return new ProbeControlRef(std::make_shared<Control>(mode)); }
  catch (...) { return nullptr; }
}
extern "C" void nxrt_mlx_probe_destroy(void* raw) noexcept { delete static_cast<ProbeControlRef*>(raw); }
extern "C" void nxrt_mlx_probe_open(void* raw) noexcept { (*static_cast<ProbeControlRef*>(raw))->gate.signaledValue = 1; }
extern "C" int nxrt_mlx_probe_encoded(void* raw) noexcept {
  return (*static_cast<ProbeControlRef*>(raw))->encoded.load(std::memory_order_acquire);
}
extern "C" int nxrt_mlx_probe_output_donatable(void* raw) noexcept {
  return (*static_cast<ProbeControlRef*>(raw))->output_donatable.load(std::memory_order_acquire);
}
extern "C" int nxrt_mlx_probe_donation_reused(void* raw) noexcept {
  return (*static_cast<ProbeControlRef*>(raw))->donation_reused.load(std::memory_order_acquire);
}
extern "C" int nxrt_mlx_probe_result(void* raw, float* value) noexcept {
  auto& control = *static_cast<ProbeControlRef*>(raw);
  if (!control->completed.load(std::memory_order_acquire)) return 0;
  *value = control->value.load(std::memory_order_acquire); return 1;
}
extern "C" int nxrt_mlx_probe_submit(void* raw, mlx_array input, mlx_stream stream,
                                      char* error, size_t capacity) noexcept {
  try {
    auto& array = *static_cast<mx::array*>(input.ctx);
    if (array.dtype() != mx::float32 || array.size() == 0)
      throw std::runtime_error("completion probe requires a nonempty float32 input");
    auto control = *static_cast<ProbeControlRef*>(raw);
    auto execution_stream = *static_cast<mx::Stream*>(stream.ctx);
    if (control->mode == 5) {
      std::optional<mx::array> output;
      output.emplace(array.shape(), array.dtype(),
          std::make_shared<Read>(execution_stream, control, false), std::vector<mx::array>{array});
      mx::async_eval(*output);
      control->output_donatable.store(output->is_donatable(), std::memory_order_release);
      const void* original_output_buffer = output->buffer().ptr();
      auto negated = mx::negative(*output, execution_stream);
      // Only the next primitive now owns the source descriptor. Completion
      // storage leases must keep its bytes live without preventing donation.
      output.reset();
      mx::async_eval(negated);
      control->donation_reused.store(negated.buffer().ptr() == original_output_buffer,
                                     std::memory_order_release);
      // Keep the final observation in a separate buffer. Its callback cannot
      // race a later in-place write to the donated first output.
      mx::array result(negated.shape(), negated.dtype(),
          std::make_shared<Read>(execution_stream, control), {negated});
      mx::async_eval(result);
    } else {
      mx::array output(array.shape(), array.dtype(),
          std::make_shared<Read>(execution_stream, control), {array});
      mx::async_eval(output);
      control->output_donatable.store(output.is_donatable(), std::memory_order_release);
    }

    return 0;
  } catch (const std::exception& failure) {
    if (capacity) std::snprintf(error, capacity, "%s", failure.what());
    return 1;
  } catch (...) {
    if (capacity) std::snprintf(error, capacity, "completion probe failed after encoding");
    return 1;
  }
}

extern "C" int nxrt_mlx_probe_interval_receipts(char* error, size_t capacity) noexcept {
  try {
    auto device = MTLCreateSystemDefaultDevice();
    auto queue = [device newCommandQueue];
    auto gate = [device newSharedEvent];
    constexpr std::array<uint32_t, 6> initial{91, 92, 93, 94, 95, 96};
    constexpr std::array<uint32_t, 2> rows{17, 29};
    auto source = [device newBufferWithBytes:rows.data() length:sizeof(rows)
                                    options:MTLResourceStorageModeShared];
    auto target = [device newBufferWithBytes:initial.data() length:sizeof(initial)
                                    options:MTLResourceStorageModeShared];
    if (!queue || !gate || !source || !target)
      throw std::runtime_error("interval receipt fixture needs a Metal queue, event and shared buffers");

    struct ReleaseGate {
      id<MTLSharedEvent> event;
      ~ReleaseGate() { event.signaledValue = 2; }
    } release{gate};

    auto submit = [&](size_t source_row, size_t target_row, uint64_t gate_value) {
      auto receipt = [queue commandBuffer];
      if (!receipt) throw std::runtime_error("cannot create the Metal write command buffer");
      [receipt encodeWaitForEvent:gate value:gate_value];
      auto blit = [receipt blitCommandEncoder];
      if (!blit) throw std::runtime_error("cannot encode the Metal interval write");
      [blit copyFromBuffer:source sourceOffset:source_row * sizeof(uint32_t)
                  toBuffer:target destinationOffset:target_row * sizeof(uint32_t)
                      size:sizeof(uint32_t)];
      [blit endEncoding];
      [receipt commit];
      return receipt;
    };
    auto first = submit(0, 1, 1);
    auto second = submit(1, 4, 2);

    // This output has no dependency on the retained buffer's write queue.
    auto unrelated = mx::add(mx::array(2.0f), mx::array(3.0f), mx::Device::gpu);
    mx::eval(unrelated);
    if (unrelated.item<float>() != 5.0f ||
        first.status >= MTLCommandBufferStatusCompleted ||
        second.status >= MTLCommandBufferStatusCompleted)
      throw std::runtime_error("unrelated MLX readback must not certify the gated resident writes");

    gate.signaledValue = 1;
    [first waitUntilCompleted];
    if (first.status != MTLCommandBufferStatusCompleted ||
        second.status >= MTLCommandBufferStatusCompleted)
      throw std::runtime_error("first receipt must complete only its own interval");
    gate.signaledValue = 2;
    [second waitUntilCompleted];
    if (second.status != MTLCommandBufferStatusCompleted)
      throw std::runtime_error("second interval write did not complete");

    constexpr std::array<uint32_t, 6> expected{91, 17, 93, 94, 29, 96};
    const auto* actual = static_cast<const uint32_t*>(target.contents);
    for (size_t i = 0; i < expected.size(); ++i) {
      if (actual[i] != expected[i])
        throw std::runtime_error("resident write changed the wrong interval or a guard row");
    }
    return 0;
  } catch (const std::exception& failure) {
    if (capacity) std::snprintf(error, capacity, "%s", failure.what());
    return 1;
  }
}
