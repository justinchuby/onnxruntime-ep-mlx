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

namespace {
struct IntervalProbe {
  id<MTLCommandQueue> queue;
  id<MTLSharedEvent> gate;
  id<MTLBuffer> source;
  id<MTLBuffer> target;
  uint64_t next_submission = 1;
  size_t outstanding = 0;

  IntervalProbe() {
    auto device = MTLCreateSystemDefaultDevice();
    queue = [device newCommandQueue];
    gate = [device newSharedEvent];
    constexpr std::array<uint32_t, 6> initial{91, 92, 93, 94, 95, 96};
    constexpr std::array<uint32_t, 2> rows{17, 29};
    source = [device newBufferWithBytes:rows.data() length:sizeof(rows)
                                options:MTLResourceStorageModeShared];
    target = [device newBufferWithBytes:initial.data() length:sizeof(initial)
                                options:MTLResourceStorageModeShared];
    if (!queue || !gate || !source || !target)
      throw std::runtime_error("interval receipt fixture needs a Metal queue, event and shared buffers");
  }

  ~IntervalProbe() { gate.signaledValue = UINT64_MAX; }
};

using IntervalOwner = std::shared_ptr<IntervalProbe>;
struct IntervalReceipt {
  IntervalOwner owner;
  id<MTLCommandBuffer> command;
  uint64_t submission;
  size_t start;
  bool waited = false;
};

std::unique_ptr<IntervalReceipt> submit_interval(
    const IntervalOwner& owner, size_t source_row, size_t target_row, uint64_t gate_value) {
  if (source_row >= 2 || target_row >= 6 || gate_value == 0 ||
      owner->next_submission == UINT64_MAX)
    throw std::runtime_error("invalid Metal receipt fixture rows, gate, or submission count");
  auto command = [owner->queue commandBuffer];
  if (!command) throw std::runtime_error("cannot create the Metal write command buffer");
  [command encodeWaitForEvent:owner->gate value:gate_value];
  auto blit = [command blitCommandEncoder];
  if (!blit) throw std::runtime_error("cannot encode the Metal interval write");
  auto start = target_row * sizeof(uint32_t);
  [blit copyFromBuffer:owner->source sourceOffset:source_row * sizeof(uint32_t)
              toBuffer:owner->target destinationOffset:start size:sizeof(uint32_t)];
  [blit endEncoding];
  auto receipt = std::make_unique<IntervalReceipt>(
      IntervalReceipt{owner, command, owner->next_submission++, start});
  ++owner->outstanding;
  [command commit];
  return receipt;
}
}

extern "C" void* nxrt_mlx_probe_interval_create() noexcept {
  try { return new IntervalOwner(std::make_shared<IntervalProbe>()); }
  catch (...) { return nullptr; }
}
extern "C" void nxrt_mlx_probe_interval_destroy(void* raw) noexcept {
  auto owner = static_cast<IntervalOwner*>(raw);
  (*owner)->gate.signaledValue = UINT64_MAX;
  delete owner;
}
extern "C" void nxrt_mlx_probe_interval_open(void* raw, uint64_t gate) noexcept {
  auto event = (*static_cast<IntervalOwner*>(raw))->gate;
  if (gate > event.signaledValue) event.signaledValue = gate;
}
extern "C" void* nxrt_mlx_probe_interval_submit(
    void* raw, size_t source_row, size_t target_row, uint64_t gate) noexcept {
  try { return submit_interval(*static_cast<IntervalOwner*>(raw), source_row, target_row, gate).release(); }
  catch (...) { return nullptr; }
}
extern "C" void nxrt_mlx_probe_interval_scope(
    const void* raw, uintptr_t* allocation, uint64_t* submission, size_t* start, size_t* end) noexcept {
  auto receipt = static_cast<const IntervalReceipt*>(raw);
  *allocation = reinterpret_cast<uintptr_t>(receipt->owner.get());
  *submission = receipt->submission;
  *start = receipt->start;
  *end = receipt->start + sizeof(uint32_t);
}
extern "C" int nxrt_mlx_probe_interval_wait(void* raw) noexcept {
  auto receipt = static_cast<IntervalReceipt*>(raw);
  [receipt->command waitUntilCompleted];
  if (receipt->command.status != MTLCommandBufferStatusCompleted) return 1;
  if (!receipt->waited) {
    receipt->waited = true;
    --receipt->owner->outstanding;
  }
  return 0;
}
extern "C" void nxrt_mlx_probe_interval_release(void* raw) noexcept {
  delete static_cast<IntervalReceipt*>(raw);
}

extern "C" int nxrt_mlx_probe_interval_terminal(const void* raw) noexcept {
  return static_cast<const IntervalReceipt*>(raw)->command.status >= MTLCommandBufferStatusCompleted;
}

extern "C" int nxrt_mlx_probe_interval_read(const void* raw, uint32_t* out, size_t rows) noexcept {
  auto owner = *static_cast<const IntervalOwner*>(raw);
  if (owner->outstanding != 0 || rows != 6 || !out) return 1;
  const auto* actual = static_cast<const uint32_t*>(owner->target.contents);
  for (size_t i = 0; i < rows; ++i) out[i] = actual[i];
  return 0;
}

extern "C" const void* nxrt_mlx_probe_interval_api() noexcept {
  struct Api {
    decltype(&nxrt_mlx_probe_interval_create) create;
    decltype(&nxrt_mlx_probe_interval_destroy) destroy;
    decltype(&nxrt_mlx_probe_interval_open) open;
    decltype(&nxrt_mlx_probe_interval_submit) submit;
    decltype(&nxrt_mlx_probe_interval_scope) scope;
    decltype(&nxrt_mlx_probe_interval_wait) wait;
    decltype(&nxrt_mlx_probe_interval_release) release;
    decltype(&nxrt_mlx_probe_interval_terminal) terminal;
    decltype(&nxrt_mlx_probe_interval_read) read;
  };
  static const Api api{
      nxrt_mlx_probe_interval_create, nxrt_mlx_probe_interval_destroy,
      nxrt_mlx_probe_interval_open, nxrt_mlx_probe_interval_submit, nxrt_mlx_probe_interval_scope,
      nxrt_mlx_probe_interval_wait, nxrt_mlx_probe_interval_release,
      nxrt_mlx_probe_interval_terminal, nxrt_mlx_probe_interval_read};
  return &api;
}

extern "C" int nxrt_mlx_probe_interval_receipts(char* error, size_t capacity) noexcept {
  try {
    auto owner = std::make_shared<IntervalProbe>();
    struct ReleaseGate {
      IntervalOwner owner;
      ~ReleaseGate() { owner->gate.signaledValue = UINT64_MAX; }
    } release{owner};
    auto first = submit_interval(owner, 0, 1, 1);
    auto second = submit_interval(owner, 1, 4, 2);
    uintptr_t first_allocation, second_allocation;
    uint64_t first_submission, second_submission;
    size_t first_start, first_end, second_start, second_end;
    nxrt_mlx_probe_interval_scope(first.get(), &first_allocation, &first_submission, &first_start, &first_end);
    nxrt_mlx_probe_interval_scope(second.get(), &second_allocation, &second_submission, &second_start, &second_end);
    if (first_allocation != second_allocation || first_submission == second_submission ||
        first_start != 4 || first_end != 8 || second_start != 16 || second_end != 20)
      throw std::runtime_error("resident receipts must describe separate writes to the same allocation");

    // This output has no dependency on the retained buffer's write queue.
    auto unrelated = mx::add(mx::array(2.0f), mx::array(3.0f), mx::Device::gpu);
    mx::eval(unrelated);
    if (unrelated.item<float>() != 5.0f || nxrt_mlx_probe_interval_terminal(first.get()) ||
        nxrt_mlx_probe_interval_terminal(second.get()))
      throw std::runtime_error("unrelated MLX readback must not certify the gated resident writes");

    owner->gate.signaledValue = 1;
    if (nxrt_mlx_probe_interval_wait(first.get()) != 0 ||
        nxrt_mlx_probe_interval_terminal(second.get()))
      throw std::runtime_error("first receipt must complete only its own interval");
    std::array<uint32_t, 6> actual;
    if (nxrt_mlx_probe_interval_read(&owner, actual.data(), actual.size()) == 0)
      throw std::runtime_error("fixture must withhold snapshot until both receipts are accepted");
    owner->gate.signaledValue = 2;
    if (nxrt_mlx_probe_interval_wait(second.get()) != 0)
      throw std::runtime_error("second interval write did not complete");

    constexpr std::array<uint32_t, 6> expected{91, 17, 93, 94, 29, 96};
    if (nxrt_mlx_probe_interval_read(&owner, actual.data(), actual.size()) != 0 || actual != expected)
      throw std::runtime_error("resident write changed the wrong interval or a guard row");
    return 0;
  } catch (const std::exception& failure) {
    if (capacity) std::snprintf(error, capacity, "%s", failure.what());
    return 1;
  }
}
