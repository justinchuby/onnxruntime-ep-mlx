#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "resident_write.h"

#include <atomic>
#include <limits>
#include <stdexcept>
#include <thread>
#include <utility>

#ifdef NXRT_MLX_RESIDENT_WRITE_TEST
#include <mlx/mlx.h>
#include <mlx/c/array.h>
#include <array>
#include <cstdio>
#include <cstring>
#endif

namespace nxrt::mlx_native {
namespace mx = mlx::core;
namespace {
constexpr size_t blit_alignment = 4;
constexpr auto max_id = std::numeric_limits<uint64_t>::max();
std::atomic<uint64_t> next_generation{1};
#ifdef NXRT_MLX_RESIDENT_WRITE_TEST
thread_local bool lose_commit_result = false;
#endif

uint64_t generation() {
  auto id = next_generation.load(std::memory_order_relaxed);
  while (id != max_id) {
    if (next_generation.compare_exchange_weak(id, id + 1, std::memory_order_relaxed)) return id;
  }
  throw std::runtime_error("MLX resident allocation generations exhausted; restart the process");
}
}  // namespace

class ResidentAllocation {
 public:
  id<MTLCommandQueue> queue;
  id<MTLBuffer> buffer;
  const std::thread::id thread = std::this_thread::get_id();
  const uint64_t generation_id = generation();
  uint64_t next_submission = 1;
  bool unavailable = false;
};

class WriteReceipt {
 public:
  struct Pins {
    std::shared_ptr<ResidentAllocation> target;
    mx::array source;
    id<MTLCommandBuffer> command;
  };

  WriteReceipt(const std::shared_ptr<ResidentAllocation>& target, const mx::array& source,
               id<MTLCommandBuffer> command, WriteScope scope)
      : pins_(std::make_unique<Pins>(Pins{target, source, command})), scope_(scope) {}

  ~WriteReceipt() {
    if (maybe_enqueued_ && !completed_) {
      // Metal can still access the source; leaking the pins also keeps the
      // target unavailable. A device-wide barrier is not a receipt.
      (void)pins_.release();
    }
  }

  std::unique_ptr<Pins> pins_;
  const WriteScope scope_;
  bool maybe_enqueued_ = false;
  bool completed_ = false;
};

std::shared_ptr<ResidentAllocation> allocate_resident(size_t bytes) {
  if (!bytes || bytes % blit_alignment != 0) {
    throw std::invalid_argument("MLX resident capacity must be a nonzero multiple of four bytes");
  }
  auto target = std::make_shared<ResidentAllocation>();
  @autoreleasepool {
    auto device = MTLCreateSystemDefaultDevice();
    target->queue = [device newCommandQueue];
    if (!target->queue || bytes > device.maxBufferLength) {
      throw std::runtime_error("MLX resident write requires a Metal queue and a supported capacity");
    }
    target->buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!target->buffer) {
      throw std::runtime_error("MLX resident Metal allocation failed; reduce the requested capacity");
    }
  }
  return target;
}

Submission submit_resident_write(const std::shared_ptr<ResidentAllocation>& target,
                                 const mx::array& source, size_t start) noexcept {
  const auto reject = [](const char* error) {
    return Submission{SubmitStatus::not_submitted, nullptr, error};
  };
  if (!target || target->thread != std::this_thread::get_id()) {
    return reject("use a dedicated MLX resident allocation on its owning thread");
  }
  if (target->unavailable || target->next_submission == max_id) {
    return reject("resident owner has an unproven write or exhausted submission IDs; use a fresh owner");
  }
  @autoreleasepool {
    std::shared_ptr<WriteReceipt> receipt;
    @try {
      try {
        if (!source.is_available() || !source.flags().row_contiguous ||
            !source.data_shared_ptr() || source.data_size() != source.size()) {
          return reject("supply an already-completed dense result from the MLX Metal producer");
        }
        const size_t bytes = source.nbytes();
        const auto offset = source.offset();
        if (offset < 0 || offset % blit_alignment || !bytes || bytes % blit_alignment ||
            start % blit_alignment || start > target->buffer.length ||
            bytes > target->buffer.length - start) {
          return reject("bind a nonempty, four-byte-aligned write within the resident extent");
        }
        const size_t source_start = static_cast<size_t>(offset);
        const size_t source_extent = source.buffer_size();
        auto input = (__bridge id<MTLBuffer>)source.buffer().ptr();
        if (!input || input == target->buffer || input.device != target->queue.device ||
            source_start > source_extent || bytes > source_extent - source_start ||
            source_start > input.length || bytes > input.length - source_start) {
          return reject("source must be independent Metal storage on the resident owner's device");
        }
        auto command = [target->queue commandBuffer];
        auto blit = [command blitCommandEncoder];
        if (!blit) return reject("could not encode a resident Metal blit; recreate the device owner");
        [blit copyFromBuffer:input sourceOffset:source_start
                    toBuffer:target->buffer destinationOffset:start size:bytes];
        [blit endEncoding];
        receipt = std::make_shared<WriteReceipt>(
            target, source, command,
            WriteScope{target->generation_id, target->next_submission++, start, start + bytes});
        target->unavailable = true;
        receipt->maybe_enqueued_ = true;
        [command commit];
#ifdef NXRT_MLX_RESIDENT_WRITE_TEST
        if (std::exchange(lose_commit_result, false)) {
          throw std::runtime_error("injected loss of Metal commit result");
        }
#endif
        return {SubmitStatus::submitted, std::move(receipt), nullptr};
      } catch (...) {
        // C++ allocation and MLX preconditions can fail before commit.
      }
    } @catch (NSException* exception) {
      (void)exception;
    }
    if (receipt && receipt->maybe_enqueued_) {
      return {SubmitStatus::uncertain, std::move(receipt),
              "Metal commit did not report success; retain the receipt and prove completion or quarantine the owner"};
    }
    return reject("could not prepare a resident Metal write; check the source and device capacity");
  }
}

WriteScope resident_write_scope(const WriteReceipt& receipt) noexcept { return receipt.scope_; }

WaitStatus wait_resident_write(WriteReceipt& receipt) noexcept {
  auto& pins = *receipt.pins_;
  if (pins.target->thread != std::this_thread::get_id()) return WaitStatus::uncertain;
  if (receipt.completed_) return WaitStatus::completed;
  @autoreleasepool {
    @try {
      // A failed commit can leave an uncommitted command; do not block on it.
      if (pins.command.status < MTLCommandBufferStatusCommitted) return WaitStatus::uncertain;
      [pins.command waitUntilCompleted];
      if (pins.command.status != MTLCommandBufferStatusCompleted) return WaitStatus::uncertain;
      receipt.completed_ = true;
      pins.target->unavailable = false;
      return WaitStatus::completed;
    } @catch (NSException* exception) {
      (void)exception;
      return WaitStatus::uncertain;
    }
  }
}

#ifdef NXRT_MLX_RESIDENT_WRITE_TEST
using OwnerHandle = std::shared_ptr<ResidentAllocation>;
using ReceiptHandle = std::shared_ptr<WriteReceipt>;

extern "C" void* nxrt_mlx_onnx_write_create(size_t bytes, uint64_t* generation_id) noexcept {
  try {
    auto owner = allocate_resident(bytes);
    std::memset(owner->buffer.contents, 0, bytes);
    *generation_id = owner->generation_id;
    return new OwnerHandle(std::move(owner));
  } catch (...) {
    return nullptr;
  }
}

extern "C" void nxrt_mlx_onnx_write_destroy(void* owner) noexcept {
  delete static_cast<OwnerHandle*>(owner);
}

extern "C" int nxrt_mlx_onnx_write_submit_array(void* owner, mlx_array source, size_t start,
                                                 size_t bytes, void** out) noexcept {
  *out = nullptr;
  try {
    const auto& array = *static_cast<const mx::array*>(source.ctx);
    if (array.nbytes() != bytes) return 0;
    auto slot = std::make_unique<ReceiptHandle>();
    auto submission = submit_resident_write(*static_cast<OwnerHandle*>(owner), array, start);
    if (submission.status == SubmitStatus::not_submitted) return 0;
    *slot = std::move(submission.receipt);
    *out = slot.release();
    return submission.status == SubmitStatus::submitted ? 1 : 2;
  } catch (...) {
    return 0;
  }
}

extern "C" void nxrt_mlx_onnx_write_scope(void* raw, WriteScope* scope) noexcept {
  *scope = resident_write_scope(**static_cast<ReceiptHandle*>(raw));
}

extern "C" int nxrt_mlx_onnx_write_wait(void* raw) noexcept {
  return wait_resident_write(**static_cast<ReceiptHandle*>(raw)) == WaitStatus::completed ? 0 : 1;
}

extern "C" void nxrt_mlx_onnx_write_release(void* raw) noexcept {
  delete static_cast<ReceiptHandle*>(raw);
}

extern "C" int nxrt_mlx_onnx_write_snapshot(void* raw, void* out, size_t bytes) noexcept {
  const auto& owner = **static_cast<OwnerHandle*>(raw);
  if (owner.thread != std::this_thread::get_id() || owner.unavailable ||
      bytes != owner.buffer.length) return 1;
  std::memcpy(out, owner.buffer.contents, bytes);
  return 0;
}

extern "C" int nxrt_mlx_test_resident_write(char* error, size_t capacity) noexcept {
  try {
    const auto require = [](bool condition, const char* message) {
      if (!condition) throw std::runtime_error(message);
    };
    auto producer = mx::compile([](const std::vector<mx::array>& in) {
      return std::vector{mx::add(in.at(0), in.at(1), mx::Device::gpu)};
    });
    auto source = producer({mx::array({2, 22}), mx::array({15, 7})}).at(0);
    auto target = allocate_resident(6 * sizeof(int));
    constexpr std::array initial{91, 92, 93, 94, 95, 96};
    std::memcpy(target->buffer.contents, initial.data(), sizeof(initial));
    require(submit_resident_write(target, source, 8).status == SubmitStatus::not_submitted,
            "a lazy producer result must not be accepted");
    mx::eval(source);
    require(submit_resident_write(target, source, 1).status == SubmitStatus::not_submitted &&
                submit_resident_write(target, source, 20).status == SubmitStatus::not_submitted,
            "an unaligned or out-of-bounds write must not be submitted");
    auto first = submit_resident_write(target, source, 8);
    require(first.status == SubmitStatus::submitted && first.receipt, "submit real Metal blit");
    const auto scope = resident_write_scope(*first.receipt);
    require(scope.allocation == target->generation_id && scope.submission == 1 &&
                scope.start == 8 && scope.end == 16,
            "receipt must identify the actual allocation, submission and byte interval");
    require(submit_resident_write(target, source, 0).status == SubmitStatus::not_submitted,
            "do not admit another write while the receipt is pending");
    WaitStatus foreign_wait = WaitStatus::completed;
    std::thread foreign([&] { foreign_wait = wait_resident_write(*first.receipt); });
    foreign.join();
    require(foreign_wait == WaitStatus::uncertain && target->unavailable,
            "foreign-thread wait must not unlock a real submission");
    require(wait_resident_write(*first.receipt) == WaitStatus::completed, "wait for the real blit");
    std::array<int, 6> actual;
    std::memcpy(actual.data(), target->buffer.contents, sizeof(actual));
    require(actual == std::array{91, 92, 17, 29, 95, 96}, "blit changed a guard or copied bad data");
    lose_commit_result = true;
    auto second = submit_resident_write(target, source, 16);
    require(second.status == SubmitStatus::uncertain && second.receipt &&
                resident_write_scope(*second.receipt).submission == 2 &&
                wait_resident_write(*first.receipt) == WaitStatus::completed && target->unavailable,
            "a lost commit result must retain its receipt; an older wait cannot unlock it");
    auto command = second.receipt->pins_->command;
    std::weak_ptr<ResidentAllocation> retained_target = target;
    second.receipt.reset();
    [command waitUntilCompleted];
    require(command.status == MTLCommandBufferStatusCompleted,
            "the uncertain result must be injected after a real enqueue");
    require(submit_resident_write(target, source, 0).status == SubmitStatus::not_submitted,
            "an abandoned receipt must not make the target reusable");
    first.receipt.reset();
    target.reset();
    require(!retained_target.expired(), "an unproven submission must retain its target owner");
    return 0;
  } catch (const std::exception& failure) {
    if (capacity) std::snprintf(error, capacity, "%s", failure.what());
    return 1;
  } catch (...) {
    if (capacity) std::snprintf(error, capacity, "resident Metal write test failed unexpectedly");
    return 1;
  }
}
#endif

}  // namespace nxrt::mlx_native
