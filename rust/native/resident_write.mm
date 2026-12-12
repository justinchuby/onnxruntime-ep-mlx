#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "resident_write.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <limits>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#if defined(NXRT_MLX_RESIDENT_WRITE_TEST) || defined(NXRT_MLX_RESIDENT_KV)
#include <mlx/c/array.h>
#endif

#ifdef NXRT_MLX_RESIDENT_WRITE_TEST
#include <bit>
#include <cmath>
#include <mlx/c/stream.h>
#include <mlx/fast.h>
#include <mlx/mlx.h>
#include <cstdio>
#include <cstring>
#include <optional>
#endif

namespace nxrt::mlx_native {
namespace mx = mlx::core;
namespace {
constexpr size_t blit_alignment = 4;
constexpr auto max_id = std::numeric_limits<uint64_t>::max();
struct WriteInterval {
  size_t source;
  size_t start;
  size_t bytes;
  bool operator==(const WriteInterval&) const = default;
};
using WriteSet = std::shared_ptr<const std::vector<WriteInterval>>;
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
  std::atomic<size_t> readers{0};
#ifdef NXRT_MLX_RESIDENT_WRITE_TEST
  id<MTLSharedEvent> gate;
  std::optional<WriteScope> committed;
  WriteSet committed_set;
#endif
};

class WriteReceipt {
 public:
  struct Write {
    std::shared_ptr<ResidentAllocation> target;
    mx::array source;
    WriteScope scope;
    WriteSet intervals;
  };
  struct Pins {
    std::vector<Write> writes;
    id<MTLCommandBuffer> command;
  };

  WriteReceipt(std::vector<Write> writes, id<MTLCommandBuffer> command)
      : pins_(std::make_unique<Pins>(Pins{std::move(writes), command})) {}

  ~WriteReceipt() {
    if (maybe_enqueued_ && !completed_) {
      // Metal can still access the source; leaking the pins also keeps the
      // target unavailable. A device-wide barrier is not a receipt.
      (void)pins_.release();
    }
  }

  std::unique_ptr<Pins> pins_;
  bool maybe_enqueued_ = false;
  bool completed_ = false;
};

static std::shared_ptr<ResidentAllocation> allocate_on_device(size_t bytes, id<MTLDevice> device) {
  if (!bytes || bytes % blit_alignment != 0) {
    throw std::invalid_argument("MLX resident capacity must be a nonzero multiple of four bytes");
  }
  auto target = std::make_shared<ResidentAllocation>();
  @autoreleasepool {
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

std::shared_ptr<ResidentAllocation> allocate_resident(size_t bytes) {
  @autoreleasepool {
    return allocate_on_device(bytes, MTLCreateSystemDefaultDevice());
  }
}

struct WriteRequest {
  const std::shared_ptr<ResidentAllocation>& target;
  const mx::array& source;
  std::span<const WriteInterval> intervals;
#ifdef NXRT_MLX_RESIDENT_WRITE_TEST
  const char* finite_port = nullptr;
  int32_t first_row = 0;
#endif
};

static Submission submit_writes(std::span<const WriteRequest> requests) noexcept {
  const auto reject = [](const char* error) {
    return Submission{SubmitStatus::not_submitted, nullptr, error};
  };
  if (requests.empty()) return reject("bind at least one resident write");
  for (const auto& request : requests) {
    const auto& target = request.target;
    if (!target || target->thread != std::this_thread::get_id()) {
      return reject("use a dedicated MLX resident allocation on its owning thread");
    }
    if (target->unavailable || target->next_submission == max_id) {
      return reject("resident owner has an unproven write or exhausted submission IDs; use a fresh owner");
    }
    if (target->readers.load() != 0) {
      return reject("resident owner has a live read lease; finish reading before writing");
    }
  }
  const auto& first = requests.front().target;
  @autoreleasepool {
    std::shared_ptr<WriteReceipt> receipt;
    @try {
      try {
        std::vector<WriteReceipt::Write> writes;
        writes.reserve(requests.size());
        for (const auto& request : requests) {
          const auto& target = request.target;
          const auto& source = request.source;
          const auto intervals = request.intervals;
          if (target->queue.device != first->queue.device ||
              std::any_of(writes.begin(), writes.end(),
                          [&](const auto& w) { return w.target == target; })) {
            return reject("use distinct resident owners on the same Metal device");
          }
          if (!source.is_available() || !source.flags().row_contiguous ||
              !source.data_shared_ptr() || source.data_size() != source.size()) {
            return reject("supply an already-completed dense result from the MLX Metal producer");
          }
          const size_t bytes = source.nbytes();
          const auto offset = source.offset();
          if (offset < 0 || offset % blit_alignment || !bytes || intervals.empty()) {
            return reject("bind a nonempty, four-byte-aligned write within the resident extent");
          }
          size_t source_end = 0, target_end = 0;
          for (const auto& interval : intervals) {
            if (interval.source != source_end || interval.bytes == 0 ||
                interval.bytes > bytes - source_end || interval.bytes % blit_alignment ||
                interval.start < target_end || interval.start % blit_alignment ||
                interval.start > target->buffer.length ||
                interval.bytes > target->buffer.length - interval.start) {
              return reject("require ordered nonoverlapping aligned writes with in-bounds source and target");
            }
            source_end += interval.bytes;
            target_end = interval.start + interval.bytes;
          }
          if (source_end != bytes) return reject("write set must cover exactly the dense producer output");
          const size_t source_start = static_cast<size_t>(offset);
          const size_t source_extent = source.buffer_size();
          auto input = (__bridge id<MTLBuffer>)source.buffer().ptr();
          if (!input || input.device != first->queue.device ||
              std::any_of(requests.begin(), requests.end(),
                          [&](const auto& r) { return input == r.target->buffer; }) ||
              source_start > source_extent || bytes > source_extent - source_start ||
              source_start > input.length || bytes > input.length - source_start) {
            return reject("source must be independent Metal storage on the resident owner's device");
          }
#ifdef NXRT_MLX_RESIDENT_WRITE_TEST
          if (request.finite_port) {
            const void* contents = input.storageMode == MTLStorageModeShared ? input.contents : nullptr;
            if (!contents) {
              std::fprintf(stderr, "MLX direct FP16 prefix cannot certify %s producer rows at %d: "
                  "completed output is not CPU-visible shared Metal storage; use the eager reader\n",
                  request.finite_port, request.first_row);
              return reject("sealed direct prefix requires inspectable completed FP16 updates");
            }
            // Only the exact packed producer interval is visited, never either history buffer.
            const auto* packed = static_cast<const unsigned char*>(contents) + source_start;
            const size_t width = source.shape(3), rows = source.shape(2);
            for (size_t i = 0; i < bytes / sizeof(uint16_t); ++i) {
              uint16_t bits;
              std::memcpy(&bits, packed + i * sizeof(bits), sizeof(bits));
              if ((bits & 0x7c00) == 0x7c00) {
                std::fprintf(stderr, "MLX direct FP16 prefix declined completed %s producer: "
                    "head=%zu row=%zu lane=%zu bits=0x%04x; use the eager reader for nonfinite history\n",
                    request.finite_port, i / width / rows, request.first_row + i / width % rows,
                    i % width, static_cast<unsigned>(bits));
                return reject("sealed direct prefix requires finite post-producer FP16 updates");
              }
            }
          }
#endif
          writes.push_back({target, source,
              WriteScope{target->generation_id, target->next_submission, intervals.front().start,
                         intervals.size() == 1 ? target_end : intervals.front().start},
              std::make_shared<const std::vector<WriteInterval>>(intervals.begin(), intervals.end())});
        }
        auto command = [first->queue commandBuffer];
#ifdef NXRT_MLX_RESIDENT_WRITE_TEST
        for (const auto& write : writes) {
          if (write.target->gate) [command encodeWaitForEvent:write.target->gate value:1];
        }
#endif
        auto blit = [command blitCommandEncoder];
        if (!blit) return reject("could not encode a resident Metal blit; recreate the device owner");
        for (const auto& write : writes) {
          auto input = (__bridge id<MTLBuffer>)write.source.buffer().ptr();
          auto offset = static_cast<size_t>(write.source.offset());
          for (const auto& interval : *write.intervals) {
            [blit copyFromBuffer:input sourceOffset:offset + interval.source
                        toBuffer:write.target->buffer destinationOffset:interval.start size:interval.bytes];
          }
        }
        [blit endEncoding];
        receipt = std::make_shared<WriteReceipt>(std::move(writes), command);
        for (const auto& write : receipt->pins_->writes) {
          ++write.target->next_submission;
          write.target->unavailable = true;
        }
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

static Submission submit_write_set(const std::shared_ptr<ResidentAllocation>& target,
                                    const mx::array& source,
                                    std::span<const WriteInterval> intervals) noexcept {
  const WriteRequest request{target, source, intervals};
  return submit_writes(std::span(&request, 1));
}

Submission submit_resident_write(const std::shared_ptr<ResidentAllocation>& target,
                                 const mx::array& source, size_t start) noexcept {
  const WriteInterval interval{0, start, source.nbytes()};
  return submit_write_set(target, source, std::span(&interval, 1));
}

WriteScope resident_write_scope(const WriteReceipt& receipt) noexcept {
  return receipt.pins_->writes.front().scope;
}

WaitStatus wait_resident_write(WriteReceipt& receipt) noexcept {
  auto& pins = *receipt.pins_;
  if (pins.writes.front().target->thread != std::this_thread::get_id()) return WaitStatus::uncertain;
  if (receipt.completed_) return WaitStatus::completed;
  @autoreleasepool {
    @try {
      // A failed commit can leave an uncommitted command; do not block on it.
      if (pins.command.status < MTLCommandBufferStatusCommitted) return WaitStatus::uncertain;
      [pins.command waitUntilCompleted];
      if (pins.command.status != MTLCommandBufferStatusCompleted) return WaitStatus::uncertain;
      receipt.completed_ = true;
      for (const auto& write : pins.writes) {
#ifdef NXRT_MLX_RESIDENT_WRITE_TEST
        write.target->committed = write.scope;
        write.target->committed_set = write.intervals;
#endif
        write.target->unavailable = false;
      }
      return WaitStatus::completed;
    } @catch (NSException* exception) {
      (void)exception;
      return WaitStatus::uncertain;
    }
  }
}

#if defined(NXRT_MLX_RESIDENT_WRITE_TEST) || defined(NXRT_MLX_RESIDENT_KV)
using OwnerHandle = std::shared_ptr<ResidentAllocation>;
using ReceiptHandle = std::shared_ptr<WriteReceipt>;

class ReadLease final : public mx::allocator::Allocator {
 public:
  using Shape = std::array<int32_t, 4>;
  ReadLease(OwnerHandle owner, WriteSet intervals, std::optional<Shape> prefix = {})
      : owner_(std::move(owner)), intervals_(std::move(intervals)), prefix_(prefix) {
    owner_->readers.fetch_add(1);
  }
  ~ReadLease() override { owner_->readers.fetch_sub(1); }
  mx::allocator::Buffer malloc(size_t) override {
    throw std::runtime_error("resident read leases cannot allocate workspace");
  }
  void free(mx::allocator::Buffer) override { std::terminate(); }
  size_t size(mx::allocator::Buffer buffer) const override {
    if (buffer.ptr() != raw()) throw std::runtime_error("wrong resident buffer for read lease");
    return owner_->buffer.length;
  }
  void* raw() const { return (__bridge void*)owner_->buffer; }
  size_t start() const { return intervals().front().start; }
  size_t bytes() const { return intervals().back().source + intervals().back().bytes; }
  const std::vector<WriteInterval>& intervals() const { return *intervals_; }
  const std::optional<Shape>& prefix() const { return prefix_; }
 private:
  OwnerHandle owner_;
  WriteSet intervals_;
  std::optional<Shape> prefix_;
};

using ReadHandle = std::shared_ptr<ReadLease>;

#ifdef NXRT_MLX_RESIDENT_WRITE_TEST
extern "C" int nxrt_mlx_onnx_write_gate(void* raw, bool open) noexcept {
  const auto& owner = **static_cast<OwnerHandle*>(raw);
  if (owner.thread != std::this_thread::get_id()) return 1;
  auto& gate = (*static_cast<OwnerHandle*>(raw))->gate;
  if (open) {
    if (gate) gate.signaledValue = 1;
    gate = nil;
  } else {
    if (owner.unavailable || gate) return 1;
    gate = [owner.queue.device newSharedEvent];
    if (!gate) return 1;
  }
  return 0;
}

extern "C" void* nxrt_mlx_onnx_read_acquire(void* raw, const WriteScope* scope) noexcept {
  const auto& owner = *static_cast<OwnerHandle*>(raw);
  if (owner->thread != std::this_thread::get_id() || owner->unavailable ||
      !owner->committed) return nullptr;
  const auto& actual = *owner->committed;
  if (actual.allocation != scope->allocation || actual.submission != scope->submission ||
      actual.start != scope->start || actual.end != scope->end ||
      owner->committed_set->size() != 1) return nullptr;
  try { return new ReadHandle(std::make_shared<ReadLease>(owner, owner->committed_set)); }
  catch (...) { return nullptr; }
}

extern "C" void* nxrt_mlx_onnx_read_acquire_set(void* raw, uint64_t allocation,
    uint64_t submission, const WriteInterval* intervals, size_t count) noexcept {
  const auto& owner = *static_cast<OwnerHandle*>(raw);
  if (owner->thread != std::this_thread::get_id() || owner->unavailable || !owner->committed ||
      owner->committed->allocation != allocation || owner->committed->submission != submission ||
      owner->committed_set->size() != count || !count ||
      !std::equal(owner->committed_set->begin(), owner->committed_set->end(), intervals)) return nullptr;
  try { return new ReadHandle(std::make_shared<ReadLease>(owner, owner->committed_set)); }
  catch (...) { return nullptr; }
}
#endif

extern "C" void nxrt_mlx_onnx_read_release(void* raw) noexcept {
  delete static_cast<ReadHandle*>(raw);
}

extern "C" void* nxrt_mlx_onnx_read_import(void* raw, const int32_t* shape,
                                          size_t rank, bool fp16) noexcept {
  try {
    const auto& lease = *static_cast<ReadHandle*>(raw);
    if (!rank || fp16 != lease->prefix().has_value() ||
        (fp16 && (rank != 4 || !std::equal(shape, shape + rank, lease->prefix()->begin())))) {
      return nullptr;
    }
    const size_t itemsize = fp16 ? 2 : sizeof(float);
    size_t bytes = itemsize;
    for (size_t i = 0; i < rank; ++i) {
      if (shape[i] <= 0 || static_cast<size_t>(shape[i]) > lease->bytes() / bytes) return nullptr;
      bytes *= static_cast<size_t>(shape[i]);
    }
    if (bytes != lease->bytes()) return nullptr;
    // The custom-deleter Data is never donatable, and its allocator lease
    // keeps the owner unavailable to writers through escaped GPU views.
    auto imported = std::make_unique<mx::array>(
        mx::allocator::Data(mx::allocator::Buffer(lease->raw()), [](auto) {}, lease),
        mx::Shape(shape, shape + rank), fp16 ? mx::float16 : mx::float32);
    auto strides = imported->strides();
    auto flags = imported->flags();
    auto elements = imported->size();
    const auto& intervals = lease->intervals();
    if (intervals.size() > 1) {
      if (rank != 4 || elements / shape[2] / shape[3] != intervals.size()) return nullptr;
      const auto chunk = static_cast<size_t>(shape[2]) * shape[3] * itemsize;
      const auto head_stride = intervals[1].start - lease->start();
      for (size_t i = 0; i < intervals.size(); ++i) {
        const auto relative = intervals[i].start - lease->start();
        if (intervals[i].bytes != chunk || relative % head_stride || relative / head_stride != i) {
          return nullptr;
        }
      }
      if (head_stride / itemsize > std::numeric_limits<int64_t>::max() /
                                            static_cast<size_t>(shape[1])) return nullptr;
      strides[1] = head_stride / itemsize;
      strides[0] = strides[1] * shape[1];
      elements = (intervals.back().start - lease->start() + chunk) / itemsize;
      flags = {false, false, false};
    }
    imported->copy_shared_buffer(*imported, strides, flags, elements, lease->start() / itemsize);
    if (imported->is_donatable()) return nullptr;
    return imported.release();
  } catch (...) { return nullptr; }
}

// The only authority to derive FP16 ranges is this fixed physical geometry and
// the cursor advanced by a successfully waited paired command on this thread.
struct PrefixPair {
  std::array<OwnerHandle, 2> owners;
  const int32_t heads, capacity, width;
  int32_t committed = 0;

  bool available() const {
    return owners[0]->thread == std::this_thread::get_id() &&
           !owners[0]->unavailable && !owners[1]->unavailable;
  }

  std::vector<WriteInterval> intervals(int32_t start, int32_t rows) const {
    const size_t row_bytes = 2 * static_cast<size_t>(width);
    const size_t chunk = rows * row_bytes;
    std::vector<WriteInterval> result;
    result.reserve(heads);
    for (size_t head = 0; head < static_cast<size_t>(heads); ++head) {
      result.push_back({head * chunk, (head * capacity + start) * row_bytes, chunk});
    }
    return result;
  }
};

#ifdef NXRT_MLX_RESIDENT_KV
extern "C" bool nxrt_mlx_fp16_prefix_host_funded() noexcept {
  @autoreleasepool {
    const auto device = MTLCreateSystemDefaultDevice();
    return device && device.hasUnifiedMemory;
  }
}
#endif

extern "C" void* nxrt_mlx_fp16_prefix_create(int32_t heads, int32_t capacity, int32_t width) noexcept {
  try {
    if (heads <= 0 || capacity <= 0 || width <= 0 || width % 2 != 0) return nullptr;
    const size_t stride = 2 * static_cast<size_t>(width);
    if (static_cast<size_t>(heads) > SIZE_MAX / stride / capacity) return nullptr;
    const auto bytes = stride * heads * capacity;
    const auto device = MTLCreateSystemDefaultDevice();
    if (!device) return nullptr;
#ifdef NXRT_MLX_RESIDENT_KV
    if (!device.hasUnifiedMemory) return nullptr;
#endif
    return new PrefixPair{{allocate_on_device(bytes, device), allocate_on_device(bytes, device)},
                          heads, capacity, width};
  } catch (...) { return nullptr; }
}

extern "C" void nxrt_mlx_fp16_prefix_destroy(void* pair) noexcept {
  delete static_cast<PrefixPair*>(pair);
}

#ifdef NXRT_MLX_RESIDENT_WRITE_TEST
extern "C" int32_t nxrt_mlx_fp16_prefix_compare_row(
    const void* raw, int32_t end, int32_t row, const void* key, const void* value, size_t bytes) noexcept {
  const auto& pair = *static_cast<const PrefixPair*>(raw);
  if (!pair.available() || row < 0 || row >= end || end != pair.committed || !key || !value) return -1;
  const size_t row_bytes = static_cast<size_t>(pair.width) * sizeof(uint16_t);
  if (bytes != row_bytes * static_cast<size_t>(pair.heads)) return -1;
  const std::array expected{static_cast<const uint8_t*>(key), static_cast<const uint8_t*>(value)};
  int32_t mismatches = 0;
  for (size_t port = 0; port < expected.size(); ++port) {
    const auto& target = pair.owners[port];
    const auto* buffer = static_cast<const uint8_t*>(target->buffer.contents);
    if (!buffer || target->readers.load() != 0) return -1;
    for (size_t head = 0; head < static_cast<size_t>(pair.heads); ++head) {
      const size_t offset = (head * pair.capacity + row) * row_bytes;
      if (std::memcmp(buffer + offset, expected[port] + head * row_bytes, row_bytes) != 0) {
        mismatches |= 1 << port;
        break;
      }
    }
  }
  return mismatches;
}
#endif

static int append_fp16_prefix(void* raw, int32_t start, int32_t rows,
    mlx_array key, mlx_array value, bool lose_commit, bool require_finite) noexcept {
  auto& pair = *static_cast<PrefixPair*>(raw);
  try {
    if (!pair.available() || start != pair.committed || rows <= 0 || rows > pair.capacity - start) {
      return pair.available() ? 0 : 2;
    }
    const mx::Shape expected{1, pair.heads, rows, pair.width};
    const auto& k = *static_cast<const mx::array*>(key.ctx);
    const auto& v = *static_cast<const mx::array*>(value.ctx);
    if (k.shape() != expected || v.shape() != expected ||
        k.dtype() != mx::float16 || v.dtype() != mx::float16) return 0;
    const auto intervals = pair.intervals(start, rows);
    std::array requests{
        WriteRequest{pair.owners[0], k, intervals},
        WriteRequest{pair.owners[1], v, intervals}};
#ifdef NXRT_MLX_RESIDENT_WRITE_TEST
    if (require_finite) {
      requests[0].finite_port = "K";
      requests[1].finite_port = "V";
      for (auto& request : requests) request.first_row = start;
    }
    lose_commit_result = lose_commit;
#else
    (void)lose_commit;
    (void)require_finite;
#endif
    const auto result = submit_writes(requests);
#ifdef NXRT_MLX_RESIDENT_WRITE_TEST
    lose_commit_result = false;
#endif
    if (result.status == SubmitStatus::not_submitted) return 0;
    if (result.status != SubmitStatus::submitted ||
        wait_resident_write(*result.receipt) != WaitStatus::completed) return 2;
    pair.committed = start + rows;
    return 1;
  } catch (...) { return pair.available() ? 0 : 2; }
}

extern "C" int nxrt_mlx_fp16_prefix_append(void* raw, int32_t start, int32_t rows,
    mlx_array key, mlx_array value, bool lose_commit) noexcept {
  return append_fp16_prefix(raw, start, rows, key, value, lose_commit, false);
}

extern "C" int nxrt_mlx_fp16_prefix_acquire(void* raw, int32_t rows, void** out) noexcept {
  out[0] = nullptr;
  out[1] = nullptr;
  try {
    const auto& pair = *static_cast<PrefixPair*>(raw);
    if (!pair.available() || rows <= 0 || rows != pair.committed) return 1;
    const auto intervals = std::make_shared<const std::vector<WriteInterval>>(pair.intervals(0, rows));
    const ReadLease::Shape shape{1, pair.heads, rows, pair.width};
    auto k = std::make_unique<ReadHandle>(std::make_shared<ReadLease>(pair.owners[0], intervals, shape));
    auto v = std::make_unique<ReadHandle>(std::make_shared<ReadLease>(pair.owners[1], intervals, shape));
    out[0] = k.release();
    out[1] = v.release();
    return 0;
  } catch (...) { return 1; }
}

#if defined(NXRT_MLX_RESIDENT_WRITE_TEST) && defined(NXRT_MLX_RESIDENT_KV)
// No externally supplied end. This is a committed-only view of each original
// allocation, equivalent to Slice(0, end) before exposing the array to Cast.
extern "C" int32_t nxrt_mlx_fp16_prefix_acquire_current(void* raw, void** out) noexcept {
  const auto& pair = *static_cast<PrefixPair*>(raw);
  return nxrt_mlx_fp16_prefix_acquire(raw, pair.committed, out) == 0 ? pair.committed : 0;
}

extern "C" bool nxrt_mlx_fp16_prefix_can_seal(void* raw) noexcept {
  const auto& pair = *static_cast<PrefixPair*>(raw);
  return pair.available() && pair.committed == 0;
}

extern "C" int nxrt_mlx_fp16_prefix_append_finite(void* raw, int32_t start, int32_t rows,
    mlx_array key, mlx_array value, bool lose_commit) noexcept {
  return append_fp16_prefix(raw, start, rows, key, value, lose_commit, true);
}

extern "C" int nxrt_mlx_fp16_prefix_attention(
    mlx_array* out, mlx_array q, mlx_array k, mlx_array v, mlx_array mask,
    float scale, mlx_stream stream, char* error, size_t error_len) noexcept {
  try {
    if (!out || !q.ctx || !k.ctx || !v.ctx || !mask.ctx || !stream.ctx) {
      throw std::invalid_argument("direct prefix attention needs live MLX arrays and a GPU stream");
    }
    const auto& qa = *static_cast<const mx::array*>(q.ctx);
    const auto& ka = *static_cast<const mx::array*>(k.ctx);
    const auto& va = *static_cast<const mx::array*>(v.ctx);
    const auto& ma = *static_cast<const mx::array*>(mask.ctx);
    const auto& s = *static_cast<const mx::Stream*>(stream.ctx);
    if (qa.ndim() != 4 || ka.ndim() != 4 || s.device.type != mx::Device::gpu ||
        !std::isfinite(scale) || scale <= 0 || qa.dtype() != mx::float32 ||
        ka.dtype() != mx::float16 || va.dtype() != mx::float16 || ma.dtype() != mx::uint8) {
      throw std::invalid_argument("direct prefix attention requires FP32 Q, FP16 K/V, Uint8 visibility and a finite positive scale");
    }
    const int hq = qa.shape(1), hkv = ka.shape(1), rows = ka.shape(2), width = qa.shape(3);
    if (qa.shape(0) != 1 || qa.shape(2) != 1 || hkv <= 0 || hq <= 0 ||
        hq > std::numeric_limits<int>::max() / 32 || hq % hkv || rows <= 0 ||
        width <= 0 || width > 256 || width % 32 ||
        ka.shape() != mx::Shape{1, hkv, rows, width} || va.shape() != ka.shape() ||
        ma.shape() != mx::Shape{1, 1, 1, rows} || ka.is_donatable() || va.is_donatable()) {
      throw std::invalid_argument("bind a non-donatable committed BNSH prefix, GQA-compatible Q and exact visibility");
    }

    // One SIMD group per query head. K/V are read in original strides and
    // widened only in registers. The only graph output/allocation is Y.
    static const auto kernel = mx::fast::metal_kernel(
        "nxrt_resident_fp16_prefix_attention", {"q", "k", "v", "mask"}, {"y"}, R"(
      constexpr int per_lane = D / 32;
      const uint lane = thread_index_in_simdgroup;
      const int head = threadgroup_position_in_grid.x;
      const int group = head / (q_shape[1] / k_shape[1]);
      const float scale = as_type<float>(SCALE);
      const int n = k_shape[2];
      const auto qp = q + head * q_strides[1];
      const auto kp = k + group * k_strides[1];
      const auto vp = v + group * v_strides[1];
      float q_lane[per_lane], acc[per_lane];
      for (int j = 0; j < per_lane; ++j) {
        q_lane[j] = qp[(lane + j * 32) * q_strides[3]];
        acc[j] = 0.0f;
      }
      float largest = -INFINITY, sum = 0.0f;
      bool visible = false, invalid = false;
      for (int row = 0; row < n; ++row) {
        if (mask[row * mask_strides[3]] == 0) continue;
        visible = true;
        float dot = 0.0f;
        for (int j = 0; j < per_lane; ++j) {
          const int col = lane + j * 32;
          dot += q_lane[j] * float(kp[row * k_strides[2] + col * k_strides[3]]);
        }
        const float score = simd_sum(dot) * scale;
        if (isnan(score) || score == INFINITY) {
          invalid = true;
          break;
        }
        if (score == -INFINITY) continue;
        const float next_max = max(largest, score);
        const float old_weight = exp(largest - next_max);
        const float weight = exp(score - next_max);
        largest = next_max;
        sum = sum * old_weight + weight;
        for (int j = 0; j < per_lane; ++j) {
          const int col = lane + j * 32;
          acc[j] = acc[j] * old_weight +
                   weight * float(vp[row * v_strides[2] + col * v_strides[3]]);
        }
      }
      for (int j = 0; j < per_lane; ++j) {
        y[int64_t(head) * D + lane + j * 32] = !visible ? 0.0f :
            (invalid || sum == 0.0f ? NAN : acc[j] / sum);
      }
    )", "", /*ensure_row_contiguous=*/false);
    auto outputs = kernel(
        {qa, ka, va, ma}, {qa.shape()}, {mx::float32}, {hq * 32, 1, 1}, {32, 1, 1},
        {{"D", width}, {"SCALE", std::bit_cast<int>(scale)}}, std::nullopt, false, s);
    const auto& bound = outputs.at(0).inputs();
    if (bound.size() != 4 || bound[0].id() != qa.id() || bound[1].id() != ka.id() ||
        bound[2].id() != va.id() || bound[3].id() != ma.id()) {
      throw std::runtime_error("direct prefix Metal primitive did not bind the original inputs");
    }
    if (mlx_array_set(out, mlx_array{&outputs.at(0)}) != 0) {
      throw std::runtime_error("could not publish the direct prefix Metal graph to the MLX array handle");
    }
    return 0;
  } catch (const std::exception& failure) {
    if (error_len) std::snprintf(error, error_len, "%s", failure.what());
  } catch (...) {
    if (error_len) std::snprintf(error, error_len, "could not build direct prefix attention");
  }
  return 1;
}
#endif
#endif

#ifdef NXRT_MLX_RESIDENT_WRITE_TEST
extern "C" void* nxrt_mlx_onnx_write_create(size_t bytes, uint64_t* generation_id) noexcept {
  try {
    auto owner = allocate_resident(bytes);
    std::fill_n(static_cast<float*>(owner->buffer.contents), bytes / sizeof(float), 91.0f);
    *generation_id = owner->generation_id;
    return new OwnerHandle(std::move(owner));
  } catch (...) {
    return nullptr;
  }
}

extern "C" void nxrt_mlx_onnx_write_destroy(void* owner) noexcept {
  delete static_cast<OwnerHandle*>(owner);
}

extern "C" int nxrt_mlx_onnx_write_submit_set(void* owner, mlx_array source,
    const WriteInterval* intervals, size_t count, void** out) noexcept {
  *out = nullptr;
  if (!count) return 0;
  try {
    const auto& array = *static_cast<const mx::array*>(source.ctx);
    auto slot = std::make_unique<ReceiptHandle>();
    auto submission = submit_write_set(*static_cast<OwnerHandle*>(owner), array, {intervals, count});
    if (submission.status == SubmitStatus::not_submitted) return 0;
    *slot = std::move(submission.receipt);
    *out = slot.release();
    return submission.status == SubmitStatus::submitted ? 1 : 2;
  } catch (...) { return 0; }
}

extern "C" size_t nxrt_mlx_onnx_write_set_scope(void* raw, uint64_t* allocation,
    uint64_t* submission, WriteInterval* out, size_t capacity) noexcept {
  const auto& receipt = **static_cast<ReceiptHandle*>(raw);
  const auto& write = receipt.pins_->writes.front();
  *allocation = write.scope.allocation;
  *submission = write.scope.submission;
  const auto& intervals = *write.intervals;
  if (capacity >= intervals.size()) std::copy(intervals.begin(), intervals.end(), out);
  return intervals.size();
}

struct AppendInput {
  void* owner;
  const WriteInterval* intervals;
  size_t count;
};

extern "C" int nxrt_mlx_onnx_append_submit(const AppendInput* inputs, mlx_array key,
    mlx_array value, bool lose_commit, void** out) noexcept {
  *out = nullptr;
  if (!inputs[0].count || !inputs[1].count) return 0;
  try {
    const std::array requests{
        WriteRequest{*static_cast<OwnerHandle*>(inputs[0].owner),
                     *static_cast<const mx::array*>(key.ctx),
                     {inputs[0].intervals, inputs[0].count}},
        WriteRequest{*static_cast<OwnerHandle*>(inputs[1].owner),
                     *static_cast<const mx::array*>(value.ctx),
                     {inputs[1].intervals, inputs[1].count}}};
    auto slot = std::make_unique<ReceiptHandle>();
    lose_commit_result = lose_commit;
    auto submission = submit_writes(requests);
    lose_commit_result = false;
    if (submission.status == SubmitStatus::not_submitted) return 0;
    *slot = std::move(submission.receipt);
    *out = slot.release();
    return submission.status == SubmitStatus::submitted ? 1 : 2;
  } catch (...) { return 0; }
}

extern "C" size_t nxrt_mlx_onnx_append_scope(void* raw, size_t index, uint64_t* allocation,
    uint64_t* submission, WriteInterval* out, size_t capacity) noexcept {
  const auto& writes = (**static_cast<ReceiptHandle*>(raw)).pins_->writes;
  if (writes.size() != 2 || index >= writes.size()) return 0;
  const auto& write = writes[index];
  *allocation = write.scope.allocation;
  *submission = write.scope.submission;
  const auto& intervals = *write.intervals;
  if (capacity >= intervals.size()) std::copy(intervals.begin(), intervals.end(), out);
  return intervals.size();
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
    std::unique_ptr<ReadHandle> read(static_cast<ReadHandle*>(
        nxrt_mlx_onnx_read_acquire(&target, &scope)));
    require(read && submit_resident_write(target, source, 0).status == SubmitStatus::not_submitted,
            "a live read lease must exclude another write");
    constexpr int32_t read_shape[] = {2};
    std::unique_ptr<mx::array> view(static_cast<mx::array*>(
        nxrt_mlx_onnx_read_import(read.get(), read_shape, 1, false)));
    require(view && !view->is_donatable() && view->buffer().ptr() == (__bridge void*)target->buffer,
            "the reader must borrow the original Metal buffer without donation or copying");
    read.reset();
    require(submit_resident_write(target, source, 0).status == SubmitStatus::not_submitted,
            "an imported view must keep the lease after the explicit handle is released");
    view.reset();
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
