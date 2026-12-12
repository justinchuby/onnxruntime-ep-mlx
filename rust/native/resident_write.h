#pragma once

#include <mlx/array.h>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace nxrt::mlx_native {

// This owner is deliberately not an ORT allocator token or an MLX tensor view.
class ResidentAllocation;
class WriteReceipt;

struct WriteScope {
  uint64_t allocation;
  uint64_t submission;
  size_t start;
  size_t end;
};

enum class SubmitStatus { not_submitted, submitted, uncertain };
enum class WaitStatus { completed, uncertain };

struct Submission {
  SubmitStatus status;
  std::shared_ptr<WriteReceipt> receipt;
  const char* error;
};

// Same-thread admission only. The source must be a retained result of the
// MLX Metal producer with known Metal storage, not an imported buffer or a
// Host pointer. The caller compares the receipt scope to its admitted write
// before publishing and retains the provider image through receipt teardown.
std::shared_ptr<ResidentAllocation> allocate_resident(size_t bytes);
Submission submit_resident_write(const std::shared_ptr<ResidentAllocation>& target,
                                 const mlx::core::array& source, size_t start) noexcept;
WriteScope resident_write_scope(const WriteReceipt& receipt) noexcept;
WaitStatus wait_resident_write(WriteReceipt& receipt) noexcept;

}  // namespace nxrt::mlx_native
