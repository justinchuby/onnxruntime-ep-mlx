#include <mlx/array.h>
#include <mlx/c/array.h>

extern "C" const int64_t* onnxruntime_mlx_available_int64(mlx_array handle) {
  if (!handle.ctx) return nullptr;
  const auto& array = *static_cast<const mlx::core::array*>(handle.ctx);
  if (array.dtype() != mlx::core::int64 || !array.flags().row_contiguous ||
      !array.data_shared_ptr() || !array.is_available()) {
    return nullptr;
  }
  return array.data<int64_t>();
}
