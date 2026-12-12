use crate::sys::{mlx, ort};
use std::{cell::Cell, ffi::c_void};

unsafe extern "C" {
    fn nxrt_mlx_onnx_read_import(
        lease: *mut c_void,
        shape: *const i32,
        rank: usize,
        fp16: bool,
    ) -> *mut c_void;
}

type ReadBinding = Option<(*const c_void, *mut c_void)>;
thread_local! {
    static READ_BINDING: Cell<[ReadBinding; 2]> = const { Cell::new([None; 2]) };
}

pub(crate) unsafe extern "C" fn bind_read(token: *const c_void, lease: *mut c_void) -> i32 {
    READ_BINDING.with(|binding| {
        let mut bindings = binding.get();
        if token.is_null()
            || lease.is_null()
            || bindings.iter().flatten().any(|&(bound, _)| bound == token)
        {
            return 1;
        }
        let Some(slot) = bindings.iter_mut().find(|slot| slot.is_none()) else {
            return 1;
        };
        *slot = Some((token, lease));
        binding.set(bindings);
        0
    })
}

pub(crate) extern "C" fn unbind_read() {
    READ_BINDING.set([None; 2]);
}

pub(crate) fn has_read_binding() -> bool {
    READ_BINDING.get().iter().any(Option::is_some)
}

pub(crate) fn import_read(
    token: *const c_void,
    shape: &[i64],
    dtype: u32,
    host_access: bool,
) -> Result<Option<crate::mlx::Array>, String> {
    let Some((_, lease)) = READ_BINDING
        .get()
        .into_iter()
        .flatten()
        .find(|(bound, _)| *bound == token)
    else {
        return Ok(None);
    };
    let fp16 = dtype == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    if host_access
        || (!fp16 && dtype != ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
    {
        return Err("resident input needs an exact GPU view; Host access is not allowed".into());
    }
    let shape = shape
        .iter()
        .map(|&dim| crate::engine::dim_i32(dim))
        .collect::<Result<Vec<_>, _>>()?;
    let ctx = unsafe { nxrt_mlx_onnx_read_import(lease, shape.as_ptr(), shape.len(), fp16) };
    if ctx.is_null() {
        return Err("resident read lease cannot import this shape or prove non-donation".into());
    }
    Ok(Some(crate::mlx::Array::from_raw(mlx::mlx_array { ctx })))
}
