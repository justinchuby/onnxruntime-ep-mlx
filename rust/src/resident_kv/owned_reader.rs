//! Test-only transport for a sealed pair. No ordinary Device tensor tokens.
use super::{Pair, nxrt_mlx_onnx_read_release};
use crate::{
    mlx::{Array, Stream, VectorArray},
    resident_value,
    runtime::{quarantine_scoped_owned_reader, with_live_plan, with_scoped_owned_reader},
    sys::{mlx, ort},
};
use std::{
    ffi::{CStr, c_char, c_void},
    mem::ManuallyDrop,
    num::NonZeroI32,
    panic::{AssertUnwindSafe, catch_unwind},
    ptr, thread,
};

unsafe extern "C" {
    fn nxrt_mlx_fp16_prefix_acquire_current(pair: *mut c_void, out: *mut *mut c_void) -> i32;
    fn nxrt_mlx_fp16_prefix_can_seal(pair: *mut c_void) -> bool;
    fn nxrt_mlx_fp16_prefix_compare_row(
        pair: *const c_void,
        end: i32,
        row: i32,
        key: *const u8,
        value: *const u8,
        bytes: usize,
    ) -> i32;
    fn nxrt_mlx_fp16_prefix_attention(
        output: *mut mlx::mlx_array,
        query: mlx::mlx_array,
        key: mlx::mlx_array,
        value: mlx::mlx_array,
        mask: mlx::mlx_array,
        scale: f32,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        error_len: usize,
    ) -> i32;
}

pub(super) struct ReaderSeal {
    info: *const ort::OrtNodeComputeInfo,
    pub(super) pending: bool,
}

#[unsafe(no_mangle)]
unsafe extern "C" fn nxrt_mlx_probe_compare_joined_prefix_row_v2(
    pair: *const c_void,
    end: i32,
    row: i32,
    key: *const u8,
    value: *const u8,
    bytes: usize,
) -> i32 {
    let Some(pair) = (unsafe { pair.cast::<Pair>().as_ref() }) else {
        return -1;
    };
    if pair.unavailable
        || pair.thread != thread::current().id()
        || !pair.owned_reader.as_ref().is_some_and(|reader| !reader.pending)
    {
        return -1;
    }
    unsafe { nxrt_mlx_fp16_prefix_compare_row(pair.raw, end, row, key, value, bytes) }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn nxrt_mlx_probe_seal_owned_prefix_v1(
    pair: *mut c_void,
    info: *const ort::OrtNodeComputeInfo,
) -> i32 {
    catch_unwind(|| {
        let Some(pair) = (unsafe { pair.cast::<Pair>().as_mut() }) else {
            return 0;
        };
        if pair.unavailable
            || pair.thread != thread::current().id()
            || pair.owned_reader.is_some()
            || !unsafe { nxrt_mlx_fp16_prefix_can_seal(pair.raw) }
        {
            return 0;
        }
        let Some(profile) = (unsafe { with_live_plan(info, |plan| plan.owned_reader_profile) })
            .ok()
            .flatten()
        else {
            return 0;
        };
        let scale = f32::from_bits(profile.scale_bits);
        if pair.geometry != [profile.heads, profile.capacity, profile.width]
            || profile.width > 256
            || !profile.width.is_multiple_of(32)
            || profile.query_heads > (i32::MAX / 32) as usize
            || !scale.is_finite()
            || scale <= 0.0
        {
            return 0;
        }
        pair.owned_reader = Some(ReaderSeal {
            info,
            pending: false,
        });
        1
    })
    .unwrap_or(0)
}

#[repr(C)]
struct Request {
    query: *const u8,
    query_bytes: usize,
    mask: *const u8,
    mask_bytes: usize,
    output: *mut u8,
    output_bytes: usize,
    lose_join: bool,
}

struct ReadView(*mut c_void);
impl Drop for ReadView {
    fn drop(&mut self) {
        unsafe { nxrt_mlx_onnx_read_release(self.0) };
    }
}

struct Flight {
    result: VectorArray,
    stream: Stream,
    _inputs: [Array; 4],
    _views: [ReadView; 2],
}

struct CommittedRows(NonZeroI32);

// Status 0: not submitted, 1: joined and copied, 2: unknown and quarantined.
// The request (including all host pointers) is strictly borrowed until return.
#[unsafe(no_mangle)]
unsafe extern "C" fn nxrt_mlx_probe_read_owned_prefix_v1(
    pair: *mut c_void,
    info: *const ort::OrtNodeComputeInfo,
    context: *mut ort::OrtKernelContext,
    request: *const Request,
) -> i32 {
    let (Some(pair), Some(request)) = (unsafe { (pair.cast::<Pair>().as_mut(), request.as_ref()) })
    else {
        return 0;
    };
    if pair.unavailable
        || pair.thread != thread::current().id()
        || !pair
            .owned_reader
            .as_ref()
            .is_some_and(|reader| reader.info == info && reader.pending)
    {
        return 0;
    }
    let mut flight = None;
    let result = catch_unwind(AssertUnwindSafe(|| unsafe {
        with_scoped_owned_reader(info, context, |plan| {
            let profile = plan
                .owned_reader_profile
                .ok_or("reader seal is no longer live")?;
            let nbytes = profile
                .query_heads
                .checked_mul(profile.width)
                .and_then(|n| n.checked_mul(size_of::<f32>()))
                .ok_or("reader query byte extent overflow")?;
            if request.query_bytes != nbytes
                || request.output_bytes != nbytes
                || request.mask_bytes != profile.capacity
                || request.query.is_null()
                || request.mask.is_null()
                || request.output.is_null()
                || nbytes > isize::MAX as usize
            {
                return Err(
                    "bind exact FP32 query/output and full-capacity Uint8 visibility".into(),
                );
            }
            // Bound both unscaled partial sums and the scaled score. Leave room for FP32
            // rounding using the worst finite FP16 key and all lanes the same sign.
            let scale = f32::from_bits(profile.scale_bits);
            let max_query = (f64::from(f32::MAX) / 2.0)
                / (profile.width as f64 * 65_504.0 * f64::from(scale.max(1.0)));
            let query = std::slice::from_raw_parts(request.query, nbytes);
            for (index, bytes) in query.chunks_exact(size_of::<f32>()).enumerate() {
                let x = f32::from_ne_bytes(bytes.try_into().expect("one FP32 query lane"));
                if !x.is_finite() || f64::from(x.abs()) > max_query {
                    return Err(format!(
                        "query head={} lane={} bits=0x{:08x} exceeds the finite FP32 dot/scale profile (|Q| <= {max_query:e}); use the eager reader",
                        index / profile.width,
                        index % profile.width,
                        x.to_bits()
                    ));
                }
            }
            let mask = std::slice::from_raw_parts(request.mask, profile.capacity);
            if mask.iter().any(|&byte| byte > 1) {
                return Err("bind canonical 0/1 visibility bytes".into());
            }
            let mut handles = [ptr::null_mut(); 2];
            let Some(end) = NonZeroI32::new(nxrt_mlx_fp16_prefix_acquire_current(
                pair.raw,
                handles.as_mut_ptr(),
            )) else {
                return Err("commit a paired append before reading its resident prefix".into());
            };
            let [key, value] = handles.map(ReadView);
            let end = CommittedRows(end);
            let live = end.0.get();
            if !usize::try_from(live).is_ok_and(|rows| rows <= profile.capacity) {
                return Err("pair reported an invalid committed row count".into());
            }
            let shape = [
                1,
                i32::try_from(profile.heads).map_err(|e| e.to_string())?,
                live,
                i32::try_from(profile.width).map_err(|e| e.to_string())?,
            ];
            let query_shape = [
                1,
                i32::try_from(profile.query_heads).map_err(|e| e.to_string())?,
                1,
                shape[3],
            ];
            let inputs = [
                resident_value::import_lease(key.0, &shape, true)?,
                resident_value::import_lease(value.0, &shape, true)?,
                Array::from_data(
                    mask.as_ptr().cast(),
                    &[1, 1, 1, live],
                    mlx::mlx_dtype__MLX_UINT8,
                ),
                Array::from_data(
                    request.query.cast(),
                    &query_shape,
                    mlx::mlx_dtype__MLX_FLOAT32,
                ),
            ];
            let stream = Stream::new_gpu();
            let mut output = Array::new();
            let mut error = [0; 512];
            if nxrt_mlx_fp16_prefix_attention(
                output.as_mut_ptr(),
                inputs[3].as_raw(),
                inputs[0].as_raw(),
                inputs[1].as_raw(),
                inputs[2].as_raw(),
                scale,
                stream.as_raw(),
                error.as_mut_ptr(),
                error.len(),
            ) != 0
            {
                return Err(format!(
                    "direct resident prefix attention rejected the sealed inputs: {}",
                    CStr::from_ptr(error.as_ptr()).to_string_lossy()
                ));
            }
            let mut result = VectorArray::new();
            result.append(output.as_raw());
            flight = Some(Flight {
                result,
                stream,
                _inputs: inputs,
                _views: [key, value],
            });
            let current = flight
                .as_ref()
                .expect("pin reader inputs before evaluation");
            if mlx::mlx_async_eval(current.result.as_raw()) != 0 {
                return Err("could not confirm submission of the owned prefix read".into());
            }
            if request.lose_join || mlx::mlx_synchronize(current.stream.as_raw()) != 0 {
                return Err("could not prove completion of the owned prefix read".into());
            }
            let output = current.result.get(0);
            if output.shape() != query_shape.map(i64::from)
                || output.dtype() != mlx::mlx_dtype__MLX_FLOAT32
            {
                return Err("sealed reader produced a different FP32 output extent".into());
            }
            let data = output.data_bytes();
            if data.is_null() {
                return Err("joined prefix output has no CPU-readable storage".into());
            }
            Ok(std::slice::from_raw_parts(data, nbytes).to_vec())
        })
    }));
    match result {
        Ok(Ok(bytes)) => {
            unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), request.output, bytes.len()) };
            pair.owned_reader
                .as_mut()
                .expect("checked reader seal")
                .pending = false;
            1
        }
        error => {
            log::error!("MLX test-only owned prefix read refused or failed: {error:?}");
            if let Some(flight) = flight {
                pair.unavailable = true;
                let _ = ManuallyDrop::new(flight);
                unsafe { quarantine_scoped_owned_reader(info) };
                2
            } else {
                0
            }
        }
    }
}
