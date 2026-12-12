//! Explicit integration-test fixture; absent from ordinary plugin builds.
use crate::{
    mlx::Stream,
    resources::OperationResources,
    sys::{mlx, ort},
};
use std::{
    cell::Cell,
    ffi::{c_char, c_void},
    sync::{Arc, Mutex},
};

unsafe extern "C" {
    #[cfg(test)]
    fn nxrt_mlx_test_resident_write(error: *mut c_char, capacity: usize) -> i32;
    fn nxrt_mlx_probe_storage_contract(error: *mut c_char, capacity: usize) -> i32;
    fn nxrt_mlx_probe_create(mode: i32) -> *mut c_void;
    fn nxrt_mlx_probe_destroy(raw: *mut c_void);
    fn nxrt_mlx_probe_open(raw: *mut c_void);
    fn nxrt_mlx_probe_encoded(raw: *mut c_void) -> i32;
    fn nxrt_mlx_probe_output_donatable(raw: *mut c_void) -> i32;
    fn nxrt_mlx_probe_donation_reused(raw: *mut c_void) -> i32;
    fn nxrt_mlx_probe_result(raw: *mut c_void, value: *mut f32) -> i32;
    fn nxrt_mlx_probe_submit(
        raw: *mut c_void,
        input: mlx::mlx_array,
        stream: mlx::mlx_stream,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
}

#[repr(C)]
struct WriteInterval {
    source: usize,
    start: usize,
    bytes: usize,
}

unsafe extern "C" {
    fn nxrt_mlx_onnx_write_create(bytes: usize, generation: *mut u64) -> *mut c_void;
    fn nxrt_mlx_onnx_write_destroy(owner: *mut c_void);
    fn nxrt_mlx_onnx_write_submit_set(
        owner: *mut c_void,
        source: mlx::mlx_array,
        intervals: *const WriteInterval,
        count: usize,
        out: *mut *mut c_void,
    ) -> i32;
    fn nxrt_mlx_onnx_write_set_scope(
        receipt: *mut c_void,
        allocation: *mut u64,
        submission: *mut u64,
        intervals: *mut WriteInterval,
        capacity: usize,
    ) -> usize;
    fn nxrt_mlx_onnx_write_wait(receipt: *mut c_void) -> i32;
    fn nxrt_mlx_onnx_write_release(receipt: *mut c_void);
    fn nxrt_mlx_onnx_write_snapshot(owner: *mut c_void, out: *mut c_void, bytes: usize) -> i32;
    fn nxrt_mlx_onnx_write_gate(owner: *mut c_void, open: bool) -> i32;
    fn nxrt_mlx_onnx_read_acquire_set(
        owner: *mut c_void,
        allocation: u64,
        submission: u64,
        intervals: *const WriteInterval,
        count: usize,
    ) -> *mut c_void;
    fn nxrt_mlx_onnx_read_release(lease: *mut c_void);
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

unsafe extern "C" fn bind_read(token: *const c_void, lease: *mut c_void) -> i32 {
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

extern "C" fn unbind_read() {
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
        return Err(
            "resident fixture input needs a matching GPU floating-point view; Host access is not allowed".into(),
        );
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

unsafe extern "C" fn submit_onnx_output(
    owner: *mut c_void,
    api: *const ort::OrtApi,
    value: *const ort::OrtValue,
    intervals: *const WriteInterval,
    count: usize,
    out: *mut *mut c_void,
) -> i32 {
    // Safety contract: the test host owns a live callback table, value, and
    // writable receipt slot. A producer evaluation error is not a write.
    unsafe { out.write(std::ptr::null_mut()) };
    match std::panic::catch_unwind(|| unsafe {
        let source = crate::device::completed_fixture_output(&*api, value)?;
        Ok::<_, String>(nxrt_mlx_onnx_write_submit_set(
            owner,
            source.as_raw(),
            intervals,
            count,
            out,
        ))
    }) {
        Ok(Ok(status)) => status,
        Ok(Err(error)) => {
            log::error!("MLX ONNX resident fixture could not complete its source: {error}");
            0
        }
        Err(_) => 2,
    }
}

#[repr(C)]
struct OnnxWriteApi {
    create: unsafe extern "C" fn(usize, *mut u64) -> *mut c_void,
    destroy: unsafe extern "C" fn(*mut c_void),
    submit: unsafe extern "C" fn(
        *mut c_void,
        *const ort::OrtApi,
        *const ort::OrtValue,
        *const WriteInterval,
        usize,
        *mut *mut c_void,
    ) -> i32,
    scope:
        unsafe extern "C" fn(*mut c_void, *mut u64, *mut u64, *mut WriteInterval, usize) -> usize,
    wait: unsafe extern "C" fn(*mut c_void) -> i32,
    release: unsafe extern "C" fn(*mut c_void),
    snapshot: unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> i32,
    gate: unsafe extern "C" fn(*mut c_void, bool) -> i32,
    acquire_read:
        unsafe extern "C" fn(*mut c_void, u64, u64, *const WriteInterval, usize) -> *mut c_void,
    release_read: unsafe extern "C" fn(*mut c_void),
    bind_read: unsafe extern "C" fn(*const c_void, *mut c_void) -> i32,
    unbind_read: extern "C" fn(),
}

#[unsafe(no_mangle)]
extern "C" fn nxrt_mlx_onnx_interval_set_fixture_v1() -> *const c_void {
    static API: OnnxWriteApi = OnnxWriteApi {
        create: nxrt_mlx_onnx_write_create,
        destroy: nxrt_mlx_onnx_write_destroy,
        submit: submit_onnx_output,
        scope: nxrt_mlx_onnx_write_set_scope,
        wait: nxrt_mlx_onnx_write_wait,
        release: nxrt_mlx_onnx_write_release,
        snapshot: nxrt_mlx_onnx_write_snapshot,
        gate: nxrt_mlx_onnx_write_gate,
        acquire_read: nxrt_mlx_onnx_read_acquire_set,
        release_read: nxrt_mlx_onnx_read_release,
        bind_read,
        unbind_read,
    };
    std::ptr::from_ref(&API).cast()
}

#[repr(C)]
struct AppendInput {
    owner: *mut c_void,
    intervals: *const WriteInterval,
    count: usize,
}

unsafe extern "C" {
    fn nxrt_mlx_onnx_append_submit(
        inputs: *const AppendInput,
        key: mlx::mlx_array,
        value: mlx::mlx_array,
        lose_commit: bool,
        out: *mut *mut c_void,
    ) -> i32;
    fn nxrt_mlx_onnx_append_scope(
        receipt: *mut c_void,
        index: usize,
        allocation: *mut u64,
        submission: *mut u64,
        intervals: *mut WriteInterval,
        capacity: usize,
    ) -> usize;
}

unsafe extern "C" fn append_compiled_updates(
    inputs: *const AppendInput,
    api: *const ort::OrtApi,
    key: *const ort::OrtValue,
    value: *const ort::OrtValue,
    lose_commit: bool,
    out: *mut *mut c_void,
) -> i32 {
    unsafe { out.write(std::ptr::null_mut()) };
    match std::panic::catch_unwind(|| unsafe {
        let key = crate::device::completed_fixture_output(&*api, key)?;
        let value = crate::device::completed_fixture_output(&*api, value)?;
        Ok::<_, String>(nxrt_mlx_onnx_append_submit(
            inputs,
            key.as_raw(),
            value.as_raw(),
            lose_commit,
            out,
        ))
    }) {
        Ok(Ok(status)) => status,
        Ok(Err(error)) => {
            log::error!("MLX resident append could not complete both update producers: {error}");
            0
        }
        Err(_) => 2,
    }
}

#[repr(C)]
struct AppendApi {
    submit: unsafe extern "C" fn(
        *const AppendInput,
        *const ort::OrtApi,
        *const ort::OrtValue,
        *const ort::OrtValue,
        bool,
        *mut *mut c_void,
    ) -> i32,
    scope: unsafe extern "C" fn(
        *mut c_void,
        usize,
        *mut u64,
        *mut u64,
        *mut WriteInterval,
        usize,
    ) -> usize,
}

#[unsafe(no_mangle)]
extern "C" fn nxrt_mlx_onnx_resident_append_fixture_v1() -> *const c_void {
    static API: AppendApi = AppendApi {
        submit: append_compiled_updates,
        scope: nxrt_mlx_onnx_append_scope,
    };
    std::ptr::from_ref(&API).cast()
}

unsafe extern "C" {
    fn nxrt_mlx_fp16_prefix_create(heads: i32, capacity: i32, width: i32) -> *mut c_void;
    fn nxrt_mlx_fp16_prefix_destroy(pair: *mut c_void);
    fn nxrt_mlx_fp16_prefix_append(
        pair: *mut c_void,
        start: i32,
        rows: i32,
        key: mlx::mlx_array,
        value: mlx::mlx_array,
        lose_commit: bool,
    ) -> i32;
    fn nxrt_mlx_fp16_prefix_acquire(pair: *mut c_void, rows: i32, out: *mut *mut c_void) -> i32;
}

unsafe extern "C" fn append_fp16_prefix(
    pair: *mut c_void,
    start: i32,
    rows: i32,
    api: *const ort::OrtApi,
    key: *const ort::OrtValue,
    value: *const ort::OrtValue,
    lose_commit: bool,
) -> i32 {
    match std::panic::catch_unwind(|| unsafe {
        let key = crate::device::completed_fixture_output(&*api, key)?;
        let value = crate::device::completed_fixture_output(&*api, value)?;
        Ok::<_, String>(nxrt_mlx_fp16_prefix_append(
            pair,
            start,
            rows,
            key.as_raw(),
            value.as_raw(),
            lose_commit,
        ))
    }) {
        Ok(Ok(status)) => status,
        Ok(Err(error)) => {
            log::error!("MLX FP16 prefix could not complete the staged update pair: {error}");
            0
        }
        Err(_) => 2,
    }
}

#[repr(C)]
struct Fp16PrefixApi {
    create: unsafe extern "C" fn(i32, i32, i32) -> *mut c_void,
    destroy: unsafe extern "C" fn(*mut c_void),
    append: unsafe extern "C" fn(
        *mut c_void,
        i32,
        i32,
        *const ort::OrtApi,
        *const ort::OrtValue,
        *const ort::OrtValue,
        bool,
    ) -> i32,
    acquire: unsafe extern "C" fn(*mut c_void, i32, *mut *mut c_void) -> i32,
    release_read: unsafe extern "C" fn(*mut c_void),
    bind_read: unsafe extern "C" fn(*const c_void, *mut c_void) -> i32,
    unbind_read: extern "C" fn(),
}

#[unsafe(no_mangle)]
extern "C" fn nxrt_mlx_fp16_prefix_fixture_v1() -> *const c_void {
    static API: Fp16PrefixApi = Fp16PrefixApi {
        create: nxrt_mlx_fp16_prefix_create,
        destroy: nxrt_mlx_fp16_prefix_destroy,
        append: append_fp16_prefix,
        acquire: nxrt_mlx_fp16_prefix_acquire,
        release_read: nxrt_mlx_onnx_read_release,
        bind_read,
        unbind_read,
    };
    std::ptr::from_ref(&API).cast()
}

#[test]
fn compiled_gpu_result_blits_to_a_dedicated_resident_owner() {
    let mut error = [0; 256];
    // SAFETY: The native test receives a live writable diagnostic buffer.
    let status = unsafe { nxrt_mlx_test_resident_write(error.as_mut_ptr(), error.len()) };
    // SAFETY: The buffer starts zeroed and the native test uses bounded snprintf.
    let detail = unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) };
    assert_eq!(status, 0, "{}", detail.to_string_lossy());
}

struct Probe {
    raw: usize,
    mode: u32,
}
impl Drop for Probe {
    fn drop(&mut self) {
        unsafe { nxrt_mlx_probe_destroy(self.raw as *mut c_void) };
    }
}
// The native control uses atomics and a Metal shared event; MLX evaluation is
// still restricted to the normal run-owner thread.
static ACTIVE: Mutex<Option<Arc<Probe>>> = Mutex::new(None);

/// # Safety
/// Supply a writable error buffer of `capacity` bytes, or null with zero size.
/// Run this explicit ownership fixture before creating the inference worker.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_mlx_completion_probe_storage_contract(
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    unsafe { nxrt_mlx_probe_storage_contract(error, capacity) }
}

/// # Safety
/// Use only a live probe handle from this fixture, on coordinated test threads;
/// keep writable outputs valid and release each handle exactly once after Run.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_mlx_completion_probe_install(
    mode: u32,
    out: *mut *const c_void,
) -> i32 {
    if out.is_null() || !(1..=5).contains(&mode) {
        return 1;
    }
    unsafe {
        *out = std::ptr::null();
    }
    let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    if active.is_some() {
        return 2;
    }
    let raw = unsafe { nxrt_mlx_probe_create(mode as i32) };
    if raw.is_null() {
        return 3;
    }
    let probe = Arc::new(Probe {
        raw: raw as usize,
        mode,
    });
    *active = Some(probe.clone());
    unsafe {
        *out = Arc::into_raw(probe).cast();
    }
    0
}
/// # Safety
/// Use only a live probe handle from this fixture, on coordinated test threads;
/// keep writable outputs valid and release each handle exactly once after Run.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_mlx_completion_probe_encoded(raw: *const c_void) -> i32 {
    unsafe { nxrt_mlx_probe_encoded((&*raw.cast::<Probe>()).raw as *mut c_void) }
}
/// # Safety
/// Keep the fixture's original live control handle valid during this query.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_mlx_completion_probe_output_donatable(raw: *const c_void) -> i32 {
    unsafe { nxrt_mlx_probe_output_donatable((&*raw.cast::<Probe>()).raw as *mut c_void) }
}
/// # Safety
/// Keep the fixture's original live control handle valid during this query.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_mlx_completion_probe_donation_reused(raw: *const c_void) -> i32 {
    unsafe { nxrt_mlx_probe_donation_reused((&*raw.cast::<Probe>()).raw as *mut c_void) }
}
/// # Safety
/// Use only a live probe handle from this fixture, on coordinated test threads;
/// keep writable outputs valid and release each handle exactly once after Run.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_mlx_completion_probe_open(raw: *const c_void) {
    unsafe { nxrt_mlx_probe_open((&*raw.cast::<Probe>()).raw as *mut c_void) }
}
/// # Safety
/// Use only a live probe handle from this fixture, on coordinated test threads;
/// keep writable outputs valid and release each handle exactly once after Run.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_mlx_completion_probe_result(
    raw: *const c_void,
    value: *mut f32,
) -> i32 {
    unsafe { nxrt_mlx_probe_result((&*raw.cast::<Probe>()).raw as *mut c_void, value) }
}
/// # Safety
/// Use only a live probe handle from this fixture, on coordinated test threads;
/// keep writable outputs valid and release each handle exactly once after Run.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_mlx_completion_probe_release(raw: *const c_void) {
    let probe = unsafe { Arc::from_raw(raw.cast::<Probe>()) };
    unsafe { nxrt_mlx_probe_open(probe.raw as *mut c_void) };
    let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    if active.as_ref().is_some_and(|p| Arc::ptr_eq(p, &probe)) {
        active.take();
    }
}

pub(crate) fn fail_join() -> bool {
    ACTIVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|p| p.mode == 3)
}
/// Run only on the normal Compute thread, inside its scope and run gate. The
/// temporary array is dropped after async encode; native Data must pin its real
/// original owner until the blocked command buffer completes.
pub(crate) unsafe fn inject(
    resources: &OperationResources,
    api: *const ort::OrtApi,
    context: *mut ort::OrtKernelContext,
    index: usize,
    stream: &Stream,
) -> Result<(), String> {
    let probe = ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let Some(probe) = probe else {
        return Ok(());
    };
    let owner = resources
        .retain_input_backing(index)?
        .ok_or("completion probe needs an explicitly registered original input owner")?;
    let (shape, dtype) =
        crate::engine::read_ctx_input_metadata(api, context, index).map_err(|e| e.to_string())?;
    let shape = shape
        .into_iter()
        .map(|n| {
            i32::try_from(n).map_err(|_| "completion probe input dimension exceeds i32".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let input = owner
        .import(&shape, crate::engine::mlx_dtype_from_onnx(dtype))?
        .ok_or("completion probe input does not support an actual Metal import")?;
    let mut error = [0; 1024];
    let status = unsafe {
        nxrt_mlx_probe_submit(
            probe.raw as *mut c_void,
            input.as_raw(),
            stream.as_raw(),
            error.as_mut_ptr(),
            error.len(),
        )
    };
    if status != 0 {
        return Err(format!(
            "completion probe: {}",
            unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) }.to_string_lossy()
        ));
    }
    if probe.mode == 2 {
        panic!("injected completion panic after async encode");
    }
    Err("injected completion error after async encode".into())
}
