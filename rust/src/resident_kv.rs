use crate::{
    engine::{NodeDesc, Src},
    registry::SemanticState,
    resident_value,
    runtime::with_live_plan,
    sys::{mlx, ort},
};
use std::{ffi::c_void, panic::catch_unwind, ptr, thread};

#[cfg(feature = "completion-test-probe")]
mod owned_reader;

unsafe extern "C" {
    fn nxrt_mlx_fp16_prefix_host_funded() -> bool;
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
    #[cfg(feature = "completion-test-probe")]
    fn nxrt_mlx_fp16_prefix_append_finite(
        pair: *mut c_void,
        start: i32,
        rows: i32,
        key: mlx::mlx_array,
        value: mlx::mlx_array,
        lose_commit: bool,
    ) -> i32;
    fn nxrt_mlx_fp16_prefix_acquire(pair: *mut c_void, rows: i32, out: *mut *mut c_void) -> i32;
    fn nxrt_mlx_onnx_read_release(lease: *mut c_void);
}

type Reader = ort::NxrtResidentKvReaderV1;
type Binding = ort::NxrtResidentKvBindingV1;
type Api = ort::NxrtResidentKvApiV2;

struct Pair {
    raw: *mut c_void,
    thread: thread::ThreadId,
    memory: *const ort::OrtMemoryInfo,
    append_rows: i32,
    unavailable: bool,
    readers: Vec<Reader>,
    #[cfg(feature = "completion-test-probe")]
    owned_reader: Option<owned_reader::ReaderSeal>,
    #[cfg(feature = "completion-test-probe")]
    geometry: [usize; 3],
}

struct Lease {
    raw: *mut c_void,
    thread: thread::ThreadId,
    reader: *const ort::OrtNodeComputeInfo,
    input: u32,
}

unsafe extern "C" fn describe_reader(reader: *const Reader) -> i32 {
    catch_unwind(|| unsafe { prove_reader(reader) }).unwrap_or_else(|_| {
        log::error!("MLX resident KV reader proof panicked; use ordinary buffers and report this provider error");
        -1
    })
}

unsafe fn prove_reader(reader: *const Reader) -> i32 {
    let Some(reader) = (unsafe { reader.as_ref() }) else {
        return 0;
    };
    let result = unsafe {
        with_live_plan(reader.info, |plan| {
            if plan.audit_semantic_state(true).0 != SemanticState::Stateless {
                return false;
            }
            let Some(node) = plan
                .nodes
                .iter()
                .find(|node| crate::ops::attention::audited_prefix_attention(node, &plan.nodes))
            else {
                return false;
            };
            let source_index = |i: usize| {
                plan.nodes.iter().find_map(|candidate: &NodeDesc| {
                if candidate.op_type == "Cast"
                    && matches!(candidate.outputs.as_slice(), [out] if out.name == node.inputs[i].name)
                    && matches!(candidate.inputs.as_slice(), [arg] if arg.source == Src::CtxInput)
                {
                    u32::try_from(candidate.inputs[0].ctx_index).ok()
                } else {
                    None
                }
            })
            };
            source_index(1) == Some(reader.key_input)
                && source_index(2) == Some(reader.value_input)
                && source_index(3) == Some(reader.visibility_input)
                && u32::try_from(node.inputs[0].ctx_index) == Ok(reader.query_input)
                && node.outputs[0].external
                && node.outputs[0].ctx_index == 0
        })
    };
    i32::from(result.unwrap_or(false))
}

unsafe extern "C" fn open(binding: *const Binding, out: *mut *mut c_void) -> i32 {
    catch_unwind(|| unsafe { open_pair(binding, out) }).unwrap_or_else(|_| {
        log::error!("MLX resident KV pair setup panicked; use ordinary buffers and report this provider error");
        -1
    })
}

unsafe extern "C" fn funding_source(
    binding: *const Binding,
    tier: *mut u32,
    index: *mut u32,
) -> i32 {
    if binding.is_null()
        || tier.is_null()
        || index.is_null()
        || unsafe { ptr::read_unaligned(binding.cast::<u32>()) } < size_of::<Binding>() as u32
    {
        return -1;
    }
    if !unsafe { nxrt_mlx_fp16_prefix_host_funded() } {
        return 0;
    }
    unsafe {
        *tier = ort::NxrtFundingTier_NXRT_FUNDING_HOST;
        *index = 0;
    }
    1
}

unsafe fn open_pair(binding: *const Binding, out: *mut *mut c_void) -> i32 {
    let Some(out) = (unsafe { out.as_mut() }) else {
        return -1;
    };
    *out = ptr::null_mut();
    if binding.is_null()
        || unsafe { ptr::read_unaligned(binding.cast::<u32>()) } < size_of::<Binding>() as u32
    {
        return -1;
    }
    let binding = unsafe { &*binding };
    if !unsafe { nxrt_mlx_fp16_prefix_host_funded() } {
        return 0;
    }
    if binding.memory.is_null()
        || binding.readers.is_null()
        || binding.reader_count == 0
        || binding.reader_count > usize::try_from(binding.capacity).unwrap_or(0)
        || binding.append_rows <= 0
        || binding.append_rows > binding.capacity
        || binding.key_producer == binding.value_producer
    {
        return 0;
    }
    let producer = |info, output| {
        unsafe { with_live_plan(info, |plan| {
        plan.audit_semantic_state(false).0 == SemanticState::Stateless
            && output == 0
            && matches!(plan.nodes.iter().flat_map(|node| &node.outputs)
                .filter(|port| port.external).collect::<Vec<_>>().as_slice(), [port]
                if port.ctx_index == 0
                    && port.otype == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
    }) }.unwrap_or(false)
    };
    if !producer(binding.key_producer, binding.key_output)
        || !producer(binding.value_producer, binding.value_output)
    {
        return 0;
    }
    let readers = unsafe { std::slice::from_raw_parts(binding.readers, binding.reader_count) };
    if readers.iter().enumerate().any(|(i, reader)| {
        readers[..i]
            .iter()
            .any(|previous| previous.info == reader.info)
            || reader.rows <= 0
            || reader.rows > binding.capacity
            || unsafe { describe_reader(reader) } != 1
    }) {
        return 0;
    }
    let raw =
        unsafe { nxrt_mlx_fp16_prefix_create(binding.heads, binding.capacity, binding.width) };
    if raw.is_null() {
        log::error!(
            "MLX resident KV allocation failed for the requested BNSH geometry; reduce the capacity or use ordinary buffers"
        );
        return -1;
    }
    *out = Box::into_raw(Box::new(Pair {
        raw,
        thread: thread::current().id(),
        memory: binding.memory,
        append_rows: binding.append_rows,
        unavailable: false,
        readers: readers.to_vec(),
        #[cfg(feature = "completion-test-probe")]
        owned_reader: None,
        #[cfg(feature = "completion-test-probe")]
        geometry: [binding.heads, binding.capacity, binding.width].map(|n| n as usize),
    }))
    .cast();
    1
}

unsafe extern "C" fn close(raw: *mut c_void) {
    if !raw.is_null() {
        let pair = unsafe { Box::from_raw(raw.cast::<Pair>()) };
        unsafe { nxrt_mlx_fp16_prefix_destroy(pair.raw) };
    }
}

#[cfg(feature = "completion-test-probe")]
thread_local! {
    static LOSE_NEXT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(feature = "completion-test-probe")]
#[unsafe(no_mangle)]
extern "C" fn nxrt_mlx_lose_next_registered_resident_commit_for_test() {
    LOSE_NEXT.set(true);
}

unsafe extern "C" fn append(
    raw: *mut c_void,
    start: i32,
    api: *const ort::OrtApi,
    key: *const ort::OrtValue,
    value: *const ort::OrtValue,
) -> i32 {
    let Some(pair) = (unsafe { raw.cast::<Pair>().as_mut() }) else {
        return 2;
    };
    if pair.unavailable || pair.thread != thread::current().id() {
        return 2;
    }
    #[cfg(feature = "completion-test-probe")]
    if pair
        .owned_reader
        .as_ref()
        .is_some_and(|reader| reader.pending)
    {
        return 0;
    }
    let preflight = catch_unwind(|| unsafe {
        let api = api.as_ref().ok_or("missing host ORT API")?;
        if key.is_null() || value.is_null() || key == value {
            return Err("bind two distinct compiled producer outputs".into());
        }
        for output in [key, value] {
            crate::device::check_resident_memory(api, output, pair.memory)?;
        }
        Ok::<_, String>(api)
    });
    let api = match preflight {
        Ok(Ok(api)) => api,
        Ok(Err(error)) => {
            log::error!("MLX resident KV rejected the update pair before enqueue: {error}");
            return 0;
        }
        Err(_) => {
            pair.unavailable = true;
            return 2;
        }
    };
    let result = catch_unwind(|| unsafe {
        let key = crate::device::completed_fixture_output(api, key)?;
        let value = crate::device::completed_fixture_output(api, value)?;
        #[cfg(feature = "completion-test-probe")]
        let lose_commit = LOSE_NEXT.replace(false);
        #[cfg(not(feature = "completion-test-probe"))]
        let lose_commit = false;
        let append_prefix = nxrt_mlx_fp16_prefix_append;
        #[cfg(feature = "completion-test-probe")]
        let append_prefix = if pair.owned_reader.is_some() {
            nxrt_mlx_fp16_prefix_append_finite
        } else {
            append_prefix
        };
        Ok::<_, String>(append_prefix(
            pair.raw,
            start,
            pair.append_rows,
            key.as_raw(),
            value.as_raw(),
            lose_commit,
        ))
    });
    match result {
        Ok(Ok(status @ (0 | 1))) => {
            #[cfg(feature = "completion-test-probe")]
            if let Some(reader) = &mut pair.owned_reader {
                reader.pending = status == 1;
            }
            status
        }
        Ok(Err(error)) => {
            log::error!(
                "MLX resident KV could not prove completion of the compiled updates: {error}; restart before reusing these plans"
            );
            pair.unavailable = true;
            2
        }
        _ => {
            pair.unavailable = true;
            2
        }
    }
}

unsafe extern "C" fn acquire(
    raw: *mut c_void,
    info: *const ort::OrtNodeComputeInfo,
    rows: i32,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return 1;
    }
    let out = unsafe { std::slice::from_raw_parts_mut(out, 2) };
    out.fill(ptr::null_mut());
    let Some(pair) = (unsafe { raw.cast::<Pair>().as_ref() }) else {
        return 1;
    };
    if pair.unavailable || pair.thread != thread::current().id() {
        return 1;
    }
    #[cfg(feature = "completion-test-probe")]
    if pair.owned_reader.is_some() {
        return 1;
    }
    let Some(reader) = pair
        .readers
        .iter()
        .find(|reader| reader.info == info && reader.rows == rows)
    else {
        return 1;
    };
    let mut native = [ptr::null_mut(); 2];
    if unsafe { nxrt_mlx_fp16_prefix_acquire(pair.raw, rows, native.as_mut_ptr()) } != 0 {
        return 1;
    }

    for ((out, raw), input) in out
        .iter_mut()
        .zip(native)
        .zip([reader.key_input, reader.value_input])
    {
        *out = Box::into_raw(Box::new(Lease {
            raw,
            thread: pair.thread,
            reader: info,
            input,
        }))
        .cast();
    }
    0
}

unsafe extern "C" fn release(raw: *mut c_void) {
    if !raw.is_null() {
        let lease = unsafe { Box::from_raw(raw.cast::<Lease>()) };
        unsafe { nxrt_mlx_onnx_read_release(lease.raw) };
    }
}

unsafe extern "C" fn bind(
    raw: *mut c_void,
    reader: *const ort::OrtNodeComputeInfo,
    input: u32,
    token: *const c_void,
) -> i32 {
    let Some(lease) = (unsafe { raw.cast::<Lease>().as_ref() }) else {
        return 1;
    };
    if lease.reader != reader || lease.input != input || lease.thread != thread::current().id() {
        return 1;
    }
    unsafe { resident_value::bind_read(token, lease.raw) }
}

#[unsafe(no_mangle)]
extern "C" fn nxrt_get_resident_kv_api(version: u32) -> *const Api {
    static TABLE: Api = Api {
        struct_size: size_of::<Api>() as u32,
        version: 2,
        describe_reader: Some(describe_reader),
        funding_source: Some(funding_source),
        open: Some(open),
        close: Some(close),
        append: Some(append),
        acquire: Some(acquire),
        release: Some(release),
        bind: Some(bind),
        unbind: Some(resident_value::unbind_read),
    };
    if version == TABLE.version {
        &TABLE
    } else {
        ptr::null()
    }
}
