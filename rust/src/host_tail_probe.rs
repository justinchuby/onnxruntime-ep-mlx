//! Feature-gated compiled Compute prototype. Never a production capability declaration.

use std::{
    collections::{HashMap, HashSet},
    ffi::c_void,
    ops::Range,
    ptr,
};

use crate::{
    engine::{
        MlxError, NodeDesc, OutRef, Plan, ScatterPosition, Src, TensorRef, TranslationContext,
        ort_status, read_ctx_input_value, read_ort_tensor_metadata,
    },
    mlx::Array,
    ops::attention::{attr_scale, retained_tail_attention},
    resources::OperationResources,
    sys::{mlx, ort},
};

pub(crate) type BoundExtent =
    unsafe extern "C" fn(*const ort::OrtKernelContext, usize, usize) -> i64;

pub(crate) const MAX_DRAFT_ROWS: i32 = 2;

const HALF: u32 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
const FLOAT: u32 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
const BOOL: u32 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
const I32: u32 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
const I64: u32 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;

struct Writer {
    history: usize,
    update: usize,
    position: usize,
    history_name: String,
    position_name: String,
    present: OutRef,
}

pub(crate) struct SplitAttention {
    writers: [Writer; 2],
    attention: usize,
    query: usize,
    mask: usize,
    output: OutRef,
}

impl SplitAttention {
    pub(crate) fn recognize(nodes: &[NodeDesc]) -> Option<Self> {
        let host = |port: &TensorRef| {
            (port.source == Src::CtxInput && !port.constant).then_some(port.ctx_index)
        };
        let attention = nodes.len().checked_sub(1)?;
        let node = &nodes[attention];
        let [q, k, v, mask] = node.inputs.as_slice() else {
            return None;
        };
        let [y] = node.outputs.as_slice() else {
            return None;
        };
        if !node.domain.is_empty()
            || node.op_type != "Attention"
            || node.since_version < 23
            || !y.external
            || y.otype != FLOAT
            || !node.ints.iter().all(|(key, value)| {
                matches!(
                    (key.as_str(), *value),
                    ("is_causal", 0) | ("softmax_precision", 1)
                )
            })
            || !node
                .floats
                .iter()
                .all(|(key, value)| key == "scale" && value.is_finite() && *value > 0.0)
        {
            return None;
        }
        let producers: HashMap<_, _> = nodes
            .iter()
            .enumerate()
            .flat_map(|(i, n)| n.outputs.iter().map(move |o| (o.name.as_str(), i)))
            .collect();
        let producer = |port: &TensorRef| {
            (port.source == Src::Intermediate).then_some(())?;
            producers.get(port.name.as_str()).copied()
        };
        let exclusive = |name: &str, consumer: usize, slot: usize| {
            nodes
                .iter()
                .enumerate()
                .flat_map(|(i, n)| {
                    n.inputs
                        .iter()
                        .enumerate()
                        .filter(move |(_, p)| p.name == name)
                        .map(move |(j, _)| (i, j))
                })
                .eq([(consumer, slot)])
        };
        let mut accounted = HashSet::from([attention]);
        let mut trace_writer = |port: &TensorRef, slot| {
            let cast = producer(port)?;
            let n = &nodes[cast];
            let [present] = n.inputs.as_slice() else {
                return None;
            };
            let [fp32] = n.outputs.as_slice() else {
                return None;
            };
            if !n.domain.is_empty()
                || n.op_type != "Cast"
                || n.ints.get("to") != Some(&i64::from(FLOAT))
                || fp32.external
                || fp32.otype != FLOAT
                || !exclusive(&fp32.name, attention, slot)
            {
                return None;
            }
            let scatter = producer(present)?;
            let n = &nodes[scatter];
            let [history, indices, update] = n.inputs.as_slice() else {
                return None;
            };
            let [present] = n.outputs.as_slice() else {
                return None;
            };
            let Some(ScatterPosition::PairedFullBnsh(position)) = n.scatter_slot.as_deref() else {
                return None;
            };
            if !present.external || present.otype != HALF || !exclusive(&present.name, cast, 0) {
                return None;
            }
            let expand = producer(indices)?;
            let [view, extent] = nodes[expand].inputs.as_slice() else {
                return None;
            };
            for index in [expand, producer(view)?, producer(extent)?] {
                // These links are already proven by PairedFullBnsh; none may be a liveout.
                if nodes[index].outputs.iter().any(|o| o.external) {
                    return None;
                }
                accounted.insert(index);
            }
            accounted.extend([scatter, cast]);
            Some(Writer {
                history: host(history)?,
                update: host(update)?,
                position: host(position)?,
                history_name: history.name.clone(),
                position_name: position.name.clone(),
                present: present.clone(),
            })
        };
        let writers = [trace_writer(k, 1)?, trace_writer(v, 2)?];
        if accounted.len() != nodes.len()
            || writers[0].position != writers[1].position
            || nodes.iter().any(|n| !n.subgraphs.is_empty())
        {
            return None;
        }
        let distinct = [
            writers[0].present.ctx_index,
            writers[1].present.ctx_index,
            y.ctx_index,
        ];
        if distinct.into_iter().collect::<HashSet<_>>().len() != 3 {
            return None;
        }
        Some(Self {
            writers,
            attention,
            query: host(q)?,
            mask: host(mask)?,
            output: y.clone(),
        })
    }

    pub(crate) fn matches(&self, names: [&std::ffi::CStr; 3]) -> bool {
        self.writers.iter().any(|writer| {
            [
                writer.history_name.as_bytes(),
                writer.present.name.as_bytes(),
                writer.position_name.as_bytes(),
            ]
            .into_iter()
            .eq(names.map(std::ffi::CStr::to_bytes))
        })
    }

    pub(crate) fn try_run(&self, plan: &mut Plan, call: &Invocation<'_>) -> Result<bool, MlxError> {
        let extents = self
            .writers
            .each_ref()
            .map(|w| unsafe { (call.extent)(call.context, w.present.ctx_index, 2) });
        if extents == [-1, -1] {
            return Ok(false);
        }
        let read = |slot| call.input(slot);
        let history = [
            read(self.writers[0].history)?,
            read(self.writers[1].history)?,
        ];
        let [1, heads, capacity, width] = history[0].shape.as_slice() else {
            return Err("MLX compact tail: expected batch-one BNSH history".into());
        };
        if extents
            .iter()
            .all(|&e| e == -1 || e == i64::from(*capacity))
        {
            return Ok(false);
        }
        let q = read(self.query)?;
        let tail = [read(self.writers[0].update)?, read(self.writers[1].update)?];
        let mask = read(self.mask)?;
        let pos = read(self.writers[0].position)?;
        let [1, query_heads, rows, q_width] = q.shape.as_slice() else {
            return Err("MLX compact tail: expected batch-one BNSH queries".into());
        };
        let expected_tail = [1, *heads, *rows, *width];
        if !(1..=MAX_DRAFT_ROWS).contains(rows)
            || *rows >= *capacity
            || extents != [i64::from(*rows); 2]
            || *heads <= 0
            || *query_heads <= 0
            || query_heads % heads != 0
            || width != q_width
            || q.dtype != FLOAT
            || history
                .iter()
                .any(|kv| kv.shape != history[0].shape || kv.dtype != HALF)
            || tail
                .iter()
                .any(|kv| kv.shape != expected_tail || kv.dtype != HALF)
            || pos.shape != [1, *rows]
            || !matches!(pos.dtype, I32 | I64)
        {
            return Err("MLX compact tail: request exact draft-sized bindings for both FP16 K/V outputs with matching BNSH geometry".into());
        }
        let positions: Vec<_> = pos
            .as_bytes()
            .chunks_exact(if pos.dtype == I32 { 4 } else { 8 })
            .map(|b| {
                if pos.dtype == I32 {
                    i64::from(i32::from_ne_bytes(b.try_into().unwrap()))
                } else {
                    i64::from_ne_bytes(b.try_into().unwrap())
                }
            })
            .collect();
        let base = i32::try_from(positions[0]).ok()
            .filter(|&b| b > 0 && b <= capacity - rows)
            .filter(|&b| positions.iter().copied().eq(i64::from(b)..i64::from(b) + i64::from(*rows)))
            .ok_or("MLX compact tail: positions must give a nonempty retained prefix and a contiguous draft within capacity")?;
        if mask.dtype != BOOL
            || !matches!(mask.shape.as_slice(),
            [1, mh, mr, mk] if (*mh == 1 || mh == query_heads) && mr == rows && mk == capacity)
        {
            return Err("MLX compact tail: use a full-capacity boolean attention mask".into());
        }
        for (i, line) in mask.as_bytes().chunks_exact(*capacity as usize).enumerate() {
            let visible = base as usize + i % *rows as usize + 1;
            if line[..visible].iter().any(|&v| v > 1) || line[visible..].iter().any(|&v| v != 0) {
                return Err(
                    "MLX compact tail: mask must hide future rows and unused history lanes".into(),
                );
            }
        }
        let scale = attr_scale(&plan.nodes[self.attention], *width);
        let mut ctx =
            TranslationContext::new(plan, call.api, call.context, call.stream, call.resources);
        let history_raw = history.each_ref().map(|kv| ctx.keep(kv.prefix(base)));
        let tail_raw = tail
            .each_ref()
            .map(|kv| ctx.keep(kv.stage(mlx::mlx_dtype__MLX_FLOAT16)));
        let q_raw = ctx.keep(q.stage(mlx::mlx_dtype__MLX_FLOAT32));
        let mask_raw = ctx.keep(mask.stage(mlx::mlx_dtype__MLX_BOOL));
        let y = retained_tail_attention(
            &mut ctx,
            q_raw,
            history_raw,
            tail_raw,
            mask_raw,
            (&positions, *capacity),
            scale,
        )?;
        let result = ctx.contiguous_eval(y);
        if unsafe { mlx::mlx_synchronize(call.stream) } != 0 {
            ctx.quarantine_staged_arrays();
            return Err("MLX compact tail: could not prove device completion; staging quarantined, recreate the provider".into());
        }
        let y = result?;
        let y_ptr = ctx.host_ptr(y);
        if y_ptr.is_null()
            || ctx.shape_of(y) != q.shape
            || ctx.dtype_of(y) != mlx::mlx_dtype__MLX_FLOAT32
        {
            return Err(
                "MLX compact tail: evaluated attention output had unexpected geometry".into(),
            );
        }
        let outputs = [
            call.output(&self.writers[0].present, &expected_tail)?,
            call.output(&self.writers[1].present, &expected_tail)?,
            call.output(&self.output, &q.shape)?,
        ];
        let inputs = [
            &history[0],
            &history[1],
            &tail[0],
            &tail[1],
            &q,
            &mask,
            &pos,
        ];
        let mut occupied: Vec<_> = inputs.iter().map(|t| t.range()).collect();
        for output in &outputs {
            let dst = output.range();
            if occupied
                .iter()
                .any(|r| r.start < dst.end && dst.start < r.end)
            {
                return Err(
                    "MLX compact tail: bind disjoint Host outputs that do not alias any input"
                        .into(),
                );
            }
            occupied.push(dst);
        }
        let _publication = crate::trace::tracer().phase("test_staged_kv_tail_publication");
        for (out, source) in outputs.iter().zip([
            tail[0].data.cast_const(),
            tail[1].data.cast_const(),
            y_ptr.cast(),
        ]) {
            // SAFETY: all exact bounds, dtypes and disjointness were checked before the first write.
            unsafe {
                ptr::copy_nonoverlapping(source.cast::<u8>(), out.data.cast::<u8>(), out.bytes)
            };
        }
        Ok(true)
    }
}

pub(crate) struct Invocation<'a> {
    pub(crate) api: &'a ort::OrtApi,
    pub(crate) context: *mut ort::OrtKernelContext,
    pub(crate) stream: mlx::mlx_stream,
    pub(crate) resources: &'a OperationResources,
    pub(crate) extent: BoundExtent,
}

impl Invocation<'_> {
    fn input(&self, slot: usize) -> Result<Host, MlxError> {
        let value = read_ctx_input_value(self.api, self.context, slot)?;
        self.host(value, false)
    }

    fn output(&self, output: &OutRef, shape: &[i32]) -> Result<Host, MlxError> {
        let dims: Vec<_> = shape.iter().map(|&d| i64::from(d)).collect();
        let mut value = ptr::null_mut();
        ort_status(
            self.api,
            unsafe {
                (self.api.KernelContext_GetOutput.unwrap())(
                    self.context,
                    output.ctx_index,
                    dims.as_ptr(),
                    dims.len(),
                    &mut value,
                )
            },
            "bind exact MLX compact tail shape",
        )?;
        let host = self.host(value, true)?;
        if host.shape != shape || host.dtype != output.otype {
            return Err(format!(
                "MLX compact tail: output '{}' has the wrong bound shape or dtype",
                output.name
            ));
        }
        Ok(host)
    }

    fn host(&self, value: *const ort::OrtValue, writable: bool) -> Result<Host, MlxError> {
        if value.is_null() {
            return Err("MLX compact tail: expected a bound Host tensor".into());
        }
        let mut info = ptr::null();
        ort_status(
            self.api,
            unsafe { (self.api.GetTensorMemoryInfo.unwrap())(value, &mut info) },
            "check compact tail Host placement",
        )?;
        let mut kind = ort::OrtMemoryInfoDeviceType_OrtMemoryInfoDeviceType_GPU;
        if info.is_null() {
            return Err("MLX compact tail: no tensor memory placement available".into());
        }
        unsafe { (self.api.MemoryInfoGetDeviceType.unwrap())(info, &mut kind) };
        if kind != ort::OrtMemoryInfoDeviceType_OrtMemoryInfoDeviceType_CPU {
            return Err("MLX compact tail: staged Compute requires Host inputs and outputs".into());
        }
        let (shape, dtype) = read_ort_tensor_metadata(self.api, value)?;
        let shape = shape
            .into_iter()
            .map(i32::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| "MLX compact tail: tensor dimension exceeds Metal limits")?;
        let itemsize = match dtype {
            HALF => 2,
            FLOAT | I32 => 4,
            BOOL => 1,
            I64 => 8,
            _ => return Err("MLX compact tail: unsupported Host tensor dtype".into()),
        };
        let bytes = shape
            .iter()
            .try_fold(itemsize, |n: usize, &d| {
                n.checked_mul(usize::try_from(d).ok()?)
            })
            .filter(|&n| n > 0 && n <= isize::MAX as usize)
            .ok_or("MLX compact tail: invalid Host tensor byte extent")?;
        let mut data = ptr::null_mut();
        let status = unsafe {
            if writable {
                (self.api.GetTensorMutableData.unwrap())(value.cast_mut(), &mut data)
            } else {
                let mut input = ptr::null();
                let status = (self.api.GetTensorData.unwrap())(value, &mut input);
                data = input.cast_mut();
                status
            }
        };
        ort_status(self.api, status, "access compact tail Host bytes")?;
        if data.is_null() || (data as usize).checked_add(bytes).is_none() {
            return Err("MLX compact tail: invalid Host data pointer or extent".into());
        }
        Ok(Host {
            data,
            shape,
            dtype,
            bytes,
        })
    }
}

struct Host {
    data: *mut c_void,
    shape: Vec<i32>,
    dtype: u32,
    bytes: usize,
}

impl Host {
    fn range(&self) -> Range<usize> {
        let start = self.data as usize;
        start..start + self.bytes
    }

    fn as_bytes(&self) -> &[u8] {
        // SAFETY: the live Host tensor owns the checked dense byte range for this Compute.
        unsafe { std::slice::from_raw_parts(self.data.cast(), self.bytes) }
    }

    fn stage(&self, dtype: mlx::mlx_dtype) -> Array {
        Array::from_data(self.data.cast_const(), &self.shape, dtype)
    }

    fn prefix(&self, base: i32) -> Array {
        let [_, heads, capacity, width] = self.shape[..] else {
            unreachable!()
        };
        let row = width as usize * 2;
        let mut prefix = Vec::with_capacity(self.bytes / capacity as usize * base as usize);
        for head in self.as_bytes().chunks_exact(capacity as usize * row) {
            prefix.extend_from_slice(&head[..base as usize * row]);
        }
        Array::from_data(
            prefix.as_ptr().cast(),
            &[1, heads, base, width],
            mlx::mlx_dtype__MLX_FLOAT16,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::{CStr, CString, c_char};

    struct Tensor {
        shape: Vec<i64>,
        dtype: u32,
        bytes: Vec<u8>,
    }

    fn tensor(shape: &[i64], dtype: u32, bytes: Vec<u8>) -> Tensor {
        Tensor {
            shape: shape.to_vec(),
            dtype,
            bytes,
        }
    }

    struct Fixture {
        inputs: [Tensor; 7],
        outputs: [Tensor; 3],
        extent: [i64; 2],
        requests: Vec<(usize, Vec<i64>)>,
        alias_second_output: bool,
    }

    impl Fixture {
        fn new(compact: bool) -> Self {
            let hist = |f: fn(usize) -> f32| {
                (0..2 * 8 * 64)
                    .flat_map(|i| half::f16::from_f32(f((i / 64) % 8)).to_le_bytes())
                    .collect()
            };
            let updated = |a, b| {
                [a, b, a, b]
                    .into_iter()
                    .flat_map(|v| std::iter::repeat_n(half::f16::from_f32(v), 64))
                    .flat_map(half::f16::to_le_bytes)
                    .collect()
            };
            let tail_width = if compact { 2 } else { 8 };
            let k = tensor(
                &[1, 2, tail_width, 64],
                HALF,
                vec![0xa7; (2 * tail_width * 64 * 2) as usize],
            );
            let v = tensor(&k.shape, k.dtype, k.bytes.clone());
            Self {
                inputs: [
                    tensor(
                        &[1, 2],
                        I64,
                        [2_i64, 3].into_iter().flat_map(i64::to_ne_bytes).collect(),
                    ),
                    tensor(&[1, 2, 8, 64], HALF, hist(|i| i as f32)),
                    tensor(
                        &[1, 2, 8, 64],
                        HALF,
                        hist(|i| if i == 0 { 1.0 } else { 3.0 }),
                    ),
                    tensor(&[1, 2, 2, 64], HALF, updated(-2.0, -3.0)),
                    tensor(&[1, 2, 2, 64], HALF, updated(5.0, 7.0)),
                    tensor(&[1, 4, 2, 64], FLOAT, vec![0; 4 * 2 * 64 * 4]),
                    tensor(
                        &[1, 1, 2, 8],
                        BOOL,
                        vec![1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    ),
                ],
                outputs: [
                    k,
                    v,
                    tensor(&[1, 4, 2, 64], FLOAT, vec![0xa7; 4 * 2 * 64 * 4]),
                ],
                extent: if compact { [2; 2] } else { [-1; 2] },
                requests: Vec::new(),
                alias_second_output: false,
            }
        }

        fn run(&mut self, plan: Plan) -> Result<(), String> {
            let api = api();
            let result = unsafe {
                crate::runtime::run_tail_test_fixture(
                    &api,
                    (self as *mut Self).cast(),
                    plan,
                    extent,
                )
            };
            if result.is_null() {
                Ok(())
            } else {
                let error = unsafe {
                    CStr::from_ptr(get_error(result))
                        .to_string_lossy()
                        .into_owned()
                };
                unsafe { free_error(result) };
                Err(error)
            }
        }

        fn assert_y(&self) {
            for (i, chunk) in self.outputs[2].bytes.chunks_exact(4).enumerate() {
                let expected = if (i / 64) % 2 == 0 { 3.0 } else { 0.0 };
                let actual = f32::from_ne_bytes(chunk.try_into().unwrap());
                assert!(
                    (actual - expected).abs() <= 2e-6,
                    "Y[{i}] is {actual}, expected {expected}"
                );
            }
        }
    }

    fn compiled_plan() -> Plan {
        let plan =
            crate::plan_builder::tests::paired_scatter_test_plan(2, [1, 3], "update_v", false);
        let mut nodes = plan.nodes.clone();
        let n = |op: &str, version| {
            NodeDesc::new(
                op.into(),
                "".into(),
                version,
                crate::registry::CompileShapeSafety::ShapeKeyedOnly {
                    reason: "compact tail fixture",
                },
            )
        };
        let port = |name: &str, ctx: Option<usize>| TensorRef {
            name: name.into(),
            source: if ctx.is_some() {
                Src::CtxInput
            } else {
                Src::Intermediate
            },
            ctx_index: ctx.unwrap_or_default(),
            ..TensorRef::absent()
        };
        for (i, (present, cast_name)) in [("present_k", "k_fp32"), ("present_v", "v_fp32")]
            .into_iter()
            .enumerate()
        {
            nodes[5 + i].outputs[0].otype = HALF;
            nodes[5 + i].outputs[0].ctx_index = i;
            let mut cast = n("Cast", 24);
            cast.inputs = vec![port(present, None)];
            cast.ints.insert("to".into(), i64::from(FLOAT));
            cast.outputs = vec![OutRef {
                name: cast_name.into(),
                external: false,
                ctx_index: 0,
                otype: FLOAT,
            }];
            nodes.push(cast);
        }
        let mut attention = n("Attention", 25);
        attention.inputs = vec![
            port("q", Some(5)),
            port("k_fp32", None),
            port("v_fp32", None),
            port("mask", Some(6)),
        ];
        attention.outputs = vec![OutRef {
            name: "y".into(),
            external: true,
            ctx_index: 2,
            otype: FLOAT,
        }];
        nodes.push(attention);
        Plan::new(nodes)
    }

    #[test]
    fn compiled_compute_stages_and_publishes_exact_compact_tail_on_metal() {
        let mut run = Fixture::new(true);
        let originals = [&run.inputs[1].bytes, &run.inputs[2].bytes].map(Clone::clone);
        run.run(compiled_plan()).unwrap();
        assert_eq!(
            run.requests,
            vec![
                (0, vec![1, 2, 2, 64]),
                (1, vec![1, 2, 2, 64]),
                (2, vec![1, 4, 2, 64])
            ]
        );
        for i in 0..2 {
            assert_eq!(run.outputs[i].bytes, run.inputs[3 + i].bytes);
            assert_eq!(run.inputs[1 + i].bytes, originals[i]);
        }
        run.assert_y();

        for extent in [[-1; 2], [8; 2]] {
            let mut dense = Fixture::new(false);
            dense.extent = extent;
            dense.run(compiled_plan()).unwrap();
            assert_eq!(dense.requests[0].1, [1, 2, 8, 64]);
            dense.assert_y();
            for i in 0..2 {
                for head in 0..2 {
                    let begin = head * 8 * 64 * 2;
                    let draft = head * 2 * 64 * 2;
                    assert_eq!(
                        &dense.outputs[i].bytes[begin + 2 * 64 * 2..begin + 4 * 64 * 2],
                        &run.outputs[i].bytes[draft..draft + 2 * 64 * 2]
                    );
                }
            }
        }
    }

    #[test]
    fn compiled_compute_declines_extra_consumers_and_never_partially_publishes() {
        let mut plan = compiled_plan();
        let mut extra = plan.nodes.last().unwrap().clone();
        extra.inputs = vec![plan.nodes[7].inputs[0].clone()];
        extra.op_type = "Identity".into();
        extra.outputs[0].name = "extra".into();
        plan.nodes.insert(9, extra);
        assert!(SplitAttention::recognize(&plan.nodes).is_none());
        for (mut run, cause) in [
            (
                {
                    let mut run = Fixture::new(true);
                    run.extent[1] = -1;
                    run
                },
                "exact draft-sized bindings",
            ),
            (
                {
                    let mut run = Fixture::new(true);
                    run.inputs[6].bytes[3] = 1;
                    run
                },
                "mask must hide future rows",
            ),
            (
                {
                    let mut run = Fixture::new(true);
                    run.inputs[0].bytes[8..].copy_from_slice(&4_i64.to_ne_bytes());
                    run
                },
                "contiguous draft within capacity",
            ),
            (
                {
                    let mut run = Fixture::new(true);
                    run.outputs[1].dtype = I32;
                    run.outputs[1].bytes.resize(2 * 2 * 64 * 4, 0xa7);
                    run
                },
                "wrong bound shape or dtype",
            ),
            (
                {
                    let mut run = Fixture::new(true);
                    run.alias_second_output = true;
                    run
                },
                "bind disjoint Host outputs",
            ),
        ] {
            let before = run.inputs.each_ref().map(|t| t.bytes.clone());
            let error = run.run(compiled_plan()).unwrap_err();
            assert!(error.contains(cause), "{error}");
            assert!(
                run.outputs
                    .iter()
                    .all(|t| t.bytes.iter().all(|&b| b == 0xa7))
            );
            for (tensor, expected) in run.inputs.iter().zip(before) {
                assert_eq!(tensor.bytes, expected);
            }
        }
    }

    fn api() -> ort::OrtApi {
        ort::OrtApi {
            CreateStatus: Some(create_error),
            ReleaseStatus: Some(free_error),
            GetErrorMessage: Some(get_error),
            KernelContext_GetInput: Some(input),
            KernelContext_GetOutput: Some(output),
            GetTensorTypeAndShape: Some(type_shape),
            ReleaseTensorTypeAndShapeInfo: Some(release_shape),
            GetTensorElementType: Some(dtype),
            GetDimensionsCount: Some(rank),
            GetDimensions: Some(shape),
            GetTensorMemoryInfo: Some(memory),
            MemoryInfoGetDeviceType: Some(device),
            GetTensorData: Some(data),
            GetTensorMutableData: Some(data_mut),
            ..unsafe { std::mem::zeroed() }
        }
    }

    unsafe extern "C" fn extent(
        ctx: *const ort::OrtKernelContext,
        index: usize,
        axis: usize,
    ) -> i64 {
        if axis != 2 {
            return -1;
        }
        unsafe {
            (&*ctx.cast::<Fixture>())
                .extent
                .get(index)
                .copied()
                .unwrap_or(-1)
        }
    }

    unsafe extern "C" fn input(
        ctx: *const ort::OrtKernelContext,
        index: usize,
        out: *mut *const ort::OrtValue,
    ) -> ort::OrtStatusPtr {
        unsafe {
            *out = (&*ctx.cast::<Fixture>())
                .inputs
                .get(index)
                .map_or(ptr::null(), |t| (t as *const Tensor).cast());
        }
        ptr::null_mut()
    }

    unsafe extern "C" fn output(
        ctx: *mut ort::OrtKernelContext,
        index: usize,
        dims: *const i64,
        len: usize,
        out: *mut *mut ort::OrtValue,
    ) -> ort::OrtStatusPtr {
        unsafe {
            let run = &mut *ctx.cast::<Fixture>();
            let dims = std::slice::from_raw_parts(dims, len);
            run.requests.push((index, dims.to_vec()));
            if index == 1 && run.alias_second_output {
                *out = (&mut run.inputs[4] as *mut Tensor).cast();
                return ptr::null_mut();
            }
            let Some(tensor) = run.outputs.get_mut(index).filter(|t| t.shape == dims) else {
                return make_error(c"fixture output binding does not match requested shape");
            };
            *out = (tensor as *mut Tensor).cast();
        }
        ptr::null_mut()
    }

    fn make_error(text: &CStr) -> *mut ort::OrtStatus {
        text.to_owned().into_raw().cast()
    }

    unsafe extern "C" fn create_error(
        _: ort::OrtErrorCode,
        text: *const c_char,
    ) -> *mut ort::OrtStatus {
        make_error(unsafe { CStr::from_ptr(text) })
    }

    unsafe extern "C" fn free_error(status: *mut ort::OrtStatus) {
        drop(unsafe { CString::from_raw(status.cast()) });
    }

    unsafe extern "C" fn get_error(status: *const ort::OrtStatus) -> *const c_char {
        status.cast()
    }

    unsafe extern "C" fn type_shape(
        value: *const ort::OrtValue,
        out: *mut *mut ort::OrtTensorTypeAndShapeInfo,
    ) -> ort::OrtStatusPtr {
        unsafe { *out = value.cast_mut().cast() };
        ptr::null_mut()
    }

    unsafe extern "C" fn release_shape(_: *mut ort::OrtTensorTypeAndShapeInfo) {}

    unsafe extern "C" fn dtype(
        info: *const ort::OrtTensorTypeAndShapeInfo,
        out: *mut u32,
    ) -> ort::OrtStatusPtr {
        unsafe { *out = (*info.cast::<Tensor>()).dtype };
        ptr::null_mut()
    }

    unsafe extern "C" fn rank(
        info: *const ort::OrtTensorTypeAndShapeInfo,
        out: *mut usize,
    ) -> ort::OrtStatusPtr {
        unsafe { *out = (&*info.cast::<Tensor>()).shape.len() };
        ptr::null_mut()
    }

    unsafe extern "C" fn shape(
        info: *const ort::OrtTensorTypeAndShapeInfo,
        out: *mut i64,
        len: usize,
    ) -> ort::OrtStatusPtr {
        let shape = unsafe { &(*info.cast::<Tensor>()).shape };
        if shape.len() != len {
            return make_error(c"fixture has wrong metadata rank");
        }
        unsafe { ptr::copy_nonoverlapping(shape.as_ptr(), out, len) };
        ptr::null_mut()
    }

    unsafe extern "C" fn memory(
        _: *const ort::OrtValue,
        out: *mut *const ort::OrtMemoryInfo,
    ) -> ort::OrtStatusPtr {
        unsafe { *out = ptr::dangling() };
        ptr::null_mut()
    }

    unsafe extern "C" fn device(
        _: *const ort::OrtMemoryInfo,
        out: *mut ort::OrtMemoryInfoDeviceType,
    ) {
        unsafe { *out = ort::OrtMemoryInfoDeviceType_OrtMemoryInfoDeviceType_CPU };
    }

    unsafe extern "C" fn data(
        value: *const ort::OrtValue,
        out: *mut *const c_void,
    ) -> ort::OrtStatusPtr {
        unsafe { *out = (&*value.cast::<Tensor>()).bytes.as_ptr().cast() };
        ptr::null_mut()
    }

    unsafe extern "C" fn data_mut(
        value: *mut ort::OrtValue,
        out: *mut *mut c_void,
    ) -> ort::OrtStatusPtr {
        unsafe { *out = (&mut *value.cast::<Tensor>()).bytes.as_mut_ptr().cast() };
        ptr::null_mut()
    }
}
