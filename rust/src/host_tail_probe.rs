//! Feature-gated compact Compute and the narrower retained-tail admission proof.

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
    mlx::{Array, VectorArray},
    ops::attention::{attr_scale, retained_tail_attention},
    resources::OperationResources,
    sys::{mlx, ort},
};

pub(crate) type BoundExtent =
    unsafe extern "C" fn(*const ort::OrtKernelContext, usize, usize) -> i64;

pub(crate) const MAX_DRAFT_ROWS: i32 = 2;

#[cfg(nxrt_resources)]
mod canonical {
    use super::*;
    use onnx_runtime_ir::Dim;
    #[cfg(feature = "retained-kv-tail")]
    use onnx_runtime_ir::{Graph, ValueId};

    pub(crate) struct Proof {
        inputs: Vec<(usize, String, u32, Vec<Dim>)>,
        outputs: Vec<(OutRef, Vec<Dim>)>,
        row: Dim,
        #[cfg(all(feature = "retained-kv-tail", not(feature = "compact-tail-test-probe")))]
        attention: usize,
    }

    fn extent(shape: &[Dim], row: Dim, rows: i32) -> Option<Vec<i32>> {
        shape
            .iter()
            .map(|&d| {
                if d == row {
                    Some(rows)
                } else {
                    i32::try_from(d.as_static()?).ok()
                }
            })
            .collect()
    }

    impl Proof {
        #[cfg(feature = "retained-kv-tail")]
        pub(crate) fn compile(
            split: &SplitPlan,
            nodes: &[NodeDesc],
            graph: &Graph,
            ids: &HashMap<String, ValueId>,
        ) -> Option<Self> {
            let [attention] = split.attention.as_slice() else {
                return None;
            };
            let fact = |name: &str| graph.try_value(*ids.get(name)?);
            let shape = |name: &str| fact(name)?.tensor_shape();
            let dtype = |name: &str| Some(fact(name)?.tensor_dtype()?.to_onnx() as u32);
            let positions = &attention.writers[0].position_name;
            let [Dim::Static(1), row @ Dim::Symbolic(_)] = shape(positions)?.as_slice() else {
                return None;
            };
            let row = *row;
            let pos_dtype = dtype(positions)?;
            let boolean = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
            let history = shape(&attention.writers[0].history_name)?;
            let [
                Dim::Static(1),
                Dim::Static(heads),
                Dim::Static(capacity),
                Dim::Static(width),
            ] = history.as_slice()
            else {
                return None;
            };
            if *capacity <= MAX_DRAFT_ROWS as usize
                || *heads == 0
                || !(32..=256).contains(width)
                || width % 32 != 0
                || !matches!(pos_dtype, I32 | I64)
            {
                return None;
            }
            let tail = [1.into(), (*heads).into(), row, (*width).into()];
            let q_shape = shape(&attention.query.name)?;
            let [
                Dim::Static(1),
                Dim::Static(q_heads),
                q_rows,
                Dim::Static(q_width),
            ] = q_shape.as_slice()
            else {
                return None;
            };
            if *q_heads == 0
                || q_heads % heads != 0
                || *q_rows != row
                || q_width != width
                || dtype(&attention.query.name)? != FLOAT
                || shape(&attention.output.name)? != q_shape
            {
                return None;
            }
            let producers: HashMap<_, _> = nodes
                .iter()
                .enumerate()
                .flat_map(|(i, n)| n.outputs.iter().map(move |o| (o.name.as_str(), i)))
                .collect();
            let mut covered = split.skipped.clone();
            covered.insert(attention.attention);
            let mut inputs = vec![(
                attention.writers[0].position,
                positions.clone(),
                pos_dtype,
                vec![1.into(), row],
            )];
            let mut outputs = Vec::new();
            // Only admit ordinary data dependencies whose lowering preserves
            // every extent and the dtype, without inspecting live values.
            let mut source = |port: &TensorRef, expected: &[Dim], ty| {
                let mut port = port;
                loop {
                    if shape(&port.name)?.as_slice() != expected || dtype(&port.name)? != ty {
                        return None;
                    }
                    if port.source == Src::CtxInput && !port.constant {
                        inputs.push((port.ctx_index, port.name.clone(), ty, expected.to_vec()));
                        return Some(());
                    }
                    let index = *producers.get(port.name.as_str())?;
                    let node = &nodes[index];
                    let [input] = node.inputs.as_slice() else {
                        return None;
                    };
                    if !node.domain.is_empty()
                        || node.op_type != "Neg"
                        || !node.ints.is_empty()
                        || !node.floats.is_empty()
                    {
                        return None;
                    }
                    covered.insert(index);
                    port = input;
                }
            };
            source(&attention.query, q_shape, FLOAT)?;
            for writer in &attention.writers {
                source(&writer.update, &tail, HALF)?;
            }
            for writer in &attention.writers {
                if shape(&writer.history_name)? != history
                    || shape(&writer.present.name)? != history
                    || dtype(&writer.history_name)? != HALF
                    || dtype(&writer.present.name)? != HALF
                {
                    return None;
                }
                inputs.push((
                    writer.history,
                    writer.history_name.clone(),
                    HALF,
                    history.clone(),
                ));
                outputs.push((writer.present.clone(), tail.to_vec()));
            }
            let mask = *producers.get(attention.mask.name.as_str())?;
            let predicate = &nodes[mask];
            let [keys, pos_view] = predicate.inputs.as_slice() else {
                return None;
            };
            let positions_shape = [1.into(), 1.into(), row, 1.into()];
            let key_shape = [1.into(), 1.into(), 1.into(), (*capacity).into()];
            if !predicate.domain.is_empty()
                || predicate.op_type != "LessOrEqual"
                || !predicate.ints.is_empty()
                || !predicate.floats.is_empty()
                || shape(&attention.mask.name)?.as_slice()
                    != [1.into(), 1.into(), row, (*capacity).into()]
                || dtype(&attention.mask.name)? != boolean
                || shape(&keys.name)?.as_slice() != key_shape
                || dtype(&keys.name)? != pos_dtype
                || !keys.is_constant_initializer()
                || shape(&pos_view.name)?.as_slice() != positions_shape
                || dtype(&pos_view.name)? != pos_dtype
            {
                return None;
            }
            // Small immutable literals are copied by Compile; a live-only
            // initializer is never treated as proof of the enumeration.
            let bytes = keys.init.as_ref()?.owned.as_ref()?;
            let width = if pos_dtype == I64 { 8 } else { 4 };
            if bytes.len() != capacity.checked_mul(width)?
                || !bytes.chunks_exact(width).enumerate().all(|(i, b)| {
                    let key = if width == 8 {
                        i64::from_ne_bytes(b.try_into().unwrap())
                    } else {
                        i64::from(i32::from_ne_bytes(b.try_into().unwrap()))
                    };
                    usize::try_from(key) == Ok(i)
                })
            {
                return None;
            }
            covered.insert(mask);
            let pos_view_index = *producers.get(pos_view.name.as_str())?;
            for writer in &attention.writers {
                // FullBnsh already proved Expand(Unsqueeze(positions), Shape(update))
                // including immutable axes and complete position coverage.
                let expand = *producers.get(writer.indices.name.as_str())?;
                let [view, target] = nodes[expand].inputs.as_slice() else {
                    return None;
                };
                if producers.get(view.name.as_str()) != Some(&pos_view_index) {
                    return None;
                }
                covered.extend([
                    expand,
                    pos_view_index,
                    *producers.get(target.name.as_str())?,
                ]);
            }
            let mut published = attention.output.name.as_str();
            for (i, node) in nodes.iter().enumerate().skip(attention.attention + 1) {
                if covered.contains(&i) {
                    continue;
                }
                let ([port], [output]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
                    return None;
                };
                if port.name != published
                    || !node.domain.is_empty()
                    || node.op_type != "Neg"
                    || !node.ints.is_empty()
                    || !node.floats.is_empty()
                    || shape(&output.name)? != q_shape
                    || dtype(&output.name)? != FLOAT
                {
                    return None;
                }
                covered.insert(i);
                published = output.name.as_str();
            }
            for node in nodes {
                for output in node.outputs.iter().filter(|o| o.external) {
                    if outputs.iter().any(|(out, _)| out.name == output.name) {
                        continue;
                    }
                    if output.name != published {
                        return None;
                    }
                    outputs.push((output.clone(), q_shape.clone()));
                }
            }
            if covered.len() != nodes.len()
                || !outputs.iter().any(|(o, _)| o.name == published)
                || inputs
                    .iter()
                    .any(|(_, _, _, s)| extent(s, row, MAX_DRAFT_ROWS).is_none())
                || outputs
                    .iter()
                    .any(|(_, s)| extent(s, row, MAX_DRAFT_ROWS).is_none())
            {
                return None;
            }
            Some(Self {
                inputs,
                outputs,
                row,
                #[cfg(not(feature = "compact-tail-test-probe"))]
                attention: attention.attention,
            })
        }

        /// Both eager and retained execution consume explicit Q/K/V/mask inputs
        /// and publish only graph outputs. There is no Attention-owned past.
        #[cfg(all(feature = "retained-kv-tail", not(feature = "compact-tail-test-probe")))]
        pub(crate) fn explicit_attention(&self) -> usize {
            self.attention
        }

        pub(super) fn check_inputs(
            &self,
            call: &Invocation<'_>,
            rows: i32,
        ) -> Result<(), MlxError> {
            for (index, name, dtype, shape) in &self.inputs {
                let host = call.input(*index)?;
                if host.dtype != *dtype || Some(host.shape) != extent(shape, self.row, rows) {
                    return Err(format!(
                        "MLX retained tail: input '{name}' does not match the compiled draft geometry"
                    ));
                }
            }
            Ok(())
        }

        pub(super) fn bind_outputs(
            &self,
            call: &Invocation<'_>,
            rows: i32,
            mut occupied: Vec<Range<usize>>,
        ) -> Result<HashMap<String, Host>, MlxError> {
            self.outputs
                .iter()
                .map(|(out, shape)| {
                    let shape = extent(shape, self.row, rows)
                        .ok_or("MLX retained tail: invalid compiled output shape")?;
                    let host = call.output(out, &shape)?;
                    reserve_disjoint(&mut occupied, &host)?;
                    Ok((out.name.clone(), host))
                })
                .collect()
        }
    }
}

#[cfg(nxrt_resources)]
pub(crate) use canonical::Proof as CanonicalProof;

const HALF: u32 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
const FLOAT: u32 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
#[cfg(all(test, feature = "compact-tail-test-probe"))]
const BOOL: u32 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
const I32: u32 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
const I64: u32 = ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;

#[cfg(nxrt_resources)]
#[derive(Clone, Copy)]
enum ExactFault {
    None = 0,
    #[cfg(feature = "compact-tail-test-probe")]
    AfterCommit = 1,
    #[cfg(feature = "compact-tail-test-probe")]
    LostReceipt = 2,
}

#[cfg(all(nxrt_resources, feature = "compact-tail-test-probe"))]
impl ExactFault {
    fn requested() -> Option<Self> {
        match std::env::var("NXRT_STAGED_KV_TAIL_EXACT_METAL_PROBE").as_deref() {
            Ok("1") => Some(Self::None),
            Ok("fail") => Some(Self::AfterCommit),
            Ok("lost") => Some(Self::LostReceipt),
            _ => None,
        }
    }
}

struct Writer {
    history: usize,
    indices: TensorRef,
    update: TensorRef,
    position: usize,
    history_name: String,
    position_name: String,
    present: OutRef,
}

pub(crate) struct SplitAttention {
    writers: [Writer; 2],
    attention: usize,
    skipped: [usize; 4],
    query: TensorRef,
    mask: TensorRef,
    output: OutRef,
}

impl SplitAttention {
    fn recognize(
        nodes: &[NodeDesc],
        attention: usize,
        producers: &HashMap<&str, usize>,
        uses: &HashMap<&str, Vec<usize>>,
    ) -> Option<Self> {
        let host = |port: &TensorRef| {
            (port.source == Src::CtxInput && !port.constant).then_some(port.ctx_index)
        };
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
        let producer = |port: &TensorRef| {
            (port.source == Src::Intermediate).then_some(())?;
            producers.get(port.name.as_str()).copied()
        };
        let exclusive =
            |name: &str, consumer| uses.get(name).is_some_and(|u| u.as_slice() == [consumer]);
        let trace_writer = |port: &TensorRef| {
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
                || !exclusive(&fp32.name, attention)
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
            let Some(ScatterPosition::FullBnsh(position)) = n.scatter_slot.as_deref() else {
                return None;
            };
            if !present.external || present.otype != HALF || !exclusive(&present.name, cast) {
                return None;
            }
            let writer = Writer {
                history: host(history)?,
                indices: indices.clone(),
                update: update.clone(),
                position: host(position)?,
                history_name: history.name.clone(),
                position_name: position.name.clone(),
                present: present.clone(),
            };
            (scatter < cast && cast < attention).then_some((writer, scatter, cast))
        };
        let (key, ks, kc) = trace_writer(k)?;
        let (value, vs, vc) = trace_writer(v)?;
        if key.position != value.position || key.present.ctx_index == value.present.ctx_index {
            return None;
        }
        Some(Self {
            writers: [key, value],
            attention,
            skipped: [ks, kc, vs, vc],
            query: q.clone(),
            mask: mask.clone(),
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

    fn encode(
        &self,
        node: &NodeDesc,
        ctx: &mut TranslationContext<'_>,
        call: &Invocation<'_>,
        extents: [i64; 2],
        #[cfg(nxrt_resources)] exact: Option<(ExactFault, &[Array; 2])>,
    ) -> Result<(), MlxError> {
        let read = |slot| call.input(slot);
        let history = [
            read(self.writers[0].history)?,
            read(self.writers[1].history)?,
        ];
        let [1, heads, capacity, width] = history[0].shape.as_slice() else {
            return Err("MLX compact tail: expected batch-one BNSH history".into());
        };
        let q = ctx.resolve(&self.query)?;
        let tail = [
            ctx.resolve(&self.writers[0].update)?,
            ctx.resolve(&self.writers[1].update)?,
        ];
        let mask = ctx.resolve(&self.mask)?;
        let pos = read(self.writers[0].position)?;
        let q_shape = ctx.shape_of(q);
        let [1, query_heads, rows, q_width] = q_shape.as_slice() else {
            return Err("MLX compact tail: expected batch-one BNSH queries".into());
        };
        let expected_tail = [1, *heads, *rows, *width];
        for writer in &self.writers {
            let indices = ctx.resolve(&writer.indices)?;
            if ctx.shape_of(indices) != expected_tail {
                return Err("MLX compact tail: broadcast indices must cover both FP16 K/V candidates exactly".into());
            }
        }
        if !(1..=MAX_DRAFT_ROWS).contains(rows)
            || *rows >= *capacity
            || extents != [i64::from(*rows); 2]
            || *heads <= 0
            || *query_heads <= 0
            || query_heads % heads != 0
            || width != q_width
            || ctx.dtype_of(q) != mlx::mlx_dtype__MLX_FLOAT32
            || history
                .iter()
                .any(|kv| kv.shape != history[0].shape || kv.dtype != HALF)
            || tail.iter().any(|&kv| {
                ctx.shape_of(kv) != expected_tail || ctx.dtype_of(kv) != mlx::mlx_dtype__MLX_FLOAT16
            })
            || pos.shape != [1, *rows]
            || !matches!(pos.dtype, I32 | I64)
        {
            return Err("MLX compact tail: request exact draft-sized bindings for both FP16 K/V outputs with matching BNSH geometry".into());
        }
        let (base, positions) = checked_append(&pos, *rows, *capacity, call.has_canonical_proof())?;
        if ctx.dtype_of(mask) != mlx::mlx_dtype__MLX_BOOL
            || !matches!(ctx.shape_of(mask).as_slice(),
            [1, mh, mr, mk] if (*mh == 1 || mh == query_heads) && mr == rows && mk == capacity)
        {
            return Err("MLX compact tail: use a full-capacity boolean attention mask".into());
        }
        let mask = ctx.contiguous_eval(mask)?;
        let mask_ptr = ctx.host_ptr(mask);
        if mask_ptr.is_null() {
            return Err("MLX compact tail: evaluated boolean mask is not Host-readable".into());
        }
        // SAFETY: the evaluated contiguous boolean array owns one byte per element.
        let mask_bytes = unsafe { std::slice::from_raw_parts(mask_ptr, ctx.size_of(mask)) };
        let tracer = crate::trace::tracer();
        let (mut retained, mut candidate) = (0_u64, 0_u64);
        for (i, line) in mask_bytes.chunks_exact(*capacity as usize).enumerate() {
            let visible = base as usize + i % *rows as usize + 1;
            if line[..visible].iter().any(|&v| v > 1) || line[visible..].iter().any(|&v| v != 0) {
                return Err(
                    "MLX compact tail: mask must hide future rows and unused history lanes".into(),
                );
            }
            if tracer.is_enabled() {
                let prefix = base as usize;
                retained += line[..prefix].iter().filter(|&&b| b != 0).count() as u64;
                candidate += line[prefix..visible].iter().filter(|&&b| b != 0).count() as u64;
            }
        }
        let scale = attr_scale(node, *width);
        #[cfg(nxrt_resources)]
        let exact = exact
            .map(|(fault, arrays)| {
                self.run_exact_metal(ctx, call, arrays, q, tail, mask, base, scale, fault)
            })
            .transpose()?;
        #[cfg(not(nxrt_resources))]
        let exact = None;
        let y = if let Some(y) = exact {
            if tracer.is_enabled() {
                // Count shader-level loads, including repeated GQA reads, not DRAM traffic.
                let bytes_per_visible =
                    (*query_heads / ctx.shape_of(mask)[1]) as u64 * *width as u64 * 2;
                for writer in &self.writers {
                    tracer.record_exact_tail_read(
                        &writer.history_name,
                        base,
                        *rows,
                        retained * bytes_per_visible,
                        candidate * bytes_per_visible,
                    );
                }
            }
            y
        } else {
            let history_raw = history.each_ref().map(|kv| ctx.keep(kv.prefix(base)));
            retained_tail_attention(
                ctx,
                q,
                history_raw,
                tail,
                mask,
                (&positions, *capacity),
                scale,
            )?
        };
        for (writer, candidate) in self.writers.iter().zip(tail) {
            ctx.bind(&writer.present, candidate);
        }
        ctx.bind(&self.output, y);
        Ok(())
    }

    #[cfg(nxrt_resources)]
    fn preflight_exact(
        &self,
        call: &Invocation<'_>,
        extents: [i64; 2],
    ) -> Result<[Array; 2], MlxError> {
        let import = |i: usize| -> Result<Array, MlxError> {
            let slot = self.writers[i].history;
            let history = call.input(slot)?;
            let [1, heads, capacity, width] = history.shape.as_slice() else {
                return Err("MLX exact tail requires batch-one BNSH history".into());
            };
            if history.dtype != HALF
                || *heads <= 0
                || !(32..=256).contains(width)
                || width % 32 != 0
                || !(1..=i64::from(MAX_DRAFT_ROWS)).contains(&extents[i])
                || extents[i] >= i64::from(*capacity)
                || extents[0] != extents[1]
            {
                return Err(
                    "MLX exact tail needs FP16 history and exact compact K/V dimensions".into(),
                );
            }
            checked_append(
                &call.input(self.writers[i].position)?,
                extents[i] as i32,
                *capacity,
                call.has_canonical_proof(),
            )?;
            let owner = call.resources.retain_input_backing(slot)?
                .ok_or_else(|| format!("MLX exact tail requires original retained input '{0}'; bind registered Host storage", self.writers[i].history_name))?;
            let array = owner.import(&history.shape, mlx::mlx_dtype__MLX_FLOAT16)?
                .ok_or_else(|| format!("MLX exact tail cannot import original input '{0}'; bind aligned unified-memory Host storage", self.writers[i].history_name))?;
            if array.data_bytes().cast() != history.data.cast_const() {
                return Err(
                    "MLX exact tail: imported data does not match the retained history address"
                        .into(),
                );
            }
            Ok(array)
        };
        Ok([import(0)?, import(1)?])
    }

    #[cfg(nxrt_resources)]
    #[allow(clippy::too_many_arguments)]
    fn run_exact_metal(
        &self,
        ctx: &mut TranslationContext<'_>,
        call: &Invocation<'_>,
        history: &[Array; 2],
        q: mlx::mlx_array,
        tail: [mlx::mlx_array; 2],
        mask: mlx::mlx_array,
        base: i32,
        scale: f32,
        fault: ExactFault,
    ) -> Result<mlx::mlx_array, MlxError> {
        let _exact = crate::trace::tracer().phase("test_staged_kv_tail_exact_metal");
        let shape = ctx.shape_of(q);
        if !(32..=256).contains(&shape[3]) || shape[3] % 32 != 0 || !scale.is_finite() {
            return Err(
                "MLX exact tail: use finite scale and head width divisible by 32 up to 256".into(),
            );
        }
        let q = ctx.contiguous_eval(q)?;
        let [k, v] = tail;
        let [k, v] = [ctx.contiguous_eval(k)?, ctx.contiguous_eval(v)?];
        let inputs = [q, history[0].as_raw(), history[1].as_raw(), k, v, mask];
        let mut output = vec![0.0_f32; ctx.size_of(q)];
        let mut error = [0; 1024];
        unsafe extern "C" {
            fn nxrt_mlx_exact_retained_tail(
                inputs: *const mlx::mlx_array,
                body: *const std::ffi::c_char,
                base: i32,
                scale: f32,
                fault: i32,
                output: *mut f32,
                output_count: usize,
                error: *mut std::ffi::c_char,
                error_capacity: usize,
            ) -> i32;
        }
        let body = concat!(include_str!("ops/attention/retained_tail.metal"), "\0");
        // The retained histories are never wired into the lazy MLX evaluator.
        let status = {
            let _submit = crate::trace::tracer().phase("test_staged_kv_tail_exact_submit");
            unsafe {
                nxrt_mlx_exact_retained_tail(
                    inputs.as_ptr(),
                    body.as_ptr().cast(),
                    base,
                    scale,
                    fault as i32,
                    output.as_mut_ptr(),
                    output.len(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            }
        };
        if status != 0 {
            let error = unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) };
            let mut reason = format!("MLX exact tail: {}", error.to_string_lossy());
            if status == 2 {
                call.exact_completion_unproven.set(true);
                for writer in &self.writers {
                    if let Err(error) = call.resources.invalidate_input_at(writer.history) {
                        reason.push_str(&format!(
                            "; cannot revoke '{}': {error}",
                            writer.history_name
                        ));
                    }
                }
                reason.push_str("; exact submission quarantined, recreate the provider");
            }
            return Err(reason);
        }
        Ok(ctx.from_host(output.as_ptr().cast(), &shape, mlx::mlx_dtype__MLX_FLOAT32))
    }
}

fn checked_append(
    pos: &Host,
    rows: i32,
    capacity: i32,
    allow_empty_prefix: bool,
) -> Result<(i32, Vec<i64>), MlxError> {
    if rows <= 0 || pos.shape != [1, rows] || !matches!(pos.dtype, I32 | I64) {
        return Err(
            "MLX compact tail: supply integer positions with the exact draft extent".into(),
        );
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
    let base = i32::try_from(positions[0])
        .ok()
        .filter(|&b| b >= i32::from(!allow_empty_prefix) && b <= capacity - rows)
        .filter(|&b| positions.iter().copied().eq(i64::from(b)..i64::from(b) + i64::from(rows)))
        .ok_or(if allow_empty_prefix {
            "MLX retained tail: positions must describe a nonnegative contiguous draft within capacity"
        } else {
            "MLX compact tail: positions must give a nonempty retained prefix and a contiguous draft within capacity"
        })?;
    Ok((base, positions))
}

pub(crate) struct SplitPlan {
    attention: Vec<SplitAttention>,
    skipped: HashSet<usize>,
    inputs: Vec<usize>,
}

impl SplitPlan {
    pub(crate) fn recognize(nodes: &[NodeDesc]) -> Option<Self> {
        let writers = nodes
            .iter()
            .filter(|node| {
                matches!(
                    node.scatter_slot.as_deref(),
                    Some(ScatterPosition::FullBnsh(_))
                )
            })
            .count();
        if writers == 0 {
            log::debug!(
                "staged KV tail: no proven full BNSH writers in {} nodes",
                nodes.len()
            );
            return None;
        }
        let mut producers = HashMap::new();
        let mut uses = HashMap::<_, Vec<_>>::new();
        let mut inputs = HashSet::new();
        let mut output_slots = HashSet::new();
        for (i, node) in nodes.iter().enumerate() {
            if !node.subgraphs.is_empty() {
                log::debug!(
                    "staged KV tail: opaque subgraphs of {}::{} at position {i} prevent staging {writers} writers",
                    node.domain,
                    node.op_type
                );
                return None;
            }
            for output in &node.outputs {
                if output.name.is_empty() && !output.external {
                    continue;
                }
                if producers.insert(output.name.as_str(), i).is_some()
                    || (output.external && !output_slots.insert(output.ctx_index))
                {
                    return None;
                }
            }
            node.visit_runtime_dependencies(&mut |port| {
                uses.entry(port.name.as_str()).or_default().push(i);
                if port.source == Src::CtxInput {
                    inputs.insert(port.ctx_index);
                }
            });
        }
        let attention: Vec<_> = (0..nodes.len())
            .filter_map(|index| SplitAttention::recognize(nodes, index, &producers, &uses))
            .collect();
        let mut skipped = HashSet::new();
        if attention.is_empty()
            || attention
                .iter()
                .flat_map(|split| split.skipped)
                .any(|i| !skipped.insert(i))
            || attention.len() * 2 != writers
        {
            log::debug!(
                "staged KV tail: {} exclusive split Attention pairs do not cover {writers} full BNSH writers",
                attention.len()
            );
            return None;
        }
        let selected: HashSet<_> = attention.iter().map(|split| split.attention).collect();
        for (i, node) in nodes.iter().enumerate() {
            if !skipped.contains(&i)
                && !selected.contains(&i)
                && !crate::registry::supports_staged_outputs(node)
            {
                log::debug!(
                    "staged KV tail: unaudited ordinary node {}::{} at position {i} prevents staging {writers} writers",
                    node.domain,
                    node.op_type
                );
                return None;
            }
        }
        let visible = |port: &TensorRef, consumer| match port.source {
            Src::CtxInput => !port.constant,
            Src::Intermediate => producers
                .get(port.name.as_str())
                .is_some_and(|&i| i < consumer && !skipped.contains(&i)),
            _ => false,
        };
        if attention.iter().any(|s| {
            !visible(&s.query, s.attention)
                || !visible(&s.mask, s.attention)
                || s.writers
                    .iter()
                    .any(|w| !visible(&w.update, s.attention) || !visible(&w.indices, s.attention))
        }) {
            return None;
        }
        let mut inputs: Vec<_> = inputs.into_iter().collect();
        inputs.sort_unstable();
        Some(Self {
            attention,
            skipped,
            inputs,
        })
    }

    pub(crate) fn matches(&self, names: [&std::ffi::CStr; 3]) -> bool {
        self.attention.iter().any(|split| split.matches(names))
    }

    pub(crate) fn try_run(&self, plan: &mut Plan, call: &Invocation<'_>) -> Result<bool, MlxError> {
        let mut compact = Vec::with_capacity(self.attention.len());
        for split in &self.attention {
            let extents = split
                .writers
                .each_ref()
                .map(|w| unsafe { (call.extent)(call.context, w.present.ctx_index, 2) });
            let is_compact = if extents == [-1; 2] {
                false
            } else {
                let history = call.input(split.writers[0].history)?;
                let [1, _, capacity, _] = history.shape.as_slice() else {
                    return Err("MLX compact tail: expected batch-one BNSH history".into());
                };
                extents
                    .iter()
                    .any(|&e| e != -1 && e != i64::from(*capacity))
            };
            compact.push(is_compact.then_some(extents));
        }
        if compact.iter().all(Option::is_none) {
            return Ok(false);
        }
        if compact.iter().any(Option::is_none) {
            return Err("MLX compact tail: bind both exact draft-sized outputs for every selected Attention or use full outputs for the whole partition".into());
        }
        let occupied = self
            .inputs
            .iter()
            .map(|&slot| call.input(slot).map(|input| input.range()))
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(nxrt_resources)]
        let checked_outputs = call
            .canonical
            .map(|proof| {
                let rows = i32::try_from(compact[0].unwrap()[0])
                    .map_err(|_| "MLX retained tail: invalid requested draft width")?;
                if !(1..=MAX_DRAFT_ROWS).contains(&rows) {
                    return Err("MLX retained tail: request a negotiated draft width".into());
                }
                proof.check_inputs(call, rows)?;
                proof.bind_outputs(call, rows, occupied.clone())
            })
            .transpose()?;
        #[cfg(not(nxrt_resources))]
        let checked_outputs = None;
        #[cfg(nxrt_resources)]
        let fault = call.canonical.map(|_| ExactFault::None);
        #[cfg(all(nxrt_resources, feature = "compact-tail-test-probe"))]
        let fault = ExactFault::requested().or(fault);
        #[cfg(nxrt_resources)]
        let exact = fault
            .map(|fault| {
                let histories = self
                    .attention
                    .iter()
                    .zip(compact.iter().flatten())
                    .map(|(split, &extents)| split.preflight_exact(call, extents))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok::<_, MlxError>((fault, histories))
            })
            .transpose()?;
        let nodes = std::mem::take(&mut plan.nodes);
        let mut ctx =
            TranslationContext::new(plan, call.api, call.context, call.stream, call.resources);
        ctx.stage_compact_runtime_inputs();
        let result = (|| {
            let mut selected = self
                .attention
                .iter()
                .zip(compact.into_iter().flatten())
                .enumerate()
                .peekable();
            for (index, node) in nodes.iter().enumerate() {
                if let Some((_ordinal, (split, extents))) =
                    selected.next_if(|(_, (s, _))| s.attention == index)
                {
                    let _split = crate::trace::tracer().phase("test_staged_kv_tail_attention");
                    split
                        .encode(
                            node,
                            &mut ctx,
                            call,
                            extents,
                            #[cfg(nxrt_resources)]
                            exact
                                .as_ref()
                                .map(|(fault, histories)| (*fault, &histories[_ordinal])),
                        )
                        .map_err(|error| {
                            format!("staged Attention output '{}': {error}", split.output.name)
                        })?;
                } else if self.skipped.contains(&index) {
                    let _elision =
                        crate::trace::tracer().phase("test_staged_kv_tail_skip_scatter_cast");
                } else {
                    crate::registry::translate(&mut ctx, node).map_err(|error| {
                        format!(
                            "MLX compact tail: ordinary node #{index} {}::{}: {error}",
                            node.domain, node.op_type
                        )
                    })?;
                }
            }
            ctx.require_functional_compact_outputs()?;
            prepare_outputs(&mut ctx, &nodes, call, occupied, checked_outputs)
        })();
        let result = if unsafe { mlx::mlx_synchronize(call.stream) } != 0 {
            ctx.quarantine_staged_arrays();
            if let Ok(Publication { arrays, copies: _ }) = result {
                std::mem::forget(arrays);
            }
            Err("MLX compact tail: could not prove device completion; staging quarantined, recreate the provider".into())
        } else {
            result.map(|publication| publication.publish(self))
        };
        drop(ctx);
        plan.nodes = nodes;
        result.map(|()| true)
    }
}

struct Publication {
    arrays: VectorArray,
    copies: Vec<(String, Host, *const u8)>,
}

impl Publication {
    fn publish(self, split: &SplitPlan) {
        let tracer = crate::trace::tracer();
        let _publication = tracer.phase("test_staged_kv_tail_publication");
        for (name, out, source) in self.copies {
            if out.bytes != 0 {
                // SAFETY: exact sizes, synchronously live Host outputs and disjoint destinations.
                unsafe { ptr::copy_nonoverlapping(source, out.data.cast(), out.bytes) };
                if tracer.is_enabled()
                    && split.attention.iter().any(|attention| {
                        attention
                            .writers
                            .iter()
                            .any(|writer| writer.present.name == name)
                    })
                {
                    tracer.record_compact_tail_write(&name, out.shape[2], out.bytes);
                }
            }
        }
    }
}

fn prepare_outputs(
    ctx: &mut TranslationContext<'_>,
    nodes: &[NodeDesc],
    call: &Invocation<'_>,
    mut occupied: Vec<Range<usize>>,
    mut checked: Option<HashMap<String, Host>>,
) -> Result<Publication, MlxError> {
    let mut arrays = VectorArray::new();
    let external: Vec<_> = nodes
        .iter()
        .flat_map(|n| &n.outputs)
        .filter(|o| o.external)
        .collect();
    for output in &external {
        let value = ctx
            .env_get(&output.name)
            .ok_or_else(|| format!("MLX compact tail: missing output '{}'", output.name))?;
        let value = ctx.boundary_array(output, value)?;
        arrays.append(ctx.contiguous(value)?);
    }
    crate::mlx::eval(&arrays)?;
    let mut copies = Vec::with_capacity(external.len());
    for (index, output) in external.into_iter().enumerate() {
        let array = arrays.get(index);
        let shape = ctx.shape_of(array.as_raw());
        let out = if let Some(checked) = &mut checked {
            let out = checked
                .remove(&output.name)
                .ok_or("MLX retained tail: output missing from compiled geometry")?;
            if out.shape != shape {
                return Err(format!(
                    "MLX retained tail: evaluator violated compiled geometry for '{}'",
                    output.name
                ));
            }
            out
        } else {
            let out = call.output(output, &shape)?;
            reserve_disjoint(&mut occupied, &out)?;
            out
        };
        let source = array.data_bytes();
        if array.size().checked_mul(array.itemsize()) != Some(out.bytes)
            || (out.bytes != 0 && source.is_null())
        {
            return Err(format!(
                "MLX compact tail: incompatible evaluated storage for '{}'",
                output.name
            ));
        }
        copies.push((output.name.clone(), out, source));
    }
    Ok(Publication { arrays, copies })
}

fn reserve_disjoint(occupied: &mut Vec<Range<usize>>, out: &Host) -> Result<(), MlxError> {
    let dst = out.range();
    if out.bytes != 0
        && occupied
            .iter()
            .any(|r| !r.is_empty() && r.start < dst.end && dst.start < r.end)
    {
        return Err(
            "MLX compact tail: bind disjoint Host outputs that do not alias any input".into(),
        );
    }
    occupied.push(dst);
    Ok(())
}

pub(crate) struct Invocation<'a> {
    pub(crate) api: &'a ort::OrtApi,
    pub(crate) context: *mut ort::OrtKernelContext,
    pub(crate) stream: mlx::mlx_stream,
    pub(crate) resources: &'a OperationResources,
    pub(crate) extent: BoundExtent,
    #[cfg(nxrt_resources)]
    pub(crate) canonical: Option<&'a CanonicalProof>,
    #[cfg(nxrt_resources)]
    pub(crate) exact_completion_unproven: std::cell::Cell<bool>,
}

impl Invocation<'_> {
    fn has_canonical_proof(&self) -> bool {
        #[cfg(nxrt_resources)]
        {
            self.canonical.is_some()
        }
        #[cfg(not(nxrt_resources))]
        {
            false
        }
    }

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
            &format!(
                "bind exact MLX output '{}' for compact-tail invocation",
                output.name
            ),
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
        let bytes = shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?))
            .and_then(|n| {
                onnx_runtime_ir::DataType::from_onnx(dtype as i32)?.checked_storage_bytes(n)
            })
            .filter(|&n| n <= isize::MAX as usize)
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
        if (bytes != 0 && data.is_null()) || (data as usize).checked_add(bytes).is_none() {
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
        if self.bytes == 0 {
            return &[];
        }
        // SAFETY: the live Host tensor owns the checked dense byte range for this Compute.
        unsafe { std::slice::from_raw_parts(self.data.cast(), self.bytes) }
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

#[cfg(all(test, feature = "compact-tail-test-probe"))]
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
        inputs: Vec<Tensor>,
        outputs: Vec<Tensor>,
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
                inputs: vec![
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
                outputs: vec![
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
        extra.outputs[0].external = false;
        plan.nodes.insert(9, extra);
        assert!(SplitPlan::recognize(&plan.nodes).is_none());
        let mut opaque = compiled_plan();
        let mut unknown = opaque.nodes[0].clone();
        unknown.op_type = "FixtureOpaque".into();
        unknown.outputs[0].name = "opaque_result".into();
        opaque.nodes.insert(0, unknown);
        assert!(SplitPlan::recognize(&opaque.nodes).is_none());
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
                    run.outputs[2].dtype = I32;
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
            let before: Vec<_> = run.inputs.iter().map(|t| t.bytes.clone()).collect();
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

    #[test]
    fn explicit_state_outputs_share_the_compact_publication_boundary() {
        fn fixture(fail: bool) -> (Fixture, Plan) {
            let mut run = Fixture::new(true);
            let mut plan = compiled_plan();
            let encode = |values: &[f32]| {
                values
                    .iter()
                    .flat_map(|x| x.to_ne_bytes())
                    .collect::<Vec<_>>()
            };
            let mut input = |name: &str, shape: &[i64], values: &[f32]| {
                let port = TensorRef {
                    name: name.into(),
                    source: Src::CtxInput,
                    ctx_index: run.inputs.len(),
                    ..TensorRef::absent()
                };
                run.inputs.push(tensor(shape, FLOAT, encode(values)));
                port
            };
            let mut conv = NodeDesc::new(
                "CausalConvWithState".into(),
                String::new(),
                27,
                plan.nodes[0].compile_shape_safety,
            );
            conv.inputs = vec![
                input("conv_x", &[1, 1, 2], &[2., 3.]),
                input("conv_weights", &[1, 1, 2], &[1., 1.]),
                TensorRef::absent(),
                input("conv_past", &[1, 1, 1], &[1.]),
            ];
            let mut scan = conv.clone();
            scan.op_type = "LinearAttention".into();
            scan.strings.insert("update_rule".into(), "linear".into());
            for name in ["q_num_heads", "kv_num_heads"] {
                scan.ints.insert(name.into(), 1);
            }
            scan.inputs = vec![
                input("scan_q", &[1, 2, 1], &[1., 1.]),
                input("scan_k", &[1, 2, 1], &[1., 1.]),
                input("scan_v", &[1, 2, 1], &[2., 3.]),
                input("scan_past", &[1, 1, 1, 1], &[4.]),
            ];
            let mut output = |name: &str, shape: &[i64], dtype| {
                let out = OutRef {
                    name: name.into(),
                    external: true,
                    ctx_index: run.outputs.len(),
                    otype: FLOAT,
                };
                run.outputs.push(tensor(
                    shape,
                    dtype,
                    vec![0xa7; shape.iter().product::<i64>() as usize * 4],
                ));
                out
            };
            conv.outputs = vec![
                output("conv_y", &[1, 1, 2], FLOAT),
                output("conv_present", &[1, 1, 1], FLOAT),
            ];
            scan.outputs = vec![
                output("scan_y", &[1, 2, 1], FLOAT),
                output(
                    "scan_present",
                    &[1, 1, 1, 1],
                    if fail { I32 } else { FLOAT },
                ),
            ];
            for node in [&conv, &scan] {
                assert_eq!(
                    crate::registry::semantic_state(node),
                    crate::registry::SemanticState::Unknown
                );
            }
            plan.nodes.extend([conv, scan]);
            (run, Plan::new(std::mem::take(&mut plan.nodes)))
        }

        for fail in [false, true] {
            let (mut run, plan) = fixture(fail);
            let before: Vec<_> = run.inputs.iter().map(|t| t.bytes.clone()).collect();
            let result = run.run(plan);
            assert_eq!(
                run.requests.iter().map(|r| r.0).collect::<Vec<_>>(),
                (0..7).collect::<Vec<_>>()
            );
            if fail {
                let error = result.unwrap_err();
                assert!(
                    error.contains("scan_present") && error.contains("wrong bound shape or dtype"),
                    "{error}"
                );
                assert!(
                    run.outputs
                        .iter()
                        .all(|t| t.bytes.iter().all(|&b| b == 0xa7))
                );
            } else {
                result.unwrap();
                run.assert_y();
                for (tensor, expected) in
                    run.outputs[3..]
                        .iter()
                        .zip([&[3., 5.][..], &[3.], &[6., 9.], &[9.]])
                {
                    let values: Vec<_> = tensor
                        .bytes
                        .chunks_exact(4)
                        .map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
                        .collect();
                    assert_eq!(values, expected);
                }
            }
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
