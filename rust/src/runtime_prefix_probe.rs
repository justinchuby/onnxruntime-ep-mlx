//! Compile-time evidence for a test-only runtime-bounded reader. This does not
//! alter semantic-state inventory or authorize any resident lease.
use crate::engine::{NodeDesc, Plan, Src, TensorRef};
use crate::ops::attention::{prefix_attention_header, prefix_plain_node};
use crate::ort_graph::{DimensionMetadata as Dim, OrtGraphSnapshot};
use crate::sys::ort::{self, ONNXTensorElementDataType as DType};
use onnx_runtime_ir::DataType;
use onnx_std::schema::{AttributeDefault, SchemaRegistry};
use std::collections::HashSet;
use std::sync::OnceLock;

fn audited_attention_revision(node: &NodeDesc, visibility: DataType) -> Option<i32> {
    if node.since_version == 25 {
        return Some(25);
    }
    // Native reports the imported opset, not the resolved operator revision.
    // Limit this extra lookup to the Device-only real-stage control.
    if node.since_version != 29
        || visibility != DataType::Uint8
        || !node.ints.is_empty()
        || node.floats.len() != 1
        || node.floats.get("scale") != Some(&0.0625)
    {
        return None;
    }
    static SCHEMAS: OnceLock<SchemaRegistry> = OnceLock::new();
    let schema = SCHEMAS.get_or_init(SchemaRegistry::builtins).lookup(
        &node.op_type,
        &node.domain,
        u64::try_from(node.since_version).ok()?,
    )?;
    let unbounded = |name| {
        schema
            .attributes
            .iter()
            .any(|attr| attr.name == name && attr.default == Some(AttributeDefault::Int(-1)))
    };
    (schema.since_version == 25 && unbounded("left_window_size") && unbounded("right_window_size"))
        .then_some(25)
}

fn literal(input: &TensorRef, expected: i64) -> bool {
    input.is_constant_initializer()
        && input.init.as_ref().is_some_and(|init| {
            init.dtype == DataType::Int64.to_onnx() as DType
                && init.shape == [1]
                && init.count == 1
                && init
                    .owned
                    .as_deref()
                    .is_some_and(|bytes| &**bytes == expected.to_le_bytes())
        })
}

fn static_shape(snapshot: &OrtGraphSnapshot, name: &str, dtype: DataType) -> Option<Vec<usize>> {
    let fact = snapshot
        .values
        .get(snapshot.value_by_name.get(name)?)?
        .tensor
        .as_ref()?;
    if fact.dtype != Some(dtype) {
        return None;
    }
    fact.shape
        .as_ref()?
        .iter()
        .map(|dim| match dim {
            Dim::Static(n) => Some(*n),
            Dim::Symbolic(_) => None,
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OwnedReaderProfile {
    pub(crate) key: usize,
    pub(crate) value: usize,
    pub(crate) mask: usize,
    pub(crate) query: usize,
    pub(crate) end: usize,
    pub(crate) heads: usize,
    pub(crate) capacity: usize,
    pub(crate) width: usize,
    pub(crate) query_heads: usize,
    pub(crate) scale_bits: u32,
}

pub(crate) fn prove(
    plan: &Plan,
    snapshot: &OrtGraphSnapshot,
) -> (bool, Option<OwnedReaderProfile>) {
    (
        prove_profile(plan, snapshot, DataType::Bool).is_some(),
        prove_profile(plan, snapshot, DataType::Uint8),
    )
}

fn prove_profile(
    plan: &Plan,
    snapshot: &OrtGraphSnapshot,
    visibility: DataType,
) -> Option<OwnedReaderProfile> {
    let scope = &plan.nodes;
    if scope.len() != 7
        || plan.has_cross_run_attention_state()
        || plan.compiled.enabled
        || plan.prefill.enabled
        || plan.general.enabled
        || plan.regional.is_some()
    {
        return None;
    }
    let node = scope.iter().find(|node| {
        audited_attention_revision(node, visibility)
            .is_some_and(|revision| prefix_attention_header(node, revision))
    })?;
    let [query, key, value, mask] = node.inputs.as_slice() else {
        return None;
    };
    let [output] = node.outputs.as_slice() else {
        return None;
    };
    if !output.external || output.ctx_index != 0 {
        return None;
    }
    let runtime = |input: &TensorRef| {
        input.source == Src::CtxInput && !input.constant && !input.name.is_empty()
    };
    if !runtime(query) {
        return None;
    }
    let query_shape = static_shape(snapshot, &query.name, DataType::Float32)?;
    let [1, query_heads, 1, width] = query_shape.as_slice() else {
        return None;
    };
    if *query_heads == 0
        || *width == 0
        || static_shape(snapshot, &output.name, DataType::Float32)? != query_shape
    {
        return None;
    }
    let private = |input: &TensorRef, op, dtype: DataType| -> Option<&NodeDesc> {
        if input.source != Src::Intermediate
            || scope
                .iter()
                .flat_map(|n| &n.inputs)
                .filter(|i| i.name == input.name)
                .count()
                != 1
        {
            return None;
        }
        let candidate = scope.iter().find(|n| {
            matches!(n.outputs.as_slice(), [out]
            if out.name == input.name && !out.external && out.otype == dtype.to_onnx() as DType)
        })?;
        (candidate.op_type == op && prefix_plain_node(candidate) && candidate.floats.is_empty())
            .then_some(candidate)
    };
    let mut selected = HashSet::new();
    let mut data_slots = HashSet::from([query.ctx_index]);
    let mut end_port = None;
    let mut geometry = None;
    let mut ports = [0; 3];
    for (index, (operand, src_dtype, dst_dtype, axis)) in [
        (key, DataType::Float16, DataType::Float32, 2),
        (value, DataType::Float16, DataType::Float32, 2),
        (mask, visibility, DataType::Bool, 3),
    ]
    .into_iter()
    .enumerate()
    {
        let cast = private(operand, "Cast", dst_dtype)?;
        let [cast_input] = cast.inputs.as_slice() else {
            return None;
        };
        if cast.ints.len() != 1
            || cast.ints.get("to").copied() != Some(i64::from(dst_dtype.to_onnx()))
        {
            return None;
        }
        let slice = private(cast_input, "Slice", src_dtype)?;
        let [data, start, end, axes] = slice.inputs.as_slice() else {
            return None;
        };
        if slice.since_version < 10
            || !slice.ints.is_empty()
            || !selected.insert(&cast.outputs[0].name)
            || !selected.insert(&slice.outputs[0].name)
            || !runtime(data)
            || !runtime(end)
            || !data_slots.insert(data.ctx_index)
            || !literal(start, 0)
            || !literal(axes, axis)
            || end_port
                .replace((end.name.as_str(), end.ctx_index))
                .is_some_and(|old| old != (end.name.as_str(), end.ctx_index))
            || static_shape(snapshot, &end.name, DataType::Int64)? != [1]
        {
            return None;
        }
        ports[index] = data.ctx_index;
        let shape = static_shape(snapshot, &data.name, src_dtype)?;
        match shape.as_slice() {
            [1, heads, capacity, head_width]
                if axis == 2
                    && *heads > 0
                    && *capacity > 0
                    && width == head_width
                    && query_heads % heads == 0
                    && !geometry
                        .replace((*heads, *capacity))
                        .is_some_and(|old| old != (*heads, *capacity)) => {}
            [1, 1, 1, capacity]
                if axis == 3 && geometry.is_some_and(|(_, rows)| rows == *capacity) => {}
            _ => return None,
        }
    }
    let [key, value, mask] = ports;
    let (_, end) = end_port?;
    let (heads, capacity) = geometry?;
    if node.since_version == 29 && (heads, capacity, *width, *query_heads) != (2, 4096, 256, 16) {
        return None;
    }
    (!data_slots.contains(&end)).then_some(OwnedReaderProfile {
        key,
        value,
        mask,
        query: query.ctx_index,
        end,
        heads,
        capacity,
        width: *width,
        query_heads: *query_heads,
        scale_bits: crate::ops::attention::attr_scale(node, i32::try_from(*width).ok()?).to_bits(),
    })
}

/// Cold test-only probe; does not grant permission to access a resident pair.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn nxrt_mlx_probe_owned_prefix_reader_v1(
    info: *const ort::OrtNodeComputeInfo,
) -> i32 {
    std::panic::catch_unwind(|| unsafe {
        crate::runtime::with_live_plan(info, |plan| i32::from(plan.owned_reader_profile.is_some()))
            .unwrap_or(-1)
    })
    .unwrap_or(-1)
}

/// Diagnostic only. `info` must be the live callback owner from this library.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "C" fn nxrt_mlx_probe_runtime_prefix_reader_v1(
    info: *const ort::OrtNodeComputeInfo,
) -> i32 {
    std::panic::catch_unwind(|| unsafe {
        crate::runtime::with_live_plan(info, |plan| i32::from(plan.runtime_prefix_probe))
            .unwrap_or(-1)
    })
    .unwrap_or(-1)
}
