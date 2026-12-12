//! A compiled-partition proof for a single-query Host KV overlay.
use std::collections::HashMap;

use crate::engine::{MlxError, NodeDesc, Src, TranslationContext};
use crate::host_alias::{Binding, Publication};
use crate::sys::{mlx, ort};

#[derive(Default)]
pub(crate) struct Regions {
    attention: HashMap<String, Attention>,
    skipped: HashMap<String, String>,
}

struct Pair {
    scatter: NodeDesc,
    cast: NodeDesc,
}

struct Attention {
    key: Pair,
    value: Pair,
}

fn standard(node: &NodeDesc, op: &str) -> bool {
    node.op_type == op && matches!(node.domain.as_str(), "" | "ai.onnx")
}

fn count_uses<'a>(nodes: &'a [NodeDesc], counts: &mut HashMap<&'a str, usize>) {
    for node in nodes {
        node.visit_runtime_dependencies(&mut |input| *counts.entry(&input.name).or_default() += 1);
        for body in &node.subgraphs {
            for name in &body.output_names {
                *counts.entry(name).or_default() += 1;
            }
            count_uses(&body.nodes, counts);
        }
    }
}

impl Regions {
    pub(crate) fn is_empty(&self) -> bool {
        self.attention.is_empty()
    }

    pub(crate) fn recognize(nodes: &[NodeDesc]) -> Self {
        let mut regions = Self::default();
        let mut uses = HashMap::new();
        count_uses(nodes, &mut uses);
        let mut producers = HashMap::new();
        for node in nodes {
            if standard(node, "Attention")
                && node.inputs.len() >= 4
                && node.inputs[..4]
                    .iter()
                    .all(|input| input.source != Src::Absent)
                && node.inputs[4..]
                    .iter()
                    .all(|input| input.source == Src::Absent)
                && node.outputs.first().is_some_and(|out| {
                    !out.name.is_empty()
                        && out.otype
                            == ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
                })
                && node.outputs[1..].iter().all(|out| out.name.is_empty())
                && node.ints.is_empty()
                && node.floats.keys().all(|attr| attr == "scale")
                && node.strings.is_empty()
            {
                let pair = |name: &str| -> Option<Pair> {
                    let cast: &&NodeDesc = producers.get(name)?;
                    let [cast_in] = cast.inputs.as_slice() else {
                        return None;
                    };
                    let [cast_out] = cast.outputs.as_slice() else {
                        return None;
                    };
                    if !standard(cast, "Cast")
                        || cast_out.external
                        || uses.get(name) != Some(&1)
                        || cast_out.otype
                            != ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
                    {
                        return None;
                    }
                    let scatter: &&NodeDesc = producers.get(cast_in.name.as_str())?;
                    Binding::recognize(scatter)?;
                    if uses.get(cast_in.name.as_str()) != Some(&1)
                        || scatter.outputs[0].otype
                            != ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
                    {
                        return None;
                    }
                    Some(Pair {
                        scatter: (*scatter).clone(),
                        cast: (*cast).clone(),
                    })
                };
                if let (Some(key), Some(value)) =
                    (pair(&node.inputs[1].name), pair(&node.inputs[2].name))
                    && key.scatter.scatter_slot.as_ref().map(|slot| slot.ctx_index)
                        == value
                            .scatter
                            .scatter_slot
                            .as_ref()
                            .map(|slot| slot.ctx_index)
                {
                    let output_name = &node.outputs[0].name;
                    for member in [&key.scatter, &key.cast, &value.scatter, &value.cast] {
                        regions
                            .skipped
                            .insert(member.outputs[0].name.clone(), output_name.clone());
                    }
                    regions
                        .attention
                        .insert(output_name.clone(), Attention { key, value });
                }
            }
            for output in &node.outputs {
                if !output.name.is_empty() {
                    producers.insert(output.name.as_str(), node);
                }
            }
        }
        regions
    }

    pub(crate) fn capture_boundary(&self, node: &NodeDesc) -> bool {
        node.outputs.first().is_some_and(|output| {
            self.skipped.contains_key(&output.name) || self.attention.contains_key(&output.name)
        })
    }

    pub(crate) fn any_active(&self, publication: &Publication) -> bool {
        self.attention
            .keys()
            .any(|name| self.active(name, publication).is_some())
    }

    fn active(&self, name: &str, publication: &Publication) -> Option<(&Attention, bool)> {
        let region = self.attention.get(name)?;
        let key = &region.key.scatter.outputs[0].name;
        let value = &region.value.scatter.outputs[0].name;
        for (bindings, compact) in [
            (&publication.outputs, true),
            (&publication.isolated_reads, false),
        ] {
            if let (Some(key), Some(value)) = (bindings.get(key), bindings.get(value))
                && key.row == value.row
                && key.shape == value.shape
                && key.destination != value.destination
            {
                return Some((region, compact));
            }
        }
        None
    }

    pub(crate) fn contains_active(&self, node: &NodeDesc, publication: &Publication) -> bool {
        node.outputs.first().is_some_and(|output| {
            let attention = self.skipped.get(&output.name).unwrap_or(&output.name);
            self.active(attention, publication).is_some()
        })
    }

    pub(crate) fn translate(
        &self,
        node: &NodeDesc,
        ctx: &mut TranslationContext,
    ) -> Result<bool, MlxError> {
        let Some(output) = node.outputs.first() else {
            return Ok(false);
        };
        if let Some(attention) = self.skipped.get(&output.name) {
            let Some((_, compact)) = self.active(attention, &ctx.host_alias_publication) else {
                return Ok(false);
            };
            if !compact && node.op_type == "ScatterElements" {
                // A snapshot still owns the old bytes. Preserve the full
                // distinct output, and isolate its input for the overlay read.
                ctx.copy_isolated_attention_input(&node.inputs[0])?;
                return Ok(false);
            }
            return Ok(true);
        }
        let Some((region, compact)) = self.active(&output.name, &ctx.host_alias_publication) else {
            return Ok(false);
        };
        if !region.fuse(node, ctx, compact)? {
            // A dynamic mask or device can decline. Restore deferred graph
            // producers before invoking the ordinary Attention handler.
            for pair in [&region.key, &region.value] {
                if compact {
                    crate::registry::translate(ctx, &pair.scatter)?;
                }
                crate::registry::translate(ctx, &pair.cast)?;
            }
            return Ok(false);
        }
        Ok(true)
    }
}

impl Attention {
    fn fuse(
        &self,
        node: &NodeDesc,
        ctx: &mut TranslationContext,
        compact: bool,
    ) -> Result<bool, MlxError> {
        if !crate::mlx::metal::is_gpu(ctx)? {
            return Ok(false);
        }
        let q = ctx.resolve(&node.inputs[0])?;
        let mask = ctx.resolve(&node.inputs[3])?;
        let k = ctx.resolve(&self.key.scatter.inputs[0])?;
        let v = ctx.resolve(&self.value.scatter.inputs[0])?;
        let new_k = ctx.resolve(&self.key.scatter.inputs[2])?;
        let new_v = ctx.resolve(&self.value.scatter.inputs[2])?;
        if compact
            && [&self.key, &self.value].iter().any(|pair| {
                !ctx.registered_host_aliases
                    .contains(&pair.scatter.inputs[0].ctx_index)
            })
        {
            return Ok(false);
        }
        let qshape = ctx.shape_of(q);
        let kshape = ctx.shape_of(k);
        let ([1, qh, 1, width], [1, kvh, capacity, kw]) = (qshape.as_slice(), kshape.as_slice())
        else {
            return Ok(false);
        };
        let (qh, kvh, width, capacity) = (*qh, *kvh, *width, *capacity);
        if kvh <= 0
            || qh <= 0
            || qh % kvh != 0
            || width != *kw
            || width <= 0
            || width > 256
            || width % 32 != 0
            || capacity <= 0
            || ctx.dtype_of(q) != mlx::mlx_dtype__MLX_FLOAT32
            || ctx.dtype_of(mask) != mlx::mlx_dtype__MLX_BOOL
            || ctx.shape_of(mask) != [1, 1, 1, capacity]
            || ctx.shape_of(v) != kshape
            || [k, v, new_k, new_v]
                .iter()
                .any(|&item| ctx.dtype_of(item) != mlx::mlx_dtype__MLX_FLOAT16)
            || [new_k, new_v]
                .iter()
                .any(|&item| ctx.shape_of(item) != [1, kvh, 1, width])
        {
            return Ok(false);
        }
        for pair in [&self.key, &self.value] {
            let indices = ctx.resolve(&pair.scatter.inputs[1])?;
            if ctx.shape_of(indices) != [1, kvh, 1, width]
                || !matches!(
                    ctx.dtype_of(indices),
                    mlx::mlx_dtype__MLX_INT32 | mlx::mlx_dtype__MLX_INT64
                )
            {
                return Ok(false);
            }
        }
        if qh > i32::MAX / 32 || u32::try_from(ctx.size_of(k)).is_err() {
            return Ok(false);
        }
        let scale = node
            .floats
            .get("scale")
            .copied()
            .filter(|&s| s != 0.)
            .unwrap_or_else(|| 1. / (width as f32).sqrt());
        if !scale.is_finite() || scale <= 0. {
            return Ok(false);
        }
        let slot = ctx.resolve(
            self.key
                .scatter
                .scatter_slot
                .as_deref()
                .expect("recognized slot"),
        )?;
        let blocks = (capacity as u32).div_ceil(64).min(64) as i32;
        let partial = crate::mlx::metal::Kernel {
            name: c"nxrt_host_kv_attention_partials",
            source: include_str!("ops/host_kv_attention_partials.metal"),
            header: "",
            templates: &[
                ("D", width),
                ("GROUP", qh / kvh),
                ("CAP", capacity),
                ("BLOCKS", blocks),
                ("SCALE", scale.to_bits() as i32),
            ],
            shape: &[qh, blocks, width + 2],
            dtype: mlx::mlx_dtype__MLX_FLOAT32,
            grid: [32 * qh, blocks, 1],
            group: [32, 1, 1],
        }
        .run(
            ctx,
            &[
                ("q", q),
                ("k", k),
                ("v", v),
                ("kn", new_k),
                ("vn", new_v),
                ("mask", mask),
                ("slot", slot),
            ],
        )?;
        let output = crate::mlx::metal::Kernel {
            name: c"nxrt_host_kv_attention_merge",
            source: include_str!("ops/host_kv_attention_merge.metal"),
            header: "",
            templates: &[("D", width), ("BLOCKS", blocks)],
            shape: &qshape,
            dtype: mlx::mlx_dtype__MLX_FLOAT32,
            grid: [32 * qh, 1, 1],
            group: [32, 1, 1],
        }
        .run(ctx, &[("partial", partial)])?;
        ctx.bind(&node.outputs[0], output);
        if compact {
            ctx.bind_host_attention_row(&self.key.scatter.outputs[0], new_k);
            ctx.bind_host_attention_row(&self.value.scatter.outputs[0], new_v);
        }
        let visible_rows = if ctx.profiling_host_alias_materialization() {
            let mask_i32 = ctx.astype(mask, mlx::mlx_dtype__MLX_INT32)?;
            let count = ctx.emit(|result, stream| unsafe {
                mlx::mlx_sum_axis(result, mask_i32, 3, false, stream)
            })?;
            Some(
                u64::try_from(ctx.read_scalar_i64(count)?)
                    .map_err(|_| "MLX Host attention visible-row count is negative")?,
            )
        } else {
            None
        };
        crate::trace::tracer().record_host_attention_overlay(
            &node.outputs[0].name,
            (qh as u64) * (blocks as u64) * (width as u64 + 2) * 4,
            visible_rows.map(|rows| rows * qh as u64 * width as u64 * 4),
        );
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{OutRef, TensorRef};
    use crate::registry::CompileShapeSafety;

    const F16: ort::ONNXTensorElementDataType =
        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    const F32: ort::ONNXTensorElementDataType =
        ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;

    fn input(name: &str, source: Src) -> TensorRef {
        let mut result = TensorRef::absent();
        result.name = name.into();
        result.source = source;
        result
    }

    fn output(name: &str, external: bool, dtype: ort::ONNXTensorElementDataType) -> OutRef {
        OutRef {
            name: name.into(),
            external,
            ctx_index: 0,
            otype: dtype,
        }
    }

    fn node(id: usize, op: &str, inputs: Vec<TensorRef>, output: OutRef) -> NodeDesc {
        let mut node = NodeDesc::new(
            op.to_string(),
            String::new(),
            29,
            CompileShapeSafety::Shapeless,
        );
        node.node_id = id;
        node.inputs = inputs;
        node.outputs = vec![output];
        node
    }

    fn fixture() -> Vec<NodeDesc> {
        let scatter = |id, past, update, result| {
            let mut node = node(
                id,
                "ScatterElements",
                vec![
                    input(past, Src::CtxInput),
                    input("indices", Src::Intermediate),
                    input(update, Src::CtxInput),
                ],
                output(result, true, F16),
            );
            node.scatter_slot = Some(Box::new(input("slot", Src::CtxInput)));
            node.ints.insert("axis".into(), 2);
            node
        };
        vec![
            scatter(0, "past_key", "new_key", "present_key"),
            scatter(1, "past_value", "new_value", "present_value"),
            node(
                2,
                "Cast",
                vec![input("present_key", Src::Intermediate)],
                output("key", false, F32),
            ),
            node(
                3,
                "Cast",
                vec![input("present_value", Src::Intermediate)],
                output("value", false, F32),
            ),
            node(
                4,
                "Attention",
                vec![
                    input("q", Src::CtxInput),
                    input("key", Src::Intermediate),
                    input("value", Src::Intermediate),
                    input("mask", Src::CtxInput),
                ],
                output("score", true, F32),
            ),
        ]
    }

    #[test]
    fn grouped_overlay_respects_mask_and_live_slot_on_metal() {
        use crate::host_alias::Interval;
        use crate::mlx::{Array, Stream, VectorArray};

        let mut nodes = fixture();
        nodes[1].inputs[0].ctx_index = 1;
        let regions = Regions::recognize(&nodes);
        let stream = Stream::new_default_gpu();
        let mut plan = crate::engine::Plan::new(Vec::new());
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        ctx.registered_host_aliases.extend([0, 1]);
        let mut bind_floats = |name, shape: &[i32], data: &[f32], dtype| {
            let value = Array::from_data(data.as_ptr().cast(), shape, mlx::mlx_dtype__MLX_FLOAT32);
            let raw = ctx.keep(value);
            let raw = ctx.astype(raw, dtype).unwrap();
            ctx.bind(&output(name, false, F32), raw);
        };
        bind_floats("q", &[1, 2, 1, 32], &[0.; 64], mlx::mlx_dtype__MLX_FLOAT32);
        bind_floats(
            "past_key",
            &[1, 1, 4, 32],
            &[0.; 128],
            mlx::mlx_dtype__MLX_FLOAT16,
        );
        let value: Vec<_> = (1..=4).flat_map(|row| [row as f32; 32]).collect();
        bind_floats(
            "past_value",
            &[1, 1, 4, 32],
            &value,
            mlx::mlx_dtype__MLX_FLOAT16,
        );
        bind_floats(
            "new_key",
            &[1, 1, 1, 32],
            &[0.; 32],
            mlx::mlx_dtype__MLX_FLOAT16,
        );
        bind_floats(
            "new_value",
            &[1, 1, 1, 32],
            &[10.; 32],
            mlx::mlx_dtype__MLX_FLOAT16,
        );
        let indices = ctx.from_host_i64(&[1; 32], &[1, 1, 1, 32]);
        ctx.bind(&output("indices", false, F32), indices);

        for (row, mask, expected) in [
            (1, [1_u8, 1, 0, 0], 5.5),
            (2, [1, 1, 0, 0], 1.5),
            (3, [0, 0, 0, 0], 0.0),
        ] {
            let row_value = ctx.scalar_i32(row);
            ctx.bind(&output("slot", false, F32), row_value);
            let storage = Array::from_data(
                mask.as_ptr().cast(),
                &[1, 1, 1, 4],
                mlx::mlx_dtype__MLX_BOOL,
            );
            let mask = ctx.keep(storage);
            ctx.bind(&output("mask", false, F32), mask);
            for (index, name) in ["present_key", "present_value"].into_iter().enumerate() {
                ctx.host_alias_publication.outputs.insert(
                    name.into(),
                    Interval {
                        shape: vec![1, 1, 4, 32],
                        row: row as usize,
                        destination: index + 1,
                    },
                );
            }
            assert!(regions.translate(&nodes[4], &mut ctx).unwrap());
            let mut roots = VectorArray::new();
            roots.append(ctx.env_get("score").unwrap());
            crate::mlx::eval(&roots).unwrap();
            let result = roots.get(0);
            let data = unsafe { std::slice::from_raw_parts(result.data_bytes().cast::<f32>(), 64) };
            assert_eq!(data, &[expected; 64]);
        }
    }

    #[test]
    fn compact_publication_changes_only_the_selected_row_in_each_head() {
        use crate::host_alias::Interval;
        let mut cache: [u16; 16] = [7; 16];
        let row: [u16; 4] = [1, 2, 3, 4];
        let interval = Interval {
            shape: vec![1, 2, 4, 2],
            row: 2,
            destination: cache.as_mut_ptr() as usize,
        };
        let data = crate::mlx::Array::from_data(
            row.as_ptr().cast(),
            &[1, 2, 1, 2],
            mlx::mlx_dtype__MLX_FLOAT16,
        );
        interval
            .publish(&output("present", true, F16), &data, true)
            .unwrap();
        assert_eq!(cache, [7, 7, 7, 7, 1, 2, 7, 7, 7, 7, 7, 7, 3, 4, 7, 7]);
    }

    #[test]
    fn admits_only_the_exclusive_scatter_cast_attention_chain() {
        let mut nodes = fixture();
        let regions = Regions::recognize(&nodes);
        assert_eq!(regions.skipped.len(), 4);
        assert!(regions.attention.contains_key("score"));
        for member in &mut nodes {
            member.node_id = 0;
        }
        let regions = Regions::recognize(&nodes);
        assert_eq!(regions.skipped.len(), 4);
        let unrelated = node(
            0,
            "Swish",
            vec![input("x", Src::CtxInput)],
            output("unrelated", true, F32),
        );
        assert!(!regions.capture_boundary(&unrelated));

        let reader = node(
            5,
            "Identity",
            vec![input("present_key", Src::Intermediate)],
            output("also_key", true, F16),
        );
        nodes.push(reader);
        assert!(Regions::recognize(&nodes).attention.is_empty());
        nodes.pop();

        nodes[2].outputs[0].external = true;
        assert!(Regions::recognize(&nodes).attention.is_empty());
        nodes[2].outputs[0].external = false;

        nodes[1].scatter_slot.as_mut().unwrap().ctx_index = 2;
        assert!(Regions::recognize(&nodes).attention.is_empty());
    }
}
