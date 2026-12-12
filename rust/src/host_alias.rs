//! Bound Host aliases are admitted only through a synchronous publication path.
use std::{collections::HashMap, ffi::CStr, ptr};

use crate::engine::{
    MlxError, NodeDesc, OutRef, Src, TensorRef, ort_status, read_ctx_input_raw, read_ort_tensor_raw,
};
use crate::sys::ort;

pub(crate) struct Binding {
    input: TensorRef,
    output: OutRef,
    slot: TensorRef,
}

impl Binding {
    pub(crate) fn recognize(node: &NodeDesc) -> Option<Self> {
        let [input, _, _] = node.inputs.as_slice() else {
            return None;
        };
        let [output] = node.outputs.as_slice() else {
            return None;
        };
        let slot = node.scatter_slot.as_deref()?;
        (matches!(node.domain.as_str(), "" | "ai.onnx")
            && node.op_type == "ScatterElements"
            && !crate::device::enabled()
            && node.ints.get("axis") == Some(&2)
            && node
                .strings
                .get("reduction")
                .is_none_or(|mode| mode == "none")
            && input.source == Src::CtxInput
            && !input.constant
            && output.external
            && slot.source == Src::CtxInput)
            .then(|| Self {
                input: input.clone(),
                output: output.clone(),
                slot: slot.clone(),
            })
    }

    pub(crate) fn matches(&self, input: &CStr, output: &CStr, slot: &CStr) -> bool {
        self.input.name.as_bytes() == input.to_bytes()
            && self.output.name.as_bytes() == output.to_bytes()
            && self.slot.name.as_bytes() == slot.to_bytes()
    }
}

#[derive(Default)]
pub(crate) struct Publication {
    pub(crate) inputs: Vec<usize>,
    pub(crate) outputs: HashMap<String, Interval>,
    pub(crate) isolated_reads: HashMap<String, Interval>,
}

pub(crate) struct Interval {
    pub(crate) shape: Vec<i64>,
    pub(crate) row: usize,
    pub(crate) destination: usize,
}

impl Interval {
    pub(crate) fn publish(
        &self,
        output: &OutRef,
        array: &crate::mlx::Array,
        row_only: bool,
    ) -> Result<(), MlxError> {
        let mut source_shape = self.shape.clone();
        if row_only {
            source_shape[2] = 1;
        }
        if array.shape() != source_shape
            || array.dtype() != crate::engine::mlx_dtype_from_onnx(output.otype)
        {
            return Err(format!(
                "MLX Host alias output '{}' changed shape or dtype",
                output.name
            ));
        }
        let [_, heads, capacity, width] = self.shape.as_slice() else {
            return Err("MLX Host alias requires a rank-4 cache".into());
        };
        let head_count = *heads as usize;
        let capacity = *capacity as usize;
        let run = (*width as usize)
            .checked_mul(array.itemsize())
            .ok_or("MLX Host alias row byte extent overflow")?;
        let cache_size = head_count
            .checked_mul(capacity)
            .and_then(|x| x.checked_mul(run))
            .ok_or("MLX Host alias destination extent overflow")?;
        let source_size = if row_only {
            head_count * run
        } else {
            cache_size
        };
        let source = array.data_bytes();
        if source.is_null() || array.size().checked_mul(array.itemsize()) != Some(source_size) {
            return Err("MLX Host alias output does not have the expected dense backing".into());
        }
        let started = std::time::Instant::now();
        for head in 0..head_count {
            let offset = (head * capacity + self.row) * run;
            // SAFETY: preflight proved exact external alias, row bounds and
            // shape. The eager boundary evaluated these independent roots
            // synchronously and no asynchronous writer owns the Host output.
            unsafe {
                ptr::copy(
                    source.add(if row_only { head * run } else { offset }),
                    (self.destination as *mut u8).add(offset),
                    run,
                )
            };
        }
        crate::trace::tracer().record_copyout(
            Some(&output.name),
            true,
            (head_count * run) as u64,
            started.elapsed(),
        );
        Ok(())
    }
}

/// Discover actual aliases before choosing an execution strategy. The copied
/// input remains independent from the committed Host buffer throughout MLX
/// evaluation, including every fallback and failed device synchronization.
pub(crate) fn preflight(
    api: *const ort::OrtApi,
    context: *mut ort::OrtKernelContext,
    bindings: &[Binding],
    match_isolated_attention: bool,
) -> Result<Publication, MlxError> {
    let mut publication = Publication::default();
    let ort = unsafe { &*api };
    for binding in bindings {
        let (past, shape, dtype) = read_ctx_input_raw(api, context, binding.input.ctx_index)?;
        let mut value = ptr::null_mut();
        ort_status(
            ort,
            unsafe {
                ort.KernelContext_GetOutput.unwrap()(
                    context,
                    binding.output.ctx_index,
                    shape.as_ptr(),
                    shape.len(),
                    &mut value,
                )
            },
            "inspect Host cache output binding",
        )?;
        if value.is_null() {
            continue;
        }
        let (output, output_shape, output_dtype) = read_ort_tensor_raw(ort, value)?;
        let aliases = output == past;
        if !aliases && !match_isolated_attention {
            continue;
        }
        let checked = (|| {
            let [1, heads, capacity, width] = shape.as_slice() else {
                return Err("MLX Host alias requires a single-batch rank-4 cache".into());
            };
            if *heads <= 0 || *capacity <= 0 || *width <= 0 || dtype != binding.output.otype {
                return Err("MLX Host alias requires positive geometry and matching dtype".into());
            }
            if output_shape != shape || output_dtype != dtype {
                return Err(
                    "MLX Host alias output does not match the cache shape and dtype".into(),
                );
            }
            let (data, slot_shape, dtype) =
                read_ctx_input_raw(api, context, binding.slot.ctx_index)?;
            if !matches!(slot_shape.as_slice(), [] | [1] | [1, 1])
                || dtype != ort::ONNXTensorElementDataType_ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
            {
                return Err("MLX Host alias requires one INT64 cache position".into());
            }
            let slot = unsafe { data.cast::<i64>().read_unaligned() };
            if !(0..*capacity).contains(&slot) {
                return Err(format!(
                    "MLX Host alias position {slot} exceeds cache capacity {capacity}"
                ));
            }
            Ok(slot as usize)
        })();
        if !aliases {
            if let Ok(row) = checked {
                publication.isolated_reads.insert(
                    binding.output.name.clone(),
                    Interval {
                        row,
                        shape,
                        destination: past as usize,
                    },
                );
            }
            continue;
        }
        let row = checked?;
        publication.inputs.push(binding.input.ctx_index);
        let interval = Interval {
            row,
            shape,
            destination: past as usize,
        };
        if publication
            .outputs
            .insert(binding.output.name.clone(), interval)
            .is_some()
        {
            return Err("MLX Host alias output is declared by more than one writer".into());
        }
    }
    Ok(publication)
}
