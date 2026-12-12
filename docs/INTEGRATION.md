# Integration and decoder tuning

For the Python install and basic session example, see the [README](../README.md).

## ONNX Runtime compatibility

Package versions follow `0.<ORT_API_VERSION>.<patch>`. The minor version identifies
the target C ABI, not the ONNX model opset.

| Package series | Minimum ONNX Runtime | Target `ORT_API_VERSION` |
|---|---|---|
| `0.31.x` | 1.31 | 31 |
| `0.29.x` (earlier releases) | 1.29 | 29 |

Version `0.31.0` targets the C ABI from
[ONNX Runtime 1.31.0](https://github.com/microsoft/onnxruntime/releases/tag/v1.31.0).
CI and release builds use 1.31 headers and runtime. Registration rejects runtimes
that cannot provide API 31. Newer runtimes must retain that API and expose the
plugin registration interface.

## Python helpers

`onnxruntime_ep_mlx` exposes `library_path()`, `ep_name()`, `version()`, and
`append_to_session_options(so)`. The latter requires an ONNX Runtime build with
`SessionOptions.add_provider`; the explicit `providers=[...]` pattern in the
README is preferred.

## C / C++ and other native hosts

Load `libonnxruntime_mlx_ep.dylib` through ORT's plugin-EP API:

1. Register the dylib with `OrtApi::RegisterExecutionProviderLibrary`.
2. Find its `OrtEpDevice` through `OrtApi::GetEpDevices`.
3. Pass the device to `OrtApi::SessionOptionsAppendExecutionProvider_V2`.

The device's `EpDevice_EpName` is `MLXExecutionProvider`. The V2 API takes
devices, not provider-name strings. Python installations can locate the bundled
dylib with `onnxruntime_ep_mlx.library_path()`; for a standalone build, see
[building](BUILDING.md).

For Rust hosts using **onnx-genai**, set `ONNX_GENAI_EP=metal` and
`ONNX_GENAI_METAL_EP_LIB=/abs/path/libonnxruntime_mlx_ep.dylib`.

The private SDK resident-write primitive accepts a completed dense result from
the same-thread MLX Metal producer. It blits into a separate, exclusively owned
Metal buffer, not an ORT device tensor or an MLX `Stored` array. Its receipt
covers that command, allocation generation, and exact byte interval. Hosts
cannot request this path yet: neither endpoint has a public shared ABI or
compiled-partition admission. A future input binding must borrow the dedicated
owner without exposing it through ordinary device array aliases or cached Host
views, and a submission with unproven completion must keep the owner unavailable.

With `completion-test-probe`, the optional `nxrt_mlx_onnx_interval_set_fixture_v1`
table lets a Native test pass a real compiled ONNX device output to the
primitive without a Host copy. The float32 BNSH fixture derives a dense
interval per batch/head for a partial sequence append. One Metal command
contains the entire ordered list, and a subsequent invocation can borrow only
that exact committed set as one strided, non-donatable Metal view. The lease
pins the owner and excludes writers through the lifetime of the imported MLX
storage. A pending or unproven receipt cannot mint leases; a bounding union
or a subset does not match. Only the final consumer output is read to Host as
a test oracle. The table is absent from ordinary builds and does not advertise
graph admission.

The separate `nxrt_mlx_onnx_resident_append_fixture_v1` table takes two
completed update-only outputs. It preflights both dedicated owners and
interval lists before enqueuing one command. The receipt covers both
allocation generations and exact write sets. Neither owner can mint a read
lease while the command is pending. If completion is unproven, both owners
and both sources remain pinned and the owners cannot be reused.

Build with `--features resident-kv` and set `NXRT_RESOURCE_INCLUDE_DIR` to
the Native SDK headers to export `nxrt_get_resident_kv_api(2)`. The optional
profile binds exact compiled producer and reader ports to dedicated FP16
BNSH storage, separate from ordinary MLX device arrays. The pair only
advances the cursor after a successful wait on the Metal command that
writes both interval sets. Leases expose only the full committed prefix,
at the physical per-head stride, and make its backing non-donatable.

For this profile MLX declares Host authority only for the default
unified-memory Metal device used to allocate both shared buffers. Native
must reserve their full dense FP16 lengths before opening them. A discrete
or absent device declines; ordinary MLX dispatch is not affected.

The registered reader proof accepts an exact four-node ONNX Attention v25
graph: out-of-place K, V, and visibility Casts feed a single Y output with
no past/present or diagnostics. Ordinary Attention registration and
cross-run cache guards are unchanged. This profile still materializes
the full-prefix FP32 Casts. `completion-test-probe` independently exposes
test-only loss injection and a cold runtime-prefix reader diagnostic.
The diagnostic recognizes three private zero-start Slices with a shared
runtime end feeding the three Casts. It leaves ordinary semantic inventory
and the resident lease ABI unchanged. It has been exercised with one
Host-bound Metal kernel, not with full-capacity resident leases.

## Large-decoder partition metadata

The EP infers residual layer boundaries from graph topology for decoders of
about 24 layers or larger. Exporters can make the boundaries explicit with the
ONNX custom metadata key `onnxruntime_ep_mlx.layer_boundary_outputs`. Its value
is a JSON array of residual output tensor names, one per transformer layer:

```python
import json
import onnx

model = onnx.load("decoder/model.onnx", load_external_data=False)
entry = model.metadata_props.add()
entry.key = "onnxruntime_ep_mlx.layer_boundary_outputs"
entry.value = json.dumps(["layer.0.output", "layer.1.output", "layer.2.output"])
onnx.save(model, "decoder/model.onnx")
```

Metadata takes precedence over inference and does not rely on node names.
The EP chooses groups of 4-8 layers, targeting about seven partitions.
Override the group size with `ONNXRUNTIME_EP_MLX_LAYER_PARTITIONS=<layers>`;
use `0` or `off` to disable partitioning.

For fully claimed decoders with at least eight singleton-padded
`GroupQueryAttention` nodes and no other eager boundaries, the EP also compares
normal and all-eager convex grouping. If the normal graph has at least 64
fragments and eager grouping reduces that count by at least fourfold, it
chooses eager grouping before the layer cuts. FP64, mixed vision/quantized,
packed-SSM and specialized Q8 Whisper graphs are excluded.

Shared-buffer `GroupQueryAttention` caches (`past_present_share_buffer`, as
GenAI uses with `max_length`) attend over only the valid prefix of each
fixed-capacity K/V buffer and write back only new rows, so decode cost follows
the live context rather than the buffer capacity. Because MLX reuses a cached
buffer only within two pages of a request, compiled decode clears the
process-wide MLX buffer cache each time the prefix grows by 32 KiB per K/V
buffer, releasing stranded smaller transients. A page-aligned buffer seen at
the same address on consecutive decode tokens is registered with Metal once and
sliced per token. Each run first drops registrations whose pages no longer back
their address, so a freed cache stays pinned only until the session's next run
or release. Set `ONNXRUNTIME_EP_MLX_NO_KV_PREFIX=1` to pass full-capacity buffers.
On GPU, compiled single-token decode (head size a multiple of 32 up to 256)
attends over the past view and the new row with an EP-local Metal kernel
(`rust/src/decode_attention.cpp`, FP32 accumulation) instead of concatenating
the prefix each token; set `ONNXRUNTIME_EP_MLX_NO_DECODE_ATTENTION=1` to use
concatenation and MLX SDPA.

## Compilation and precision

When nxrt admits a scoped Metal arena of at least 2 GiB, MLX uses command
buffers targeting up to 256 operations and 256 MiB of referenced buffers.
Smaller arenas use the device defaults. Explicit MLX command-buffer limits
continue to override the corresponding value.

Supported ONNX regions become MLX graphs with reusable compiled closures;
unsupported regions remain on ORT CPU. Dynamic shapes use shape-keyed
compilation where required. Eligible autoregressive decode uses shapeless
capture so growing KV length does not retrace. See
[compiled capture](COMPILED_CAPTURE.md) for eligibility and invariants, and the
[operator guide](OP_ARCHITECTURE.md) for control-flow restrictions.

The `resident-kv,completion-test-probe` build also supports a private Native
reader experiment. It seals one eager Attention v25 plan with separate FP16
K/V, FP32 query and result, and a Uint8-to-Bool visibility cut. The pair's
committed cursor supplies the three Slice ends. The callback imports only
committed views of the original buffers. It replaces the private K/V Casts
with register-local widening in a single strided Metal attention primitive;
the primitive binds the exact FP16 views, does not request contiguous inputs,
and accumulates in FP32 with the audited scale and grouped head mapping.
Canonical Uint8 visibility has Bool semantics, including all-masked zero.
The callback returns private bytes only after joining its GPU stream and borrows an
otherwise empty Native context for the funded Step arena. A lost receipt
quarantines the views and allocator loans rather than publishing output.
On the sealed direct profile, only completed new FP16 K/V rows are checked for
nonfinite values before either write; this catches FP32 Cast overflow and
proves finite history from an empty pair without scanning prior rows. Each
FP32 query is checked against a worst-case dot/scale overflow bound. The eager
control and the unguarded direct primitive differed for visible minus-infinite
scores, including when V was nonfinite. This gate does not change v2, ordinary
plugin admission, or decoder scheduling.

The test-only seal uses the ordinary FP32 Attention precision rule: omitted
or explicit FP32 softmax precision is eligible for the FP32 profile; explicit
FP16 or BF16 is not. A geometry-matched synthetic Qwen4 control compares
short committed prefixes against eager full-capacity Scatter/Cast/Attention
with a Bool mask, including sparse and all-false visibility. It does not load
the model or exercise the full 4096-step horizon.

The isolated Device replay also attests the exact Native opset-29 stage-zero
reader. It resolves the original import through the embedded ONNX schema
registry and requires Attention-25 with unbounded window defaults, the
scale-only operator, and the same one-row geometry. The Host probe and
ordinary semantic-state audit do not gain this admission.

Eligible BF16 INT4/INT8 prefill matmuls (block size 32/64/128, at least 32 rows)
use stock MLX's FP16 compute path by default. Set
`ONNXRUNTIME_EP_MLX_BF16_QMM_FP16=0` to disable it.

Eligible constant `MatMulNBits` blocks of size 256 or larger use native MLX
dequantization followed by dense matmul; on GPU, up to eight activation rows
instead use an exact compressed GEMV that never materializes the weight. Set
`ONNXRUNTIME_EP_MLX_NO_EXACT_QGEMV=1` to force the dense matmul, or
`ONNXRUNTIME_EP_MLX_NO_LARGE_BLOCK_DEQUANT=1` to compare the original path;
eligibility and precision guards are described in the
[operator guide](OP_ARCHITECTURE.md#31-quantized-matmul).

Use [tracing](../examples/traces/README.md) to diagnose fallback, fragmentation,
and compilation. Outputs are not bit-identical to ORT CPU; validate accuracy
and latency for your model, including long generations.
