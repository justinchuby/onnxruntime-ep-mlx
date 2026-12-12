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

The internal retained-tail Metal primitive is separate from single-token
decode. It takes strided FP16 history and candidate K/V, FP32 queries, and a
boolean visibility mask. It applies the mask and causal bounds before loading
K/V, returns zero for fully masked rows, and produces only the FP32 attention
output. It does not construct an updated KV buffer or cast the full history.
The compiled plan distinguishes paired `ScatterElements` writers whose indices
broadcast the same draft position input across every BNSH head and channel
from ordinary single-row hints. The proof does not identify their attention
consumers or change execution: both variants retain the existing full-output
and single-row alias paths. The EP does not advertise
`nxrt_query_host_kv_tail_v1`; the production path has not qualified the
attention consumers, compact output bindings, or Host-access completion.

`cargo test --locked --release --features compact-tail-test-probe --lib host_tail_probe`
exercises a private Compute fixture on Metal. It admits only a whole kernel
partition with two exclusive FP32 casts feeding a single masked Attention.
The fixture provides bound-output extents, checks the exact requested output
shapes, and compares compact execution with the normal full-output path.
The private prototype copies the retained prefix into provider-owned staging.
Separately, build with `--features retained-kv-tail` against the nxrt input
backing SDK and set `NXRT_MLX_CANONICAL_RETAINED_TAIL=1` to opt into
`nxrt_query_host_retained_kv_tail_v1` on a narrower compiled Host partition.
This feature alone exports no probe entry points and ignores fault injection
settings. The Q/K/V and ordinary result row extents must follow
the same draft symbol as positions. The boolean mask must compare a compile-owned
enumeration of key slots with those positions, not consume caller mask values.
Compute checks the exact geometry and contiguous positions before evaluation,
retains the original registered K/V without copying, and stages results before
publication. The clean opt-in image uses the same complete-body proof for
semantic-state inventory: Attention has no implicit past or provider-owned
state on the eager and retained routes. Only certified partitions in this clean
opt-in run without specialized capture; other plans keep the ordinary
conservative inventory. This does not
advertise batch prefix equivalence, change the legacy Host tail query, or
enable the route in the default build.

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
