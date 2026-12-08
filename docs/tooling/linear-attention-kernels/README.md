# Linear-attention kernels (fla-core, causal-conv1d)

> **0.5.0 candidate (unpublished):** `causal-conv1d` `1.7.0+cu130torch2.14`, built with
> `tools/kernel-wheels/causal-conv1d/build.sh` in the v0.35 image (wheel sha256
> `d887d4a450147d3c46540006d28840d970631c924683df4222fb40c25e2d5beb`). Replace the torch
> 2.13 rows below on publication.

Qwen3.5 mixes ordinary attention layers with Gated DeltaNet layers, a form of
linear attention: each such layer runs a short causal depthwise convolution
over its query/key/value projections and then a gated "delta rule" recurrence.
Transformers 5.14.1 (`models/qwen3_5/modeling_qwen3_5.py`) runs those layers
on its fast path only when both of these import:

- `fla` from **fla-core** (the kernel half of flash-linear-attention):
  `fla.ops.gated_delta_rule.chunk_gated_delta_rule`,
  `fused_recurrent_gated_delta_rule` and `fla.modules.FusedRMSNormGated`.
  They are Triton kernels, so the wheel is pure Python.
- `causal_conv1d` from **causal-conv1d**: `causal_conv1d_fn` and
  `causal_conv1d_update`. It is a compiled CUDA extension.

Otherwise the model logs "The fast path is not available because one of the
required library is not installed. Falling back to torch implementation" and
runs a Python loop over 64-token chunks. vLLM ships its own copy of the fla
kernels, so it was never affected; before this change the HF trainer and the
vLLM sampler ran different Gated DeltaNet implementations.

## Selection

| Package | Version | Source | Artifact SHA-256 |
| --- | --- | --- | --- |
| fla-core | 0.5.2 | PyPI (`fla_core-0.5.2-py3-none-any.whl`) | `5e830c85bad3d0d34677f98ac7074d08687a3756f0f0499d95ceb96eb6920761` |
| causal-conv1d | 1.7.0+cu130torch2.14 | CarbonTeq rebuild of upstream `v1.7.0` (`cd81f0413cad2fc1e6f17e785ac39f59aae690cd`) for torch 2.14, `carbonteq-dev` | `d887d4a450147d3c46540006d28840d970631c924683df4222fb40c25e2d5beb` |

fla-core needs only `einops` (plus the image's torch and Triton 3.7.1). The
`flash-linear-attention` distribution adds `fla.layers`/`fla.models` and a
Transformers dependency that Posttrain does not use, so only fla-core is
selected. `posttrain-train[trl]` depends on `fla-core>=0.5.2,<0.6`, and
`profiles/supervised.txt` pins it, so the `supervised` and
`online-rl-trl-py312` kind images carry it. The veRL kind installs it in its
isolated `/opt/posttrain-verl` backend (`verl-py313/release/pyproject.toml`,
`uv.lock`, `backend-constraints.txt`, digests in `verl-py313/profile.toml`),
where the HF FSDP actor runs, and the transform kind installs it for
llm-compressor calibration (`tools/quantization/pyproject.toml` and `uv.lock`,
`profiles/transform.txt`, `locks/transform.lock.txt`). Every one of these
images' smoke stages imports `fla.modules` and `fla.ops.gated_delta_rule`.

causal-conv1d publishes source only on PyPI, and its GitHub release has no
wheel for PyTorch 2.13 (the newest is 2.10). The extension uses the PyTorch
C++ API, so it must be built against the exact PyTorch it runs with.

## Building causal-conv1d

`tools/kernel-wheels/causal-conv1d/build.sh WORK_DIR` clones the pinned tag,
checks the commit, and builds inside the published
`posttrain-kind-online-rl-trl-py312` kind image (digest pinned in the script),
not in a host environment. That image supplies CPython 3.13.12, torch
2.13.0+cu130 (C++11 ABI), the pip CUDA 13.0.88 toolkit (`nvcc`, headers,
`libcudart`) and GCC 12; the script makes a conventional `CUDA_HOME` view over
the pip toolkit and installs only `wheel==0.45.1` (hash-pinned) into a
throwaway directory. It sets `CAUSAL_CONV1D_FORCE_BUILD=TRUE` (never download
an upstream binary), `CAUSAL_CONV1D_LOCAL_VERSION=cu130torch2.13`,
`SOURCE_DATE_EPOCH` from the commit, and `MAX_JOBS=4`.

Upstream `setup.py` hard-codes `-gencode` flags for sm75, 80, 87, 90, 100, 103,
110, 120 and 121 with CUDA 13, which makes PyTorch ignore
`TORCH_CUDA_ARCH_LIST`. The script adds native sm86 (RTX 30-series, including
the local RTX 3070 Ti) and sm89 (Ada) through nvcc's `NVCC_APPEND_FLAGS`
without patching the source. The workstation's RTX PRO 6000 Blackwell uses the
sm120 code. A build takes about 8 minutes with 12 CPUs and yields a 250 MB
wheel (the `.so` is 315 MB).

The build is hermetic but not bit-for-bit reproducible: nvcc embeds
per-process `tmpxft_<pid>` identifiers, so a second build from the same inputs
produced a same-size wheel with a different hash
(`b1a7c3ad585618177f7d1bc7c6ee74a95ef2bd0d481e979a0820de5b74d22e0f`). The
retained wheel above is the identity; rebuilding does not reproduce its hash.

## Publication

causal-conv1d follows the retained-asset route in
[forks.md](../forks.md): the wheel is attached to an immutable GitHub Release
of `carbonteq-ai/causal-conv1d` (a mirror of upstream with a
`CARBONTEQ_FORK.md` stating that there is no source delta, only this rebuild),
then `.github/workflows/publish-causal-conv1d-internal.yml` downloads those
exact bytes on the `lan-release` runner, checks the hash and uploads them to
`https://pypi.lan/carbonteq/dev/`. The runner holds the index credentials
(`UV_PUBLISH_USERNAME`/`UV_PUBLISH_PASSWORD`); forks and workstations do not.

Status for 0.5.0: the torch 2.14 rebuild is published as the release
[`carbonteq-v1.7.0+cu130torch2.14`](https://github.com/carbonteq-ai/causal-conv1d/releases/tag/carbonteq-v1.7.0%2Bcu130torch2.14)
(ledger commit `d44a4a845fdfb88b582909c08e2f0dc899ed8fc0`; wheel
`causal_conv1d-1.7.0+cu130torch2.14-cp313-cp313-linux_x86_64.whl`, SHA-256
`d887d4a450147d3c46540006d28840d970631c924683df4222fb40c25e2d5beb`), served by `carbonteq/dev` at
`https://pypi.lan/carbonteq/dev/+f/d88/7d4a450147d3c/causal_conv1d-1.7.0+cu130torch2.14-cp313-cp313-linux_x86_64.whl`.
It was built on the workstation with `CAUSAL_CONV1D_LOCAL_VERSION=cu130torch2.14` against torch 2.14.0+cu130 from the
same unmodified upstream source. The `trl` extra, `profiles/supervised.txt`, `profiles/transform.txt`, the quantization
tool, `release/forks.toml` and the CI mirror select it. The veRL backend environment stays on torch 2.13 and keeps the
`1.7.0+cu130torch2.13` wheel described below.

The torch 2.13 build (the selection before 0.5.0) follows.

Status: **published to `carbonteq/dev` and locked.** The fork is
<https://github.com/carbonteq-ai/causal-conv1d> (ledger commit
`b7bec200ce1391f69fac132bf7f8ae007446d46d` on top of the unmodified base);
the pre-release
[`carbonteq-v1.7.0+cu130torch2.13`](https://github.com/carbonteq-ai/causal-conv1d/releases/tag/carbonteq-v1.7.0%2Bcu130torch2.13)
retains the wheel. Posttrain run
<https://github.com/carbonteq-ai/posttrain/actions/runs/36433711245> published
it; the index serves it at
`https://pypi.lan/carbonteq/dev/+f/b69/f39142ac88cac/causal_conv1d-1.7.0+cu130torch2.13-cp313-cp313-linux_x86_64.whl`
with the same SHA-256.

`tools/kernel-wheels/causal-conv1d/adopt.py` then added it wherever fla-core
is: the `trl` extra (index source `carbonteq-dev`), the veRL backend project
(same, plus `system-certs = true` so uv trusts pypi.lan's CA), the quantization
tool (an immutable direct reference to the index file, because
`transform.lock.txt` is exported without index URLs, as for
carbonteq-trackio), `profiles/supervised.txt` and `profiles/transform.txt`,
and every smoke import; it regenerated all derived locks and digests. It
refuses to run unless the index serves the retained bytes and is safe to
re-run.

Promotion to `carbonteq/stable` is a wheel-only fork release: there is no
source distribution, because the retained platform wheel is the identity and
a rebuild does not reproduce its hash. `release/forks.toml` lists
`causal-conv1d` (scope `direct-package`, tag `carbonteq-v1.7.0+cu130torch2.13`,
fork commit `b7bec200`), and `[tool.posttrain.causal-conv1d]` in
`packages/train/pyproject.toml` records the wheel filename and SHA-256 with no
`sdist-sha256`. `posttrain-release fork-ledger` rejects an sdist for it and
checks that the train extra selects that exact version;
`posttrain-release fork-index-check` (run by the final release workflow against
`carbonteq/stable`) then requires exactly that wheel. Promote it with
`promote-retained-fork-candidate.yml`, `fork: causal-conv1d`, the tag, the
wheel SHA-256 and an empty `sdist_sha256`; the workflow refuses an sdist hash
for a wheel-only fork, verifies the development bytes, transfers them
server-side, and proves stable readback with `uv pip install --no-deps` (the
import needs the image's CUDA PyTorch).

## Qualification evidence

Local RTX 3070 Ti (sm86), Qwen/Qwen3.5-0.8B at revision
`2fc06364715b967f1860aea9cf38778875588b17`. "Before" is the published
`posttrain-kind-online-rl-trl-py312@sha256:3a578d8b…`; "after" is the kind
image built from this change's locks plus the causal-conv1d wheel.

- Kernel checks against the Transformers torch reference, sequence 2,048,
  16 heads: chunked gated delta rule forward/backward relative error 5.6e-3
  (bf16), 7e-4 (fp16), 1.5e-3 (fp32); causal-conv1d forward/backward 3e-3
  (bf16), 4e-4 (fp16), 5e-8 (fp32); all gradients finite.
- The "fast path is not available" warning is gone and
  `is_fast_path_available` is true.
- LoRA actor step (rank 16, all linear layers, gradient checkpointing, chunked
  fp32 log-probs), median of five:

  | Tokens | bf16 before | bf16 after | fp16 before | fp16 after |
  | --- | --- | --- | --- | --- |
  | 2,048 | 2.09 s | 0.68 s | 2.02 s, NaN grads | 0.70 s |
  | 3,072 | 3.38 s | 1.00 s | 3.37 s, NaN grads | 1.04 s |
  | 4,096 | 5.00 s | 1.37 s | 4.83 s, NaN grads | 1.41 s |

  The locally built kind image with fla-core alone (the state the committed
  locks produce until causal-conv1d is published) takes 0.74 s, 1.08 s and
  1.47 s in bf16 (0.74/1.10/1.49 s in fp16, finite gradients): fla-core gives
  most of the gain and fixes fp16, while causal-conv1d removes the remaining
  7%. Transformers still prints the "fast path is not available" warning in
  that state because its check requires both packages.
  Peak memory is unchanged (3.0-3.1 GiB). With the torch fallback in fp16
  every step produced non-finite LoRA gradients; the first non-finite gradient
  appears inside layer 14's Gated DeltaNet backward.
- Per-token |log p(vLLM) - log p(HF)| on the retained 64-prompt set (48 GSM8K,
  16 AutomationBench transcripts; fp32 softmax on the trainer side) does not
  change: vLLM bf16 vs HF bf16 mean 0.0137 → 0.0134 (p99 0.124 both); vLLM
  fp16 vs HF fp16 mean 0.0019 → 0.0020 (p99 0.015 → 0.016). The sampler/trainer
  gap is bf16 rounding, not the Gated DeltaNet implementation.
- vLLM is unaffected: re-sampling the same 64 prompts with the same seeds in
  the new image gave identical completions and identical log-probs.

The scripts and raw results are recorded in
[the plan](../../plan/qwen35-fast-gdn-kernels.md).

- veRL and transform kinds, built locally from their new locks plus the
  causal-conv1d wheel, Qwen3.5-0.8B forward+backward on 2,048 tokens (decoder
  parameters trained, tied embedding frozen, loss on the last 256 tokens,
  gradient checkpointing): the warning is gone, `is_fast_path_available` is
  true, gradients are finite in bf16 and fp16, and a step takes 0.38 s against
  1.72 s (veRL backend Python) and 1.70 s (transform) in the published images.
  The veRL release gate (`release_gate.py --release --source-checkout
  <clean carbonteq-verl at 18338a0e> --verify-remote`, which runs the real
  Bake smoke) passes.

## Remaining gates

Build and publish the job-kind images from the release branch and regenerate
`published.toml` there; dispatch the causal-conv1d promotion to
`carbonteq/stable` (described above) before final release publication. Eval and
serve images run Qwen3.5 only through vLLM, which vendors its own copy of the
kernels.
