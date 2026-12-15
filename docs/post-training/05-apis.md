# 05 · APIs


> **Frozen baseline (2026-07-21).** Product authority: [post-training README](./README.md). Prefer implementation-plan / code changes over redesigning this doc unless explicitly unfrozen.

Target **public surface** of the framework: how developers name selections,
resolve them from a catalog, invoke job kinds, and read evidence.

Derived from [01](./01-workflow.md)–[04](./04-framework.md). Existing code is
**not** the contract. Implementation converges here.

## Naming stack (normative)

One idea → one noun. Do not invent parallel vocabularies in the API.

| Noun | Meaning | Not |
| --- | --- | --- |
| **Selection** | Concrete value of one primitive family (02) | “Profile”, untyped config blob |
| **CatalogRef** | `{family, id}` pointer into the composed catalog | A second type system per family |
| **Seat** | Named slot a job kind requires (`starting_model`, …) | Free-form kwargs |
| **Job kind** | Stable semantic id (`train.sft`, `serve.benchmark`) | The Python function alone |
| **Job definition** | Versioned implementation of exactly one job kind | Adapter class name as public API |
| **Operation** | Public function that realizes a job kind (`train.sft(…)`) | “Job API” as a separate product layer |
| **Request / Result** | Inputs and evidence for one operation call | Control-plane decisions |
| **Run** | One observed execution of one job definition | Work package |
| **Work package** | Stage-tied bindings + which jobs to run | Python package / catalog package |
| **RunContext** | Operation-facing identity, observer, workspace | Backend handle or Trackio import |
| **JobRuntime** | Resolved definitions, catalog, tracking, and scratch used to execute jobs | A trainer or provider SDK |
| **ProjectExecutionRequest** | Project-scoped inputs used to construct a job runtime | One operation request |
| **ProjectEntry** | Optional hook that adds custom definitions or factories | Required host factory |

```text
CatalogRef  --resolve-->  Selection  --bind seats-->  Work package
                                                        │
                                              for each enabled job
                                                        ▼
                              RunContext + Request  -->  Operation  -->  Result
                                                        │
                                                        ▼
                                                     Observer / Observatory
```

### Selection type names (align with 02)

| Primitive (02) | Public type | Catalog `family` |
| --- | --- | --- |
| Model variant | `ModelVariant` | `model` |
| Dataset selection | `DatasetSelection` | `dataset` |
| Environment binding | `EnvironmentBinding` | `environment` |
| Inference binding | `InferenceBinding` | `inference` |
| Training selection | `SFTSettings` \| `DPOSettings` \| `GRPOSettings` (kind-specific) | `training` |
| Evaluation plan | `EvaluationPlan` | `evaluation` |
| Workload | `Workload` | `workload` |
| Execution target | `ExecutionTarget` | `target` |

Rules:

1. **Selections are values**, not “refs.” A `CatalogRef` resolves *to* a selection.
2. **Training is kind-specific.** There is no shared `TrainingSelection` mega-type
   that also carries `job_kind`. The job kind lives on the run / request; settings
   types live in `posttrain.train`.
3. **Artifact identity** for lineage is the selection’s stable id (plus digest /
   revision). Do not introduce a parallel `ModelRef` type for the same thing.
4. Prefer catalog ids in configs; inline selections are allowed for one-offs and
   must validate as the same types.

## Design stance

### Config-first, dual authoring

Primary developer artifact: **named bindings** (which catalog entries fill which
seats, which jobs run). Author as **YAML + schema** or **typed Python**; both
validate into the same models. Neither is a second platform language.

Jobs return evidence. They do **not** accept / revise / reject descendants.

### Small surface

- seats are explicit and typed
- every run stores the **resolved** selections (`source_layer` included)
- backends stay behind capability packages
- `train` / `eval` / `serve` do not import each other
- tracking readers and Observatory are read-only, except that run notes can be
  added, revised and deleted (a separate note store, never run evidence)

### Internal framework

Reusable across Carbonteq projects. Prefer a first-party module over plugin
hooks. No third-party marketplace SDK.

## API layers

| Layer | Developer touches | Lives in |
| --- | --- | --- |
| Selections | Typed primitive values | `common` (+ settings types in owning package) |
| Catalog | `open` / `resolve` / `list` | `common` + catalog modules |
| Operations | `data.prepare`, `serve.benchmark`, `train.sft`, … | `data`, `serve`, `eval`, `train` |
| Composition | Recipe, work-package bindings | project + thin helpers |
| Standard jobs | Stable seat-to-operation definitions and default runtime | `jobs` |
| RunContext | Identity, observer, workspace | job runtime injects; protocol in `common` |
| Evidence | Query raw runs/artifacts; compute job-aware views | raw contracts in `tracking`; product queries and views in Observatory |

```mermaid
flowchart LR
    Ref["CatalogRef"] --> Cat["Catalog.resolve"]
    Cat --> Sel["Selection"]
    Sel --> WP["Work package bindings"]
    WP --> Op["Operation = job kind"]
    Op --> Ctx["RunContext"]
    Ctx --> Obs["Observer"]
    Op --> Res["Result"]
    Res --> Observatory["Observatory"]
```

## Primary project CLI

The `posttrain` distribution is the primary command for repository and
remote-server workflows. It coordinates the public APIs in this document; it
does not introduce new selection, work, run, artifact, or evidence types.

```text
posttrain init [PATH] --template sft|grpo [--project-id ID] [--no-install]
posttrain version
posttrain doctor
posttrain runtime images list
posttrain runtime images verify [--variant VARIANT]
posttrain runtime images build [--variant VARIANT] [--push]
posttrain runtime images mirror --registry PREFIX [--variant VARIANT]
posttrain project show
posttrain catalog list [--family FAMILY]
posttrain catalog show FAMILY ID
posttrain catalog validate
posttrain dataset materialize DATASET_ID
posttrain dataset verify DATASET_ID
posttrain dataset validate DATASET_ID
posttrain workload materialize WORKLOAD_ID [--output PATH]
posttrain workload verify WORKLOAD_ID
posttrain work-package validate PATH
posttrain work-package run PATH --job JOB_ID
posttrain job plan WORK_PACKAGE --job JOB_ID [--builder local|remote]
posttrain job pack WORK_PACKAGE --job JOB_ID [--builder local|remote]
posttrain job run WORK_PACKAGE --job JOB_ID [--provider local|dstack] [--builder local|remote] [--build-missing] [--resume-from-run RUN_ID] [--checkpoint-step STEP]
posttrain job run WORK_PACKAGE --job JOB_ID [--model-from-run RUN_ID] [--checkpoint-step STEP] [--model-seat SEAT]
posttrain job run WORK_PACKAGE --job JOB_ID [--curriculum-from-run RUN_ID] [--curriculum-checkpoint-step STEP] [--model-from-run RUN_ID ...]
posttrain job diff WORK_PACKAGE --job JOB_ID [--from KEY] [--to KEY]
posttrain run list
posttrain run status RUN_ID
posttrain run wait RUN_ID
posttrain run logs RUN_ID
posttrain run cancel RUN_ID
posttrain run retry-submit RUN_ID
posttrain run reconcile RUN_ID
posttrain run cleanup RUN_ID
posttrain run purge RUN_ID --reason REASON [--note SAFE_NOTE] [--cascade | --orphan [--stale-after-hours H]]
posttrain run show RUN_ID
posttrain run card RUN_ID
posttrain run note add RUN_ID --kind KIND (--body TEXT | --file PATH) [--title TITLE]
posttrain run note edit RUN_ID NOTE_ID --expected-revision N (--body TEXT | --file PATH) [--kind KIND] [--title TITLE]
posttrain run note delete RUN_ID NOTE_ID --expected-revision N
posttrain run note show RUN_ID [--raw]
posttrain run note history RUN_ID NOTE_ID
posttrain query [--measures M[:AGG] ...] [--by DIM ...] [--where DIM=VALUE ...] [--runs RUN_ID ...] [--sql SQL] [--file QUERY] [--format table|csv|json]
posttrain query describe [--runs RUN_ID ...] [--job-kind KIND ...]
posttrain project purge --reason REASON [--note SAFE_NOTE]
posttrain purge show PURGE_ID
posttrain purge apply PURGE_ID --expect-digest SHA256 --yes
posttrain run checkpoint list RUN_ID
posttrain run checkpoint show RUN_ID --step STEP
posttrain run checkpoint verify RUN_ID --step STEP
posttrain run checkpoint diff RUN_ID --from-step STEP --to-step STEP
posttrain observatory up [--port PORT]
```

`job plan --explain` adds effective model, job-type, and algorithm settings,
their origins, compatibility findings, hardware advice, and checks deferred to
the selected runtime. It performs no model download, image build, provider
contact, or run creation. The existing global `--json` surface returns the same
stable report.

Exact hardware profiles declare a scheduler-facing `accelerator_model` in
addition to accelerator count, usable memory, architecture, and qualified
capabilities. Provider placement names must resolve to that model; generic
memory-only targets omit it and cannot authorize model-specific defaults.

`job run --skip-preflight` skips only additional bounded readiness probes that
may inspect cached metadata or an already-running endpoint. It never skips
schema validation, known cross-seat incompatibilities, immutable source/image
integrity, security policy, or selected-runtime validation. The run receipt
records skipped probes. This option is independent of deferred qualification
and does not change job meaning.

Project and catalog commands load the same `ProjectLayout`, `CatalogRef`, and
composed `Catalog` values used by Python callers. Work-package commands validate
all seats and catalog references before opening a run or invoking an operation.
Commands return zero on success, one for expected project or contract failures,
and two for invalid command syntax. The primary CLI is built with Typer; that is
an implementation detail and does not change the public noun surface. Readable
terminal output is the default; `--json` provides deterministic automation
output.

`job` names a reusable job definition; `run` names one observed execution.
Checkpoint inspection is therefore a read-only subcommand of `run`, scoped to
one concrete source run. It reports exact checkpoint steps and publication
views without creating a new run or changing an alias.

`job run --resume-from-run` is valid only for a compatible training job and
always creates a new run identity. It selects one immutable
`training-checkpoint` view by `--checkpoint-step`; `latest` is allowed as an
interactive selector but is resolved during planning to an exact complete step,
artifact version, and digest. The host injects that recovery artifact as
`recovery_checkpoint`; it must not substitute the source run's model or adapter
view. The trainer restores optimizer, scheduler, RNG, trainer, and adapter or
weight state from that checkpoint before advancing the logical step.

Automatic recovery after an interruptible provider loss is different: it
retains the same canonical run and advances only provider attempt identity. It
is eligible only when the job declares same-run recovery and the provider
reattaches the fenced run workspace. The runtime selects the latest complete,
compatible checkpoint already in that workspace before executing another
training step. Prior progress without a valid checkpoint is a terminal recovery
error, never permission to replay from step zero. If the original workspace is
unavailable, recovery becomes the explicit cross-run artifact flow above.

`job run --model-from-run` selects the immutable model view for the requested
checkpoint step and is valid for any job definition that declares a compatible
model input seat, including train, eval, and serve. A LoRA source supplies only
the adapter view; the consumer resolves the immutable base model separately.
When a job has multiple model seats, `--model-seat` is required unless the job
definition declares one unambiguous default. The resume and model-source modes
are mutually exclusive.

`job run --curriculum-from-run` warm-starts the adaptive curriculum of a new
training run from another run. Without `--curriculum-checkpoint-step` it selects
that run's single final `adaptive-curriculum-state` output; with it, the
controller state saved at that checkpoint step. Every checkpoint publishes a
small `checkpoint-<step>/curriculum` view for this, and runs recorded before
those views fall back to the recovery checkpoint at the step, which holds the
same controller snapshot. The selection is bound as the `curriculum_state`
input; the curriculum then keeps the source's task evidence (reward history,
first evidence, seen tasks, and yield-first statistics) while its decision,
candidate, and step counters start fresh. Time is re-based so the source run's
last active step is step 0 of the new run, which keeps yield-first evidence
ageing continuous. The task inventory, curriculum settings, and group size must
match the source exactly. It may be combined with `--model-from-run` and is
mutually exclusive with `--resume-from-run`, because a resumed run already
restores the curriculum stored in its recovery checkpoint.

The run-scoped inspection commands are bounded and read-only. `checkpoint list`
returns snapshot summaries newest-first without fetching tensor manifests;
`show` fetches the selected small manifest and compatibility descriptor;
`verify` checks provider metadata and, with `--deep`, downloads into temporary
state to recompute file digests; `diff` compares two manifests without loading
weights. Only committed views are selectable, and unsupported provider
integrity checks are reported as `unsupported`, never as verified.

`job` owns immutable planning, packing, and submission. Once a canonical
`run_id` exists, `run` owns provider lifecycle, admission state, retained
evidence reconciliation, and cleanup. This noun split supersedes the earlier
draft spelling of lifecycle commands under `posttrain job`.

`run cleanup` is normally scheduled after terminal evidence reconciliation and
is retained as an idempotent retry/diagnosis command. It releases only the exact
provider execution, workspace, and run-scoped local image; it does not delete
tracking evidence, artifact versions, or registry manifests. `cache prune` is
a separate local-only rebuildable-storage operation and never calls a provider,
registry, or tracking deletion API.

`run purge` and `project purge` are read-only, destructive-operation previews.
They require a non-secret reason and report the complete ownership/lineage
closure, resources retained because they have surviving owners, warnings,
blockers, logical-byte estimates, and an immutable digest. `--cascade` is
available only for a same-project run-consumer closure. `--orphan` previews a
purge of a run with no local submission receipt (its tracking run, plus a
proven-abandoned admission entry and exclusively owned job image; a shared job
image is retained with a warning) under the
orphaned tracking-run rules in 03-work-and-evidence.md; it never replaces the
normal preview for a run this machine still controls. Apply is exclusively
`posttrain purge apply`, which requires the saved plan ID, its exact digest, and
explicit confirmation. A blocked plan or changed ownership cannot be applied.
No command performs registry-wide garbage collection.

Default `run list` and ordinary run views show retained operational history.
`posttrain run list --include-purged` also shows minimal, labeled tombstones for
intentionally erased history; it never recreates or presents erased evidence as
missing, failed, or zero-valued data.

An actual-job image is identified by content, not by a declared version. The
package key is a digest over resolved catalog selections, resolved
configuration, project configuration, project and framework source, the
dependency closure, every materialized dataset, and the job-kind image. Any
change to any of those produces a different package key and therefore a
different published image, so a job image is never overwritten and never needs
a version bump; two different configurations cannot share an identity. `job
diff` reports which of those inputs differ between two packages, because a
digest alone states that something changed without saying what, and the honest
answer is often narrower than a reader assumes.

`runtime` owns the framework-published image levels that exist before any
project: the universal base and the job-kind images. The framework publishes
these once per release and pins their digests in the distribution, so an
installed wheel already knows the exact image identity it requires. `list`
reports those pinned digests, `verify` compares them against a registry,
`build` reproduces them from the shipped definitions for a site that can reach
neither the public registry nor a mirror, and `mirror` copies already-published
digests into a site's own registry without rebuilding. Every one of these is a
consumer operation. Publishing the release itself — pushing base and kind
images to the framework's public registry and rewriting the pinned manifest —
is a framework-owner operation and is deliberately absent from this surface.
`runtime` never touches actual-job images; those remain owned by `job pack`.

Two registries are in play and they are not the same thing. The framework
publishes its base and job-kind images to one public registry per release; that
location is a property of the framework, is identical for every consumer, and
is recorded in the distribution rather than configured. A project publishes its
own actual-job images somewhere else entirely, usually a private registry, and
that location is per-site configuration. Conflating them makes a project's
private registry look like a framework release channel.

The `POSTTRAIN_REGISTRY` environment variable names the second one: the OCI
registry prefix a project pushes its own actual-job images to. A site that
cannot reach the public registry may also mirror the framework's base and kind
images into it; because image digests are content-addressed, mirroring
preserves image identity exactly, so a mirrored image satisfies the same digest
the distribution pins. `POSTTRAIN_REGISTRY` is a location, not a credential;
registry authentication stays in the environment's own Docker or OCI credential
store. When it is unset, `job pack` and `job run` fail with a project contract
error rather than defaulting to a registry. `doctor` reports its presence and
reachability, and fails when a reachable kind image does not carry the lock
digest the installed framework expects.

Actual-job publication defaults to the local BuildKit adapter. A site may
configure an authenticated remote builder under machine-local
`[services.job_builder]`, or select it for one command with
`--builder remote`; the same flag can force `local`. The effective builder,
endpoint host, and expected client transfer bytes are reported by `job plan`
and `job pack`. This selection is transport only: it never changes the
`JobPackageManifest`, `ImagePublicationSpec`, package key, publication key, or
output repository. Before any upload, a remote client sends the complete
sealed context manifest and receives the exact missing blob digests; it then
uploads only those bounded files. The service accepts no client Dockerfile,
BuildKit arguments, registry credential, model, checkpoint, or undeclared
archive. Configured remote mode does not affect `job pack --local`, which
always produces a local OCI export.

The remote-builder credential authenticates a site infrastructure principal,
not a project. It is referenced once from protected machine configuration and
is never stored under `.posttrain/` or included in a framework distribution.
Every request still names the manifest's `project_id`; the server validates it
as an untrusted namespace and uses it to derive the only permitted repository,
isolate durable request and receipt state, and retain audit evidence. The
server does not maintain a credential-to-project allowlist, so adding a new
project does not require issuing or expanding a credential. Separate
credentials are justified only for infrastructure-principal rotation or
independent operational revocation, never merely because a new Posttrain
project exists. Both client and server derive the repository as
`<site-prefix>/<project_id>/posttrain-job`; the authenticated principal remains
an audit and durable-state scope and does not change OCI image identity.

Initialization writes the project layout and an installable project package,
then creates the project environment and installs dependencies. There is no
separate `posttrain sync` command. Work-package execution builds a default
`JobRuntime` from framework standard definitions and project tracking config;
`--host` / `--entry` remain temporary compatibility overrides only.

`posttrain-lab` remains the reference-project command for concrete
qualification jobs. Its fixed scenario names are not the portable CLI contract.

## Selections

Field lists are the minimum contract; they may grow without breaking the seat
model. Semantics stay in [02 · Primitives](./02-primitives.md).

### `ModelVariant`

Exact loadable weight state. Weight quantization (AWQ, GPTQ, GGUF Q4, …) is a
**new variant**, not an inference setting. See
[02 · model variant](./02-primitives.md#model-variant).

| Field | Role |
| --- | --- |
| `id` / `revision` or `digest` | Stable identity |
| `artifact_uri` | Where weights live |
| `form` | foundation \| adapter \| merged \| weight-quantized \| … |
| `weight_precision` | bf16 \| fp16 \| int4 \| … (materialized) |
| `quantization` | Optional method/scheme metadata when `form` is weight-quantized |
| `parent` | Optional parent `ModelVariant` |
| `renderer_contract` | Chat/tool/reasoning contract id |
| `capabilities` | Context, modality, and rollout capabilities such as MTP |
| `provenance` | Source / producing run |

### `DatasetSelection`

| Field | Role |
| --- | --- |
| `id` / `digest` | Immutable snapshot when materialized |
| `kind` | supervised \| preference \| prompt-task \| … |
| `split` | train \| val \| heldout \| named slice |
| `schema_version` | Example contract |
| `provenance` | Upstream + transforms |
| `environment_compatibility` | Optional env revision for task-shaped data |

Packing, tokenization, and render max lengths belong on **training settings**,
not on the dataset.

### `EnvironmentBinding`

| Field | Role |
| --- | --- |
| `id` / `revision` | Env/taskset identity |
| `package` | Installable Verifiers (or compatible) package name |
| `repository` / `source_revision` / `subdirectory` | Secret-free Git URL, full commit SHA, and package root |
| `activation` | Declarative Verifiers config by default; optional real `module:callable` for custom packages |
| `split` / subset | Task selection for this binding |
| `parameters` | Task-meaningful timeouts/limits |
| `reward_components` | Declared raw signal names (meanings owned by env) |
| `observation.facets` | Native task fields projected as stable, independently filterable dimensions |
| `required_inference_capabilities` | Portable interaction requirements such as `tool-calling`; never an internal transport such as MCP |

Every `eval.general` and `eval.domain` execution also resolves an
environment-specific success definition from its `EvaluationPlan`. The
definition names one declared `reward` or `metric` signal and a bounded numeric
predicate (`eq`, `gt`, `gte`, `lt`, `lte`, or `between`). It is retained in the
run snapshot. Evaluation execution fails before launch when the selected
environment has no success definition. The rule is evaluation policy: it does
not turn a continuous environment reward into a universal training outcome.

An `EvaluationPlan` may also declare environment-specific compound reporting
breakdowns over those facet dimension ids. A breakdown retains its component
dimensions as structured values; a display label such as `Algebra · Level 4`
is presentation, not stored task identity. The resolved run snapshots the
selected breakdowns with the success definition, so later catalog edits cannot
reinterpret historical evidence. Multi-valued dimensions require an explicit
cross-product policy; the default rejects ambiguous combinations.

### `InferenceBinding`

How a `ModelVariant` generates tokens or scores existing token sequences for a
purpose. Replaces the old “inference / serve profile” idea. Engine-level config
is a **field** (`engine`), not its own catalog family. See
[02 · inference binding](./02-primitives.md#inference-binding).

| Field | Role |
| --- | --- |
| `id` / `revision` | Binding identity when catalogued |
| `model` | `ModelVariant` (or catalog ref resolved to one) |
| `backend` | Engine kind + version (e.g. `vllm@…`) |
| `renderer` | Renderer contract |
| `engine` | Backend-owned runtime settings (KV cache, TP, speculative, mem util, …); paired-assistant MTP mappings include an immutable assistant repository and revision |
| `sampling` | Defaults for generation or token scoring for this purpose |
| `target` | `ExecutionTarget` |
| `purpose` | screen \| eval \| rollout \| teacher-score \| smoke \| handoff |
| `capabilities` | Portable interaction capabilities this complete model/backend binding is qualified to provide |
| `reasoning_mode` | Optional per-use reasoning mode; omission resolves to the renderer's versioned default |

`engine` schema is owned by the `serve` (or colocated train) adapter for that
`backend`. Changing engine or sampling → new binding revision; same model
variant. Changing on-disk weight quant → new `ModelVariant`, then a binding that
points at it.

Compatibility is checked between the environment's required capabilities and
the complete inference binding, not the model alone. The binding's `renderer`
must match the selected model's renderer contract; it is a compatibility
fingerprint, not a second template selection. For vLLM, the adapter resolves
the backend parser from the model's `ToolCallProtocol` and emits
`--enable-auto-tool-choice` plus `--tool-call-parser`. A conflicting explicit
backend override is rejected. An MCP client or stdio tool server is part of
environment execution and is not an inference capability.

Model, job-type, and algorithm settings are resolved before packaging and are
explainable with their origins. An omitted value may receive a versioned
default; an explicit value is preserved when valid and is never silently
repaired. Hardware-aware advice may recommend a different versioned binding,
but it does not change update kind, adapter rank, learning batch, context or
output budgets, parallelism, or hardware. A configured engine memory fraction
is a per-instance memory budget, not a prediction of GPU compute utilization.

Acceleration eligibility and qualification are distinct. MTP and TurboQuant
are selected independently, and TurboQuant eligibility is independent of
full-weight, LoRA, or QLoRA training. A versioned default enables either only
for a qualified model/backend/hardware/operation combination; an explicit
disable remains valid. Known adverse quality evidence blocks default promotion
without turning every explicit use into a schema error.

Illustrative composition:

```text
ModelVariant          models/qwen-2b@awq-int4
InferenceBinding      inference/qwen-2b-awq-vllm-screen@1
  model ────────────► models/qwen-2b@awq-int4
  backend             vllm@…
  engine              { gpu_memory_utilization, kv_cache, … }
  sampling            { temperature, max_tokens, … }
  target              hardware/rtx3070ti-8gb
  purpose             [screen, eval]
```

### Training settings (`SFTSettings`, `DPOSettings`, `GRPOSettings`, `OnPolicyDistillationSettings`, `SelfDistillationSettings`)

Owned by `posttrain.train`. **Algorithm + learning schedule only** — not vLLM
topology, not mandatory QLoRA.

Also first-class (cataloguable where useful):

| Type | Role |
| --- | --- |
| `ParameterUpdatePlan` | Discriminated: full \| LoRA \| QLoRA \| quantization-aware |
| `TrainingBinding` | Train backend, update plan, normalized train parallelism/runtime, namespaced backend options, train `ExecutionTarget` |

`TrainingBinding.runtime` uses backend-neutral names wherever two trainers share
the same concept (for example global batch size, node count, devices per node,
parameter offload, and optimizer offload). `TrainingBinding.backend_options` is
the explicit escape hatch for trainer-native settings. A backend adapter
translates normalized values into its native vocabulary; native overrides must
not replace selected model, data, environment, target, or artifact identities.
| `QuantizationPlan` | Recipe + calibration + formats; offline PTQ and/or QAT |

Reward **weights** live in algorithm settings; reward **meanings** live on the
environment. Rollout engine knobs live on `InferenceBinding.engine`.
`GRPOSettings.algorithm` selects `grpo`, `dapo`, or `olmo3`. The OLMo 3 selection fixes its
clipping, advantage scaling and importance-sampling correction; a KL penalty to the
reference policy (`beta`, default 0) remains selectable and is recorded. The DAPO selection owns its
token-level aggregation, asymmetric clipping, bounded retained-group dynamic
sampling, truncation handling, and optional soft-overlong shaping. Run evidence
records these settings explicitly. Backend adapters reject unsupported
semantics rather than approximating DAPO with another objective.

`GRPOSettings.outcome_reward` optionally replaces the environment scalar with a
weighted sum of named reward components, and `GRPOSettings.length_bonus`
optionally adds a fixed step bonus to the shortest attempt in each prompt group
among the attempts whose components satisfy the declared eligibility bounds
(for example a safe success), together with any eligible attempt within a
relative margin of it. The bonus applies after the per-attempt shaping above and
before group advantages; it is never given when fewer than `min_eligible`
attempts are eligible or when every eligible attempt would receive it, and it
requires `advantage_scaling` `batch` or `none`. Both read their components from
a `RewardProjection` bound through the standard definition
`train/grpo-projected@1`, which is `train.grpo` with one additional
`reward_projection` seat, so the environment still owns what each component
means and the settings own only weights and bounds. The TRL backend implements
them; other backends reject them.

An outcome term may carry a gate of component bounds: the term counts only when
every bound admits the attempt (for example partial credit only when the harm
count is zero). `GRPOSettings.min_group_spread` gives every attempt of a prompt
group advantage 0 when the group's shaped rewards span less than the threshold.
For the `grpo` objective without `policy_updates`, projected rewards and the
spread rule are Posttrain semantics, so Posttrain builds the group advantages
(reward minus group mean, optionally divided by the group or population standard
deviation, exactly as the trainer would) and hands them to the trainer as
precomputed token advantages. `SAMPOSettings` accepts the same `outcome_reward`
and `length_bonus`, bound through `train/sampo-turns@1`, so SAMPO's hierarchical
advantages rank the same shaped episode reward GRPO centres.

`GRPOSettings.adaptive_curriculum` optionally selects rollout exposure before
the algorithm update. Its original quota policy contains `class_field`,
`class_exploration`, `task_discovery`, `history_groups`, and `seed`. The named
field must exist on every resolved rollout task. Under that policy, class
exploration is a counted cumulative reserve for base-distribution class
coverage; task discovery is an independent cumulative floor for unseen task
identities. Nonreserved slots may also discover tasks when the unseen pool has
greater predicted yield. A separate `yield_first` policy keeps the same class
field and seed but uses `exploration_share` and `uncertainty_weight`: each
candidate draws from the entire eligible inventory, with the exploratory lane
adding an uncertainty bonus to the existing useful-group prediction. Its lane
share is not a task-novelty floor. Policy identity and coefficients are
snapshotted with controller state and recorded in run evidence.
The settings can overlap in one selection. Evidence windows advance when that task produces a completed group,
not merely when an optimizer step passes. Controller state, cumulative
discovery accounting, current-step exclusions, and write position are recovery
state and must be retained with a model checkpoint.
Algorithms without bounded refill sampling call the controller once for the
initial generation batch. OLMo 3 calls it for every active-sampling refill, so
evidence from an earlier round can change later task identities while policy
weights remain fixed. The controller excludes task identities already proposed
in the optimizer step, including across refill rounds and recovery. It never
reuses a task in that step. Insufficient distinct eligible tasks is a capacity
shortfall that fails selection before generation or an underfilled optimizer
update; later optimizer steps may recheck those tasks. Each decision records its sampling
stage, refill round, selection reasons, and fulfilled or unmet discovery reserve.
Resolved runtime evidence reports `adaptive_curriculum_sampling_mode` as
`initial_batch` or `active_sampling_refill`; this is derived from the selected
algorithm capability rather than exposed as another tuning parameter.
The run records curriculum allocation separately from OLMo 3 or DAPO
post-generation group selection.

`SAMPOSettings.policy_ratio` selects the loss ratio: `sequence` (default) is
SAMPO's sequence-level ratio; `token` keeps the hierarchical episode and
anchor-state turn advantages with a per-token ratio and clip, which is GiGPO's
objective. `SAMPOSettings.refill_groups` (default true) is the VORTEX refill
below; false trains every generated prompt group, as GRPO does, and reserves no
extra candidate prompts.

`SAMPOSettings` belongs to the separate `train.sampo` operation. It owns the
discount factor, turn-advantage weight, sequence clipping bounds, reward
normalization, and bounded active group sampling: like VORTEX, it keeps prompt
groups whose episode rewards differ and generates only the missing groups. It
has no whole-batch dynamic filtering. It may also select the adaptive curriculum
and a group admission attempt limit with the same meaning as for GRPO; a failed
occurrence excludes its complete prompt group. Backends without active sampling
reject SAMPO. SAMPO also owns its sampler-mismatch correction (the vLLM
importance-sampling mode and bounds, per-token capped by default and independent
of its sequence-level policy ratio) and an optional truncation penalty applied to
the episode reward before advantages. The rollout contract supplies
sampled assistant-turn token spans and preceding observation keys. A backend
must support both the sequence objective and hierarchical episode/turn
advantages or reject the request before launch.

Request seats assemble model, data/env, settings, training binding, and (for
online RL) inference binding. Train target and rollout target **may differ**.

Async GRPO policies are **out of MVP scope**.

`GDPOSettings` and `GDPORequest` belong to `train.gdpo`; `CAPOSettings` and
`CAPORequest` belong to `train.capo`. Each request binds policy, environment,
algorithm settings, training binding, and rollout inference. Scorer selection
is serializable and versioned independently of settings. GDPO declares ordered
component names and weights, normalization epsilon and population, group size,
token clipping, KL policy, and loop. CAPO declares outcome/process weights,
normalization epsilon, group size, token clipping, KL policy, and loop.

Structured reward evidence is additive to the existing scalar rollout reward.
It identifies the prompt group, rollout, native trace/branch, and source
projection. Values distinguish valid, inapplicable, abstained, and failed.
Critique error spans address original completion-token coordinates and may
affect only sampled policy positions. Overlapping spans form a union. Adapters
validate complete logical populations before advantage construction, preserving
alignment through padding, sharding, buffering, and gradient accumulation.
Unsupported configurations fail before launch; operation registration alone
does not establish backend qualification.

Optional turn reward evidence addresses native episode/trace/branch and turn
identities, a generic reward name, value/status and scorer/assessment provenance.
Native assessment input preparation separates the assessed subject from permitted
source context and the exact prepared input. Custom message builders and
structured deterministic inputs retain builder identity and invocation evidence.
Assessor internals remain implementation-owned: helpers are optional, provider
output formats are unrestricted, and no fixed prepare/call/parse lifecycle is
required. Published findings enforce typed meaning, validity and provenance.
Full available source context is legitimate unless explicitly restricted;
immutable source evidence may be transformed freely in assessor working copies.
Native credit assignments separately identify recipients, accepted findings,
rule identity, signal semantics, allocation, gates and validity. Alignment maps
recipients to original eligible tokens and selected consumer coordinates without
deciding responsibility or computing advantages. Unsupported combinations are
rejected explicitly; these contracts do not expand any algorithm's qualified
capability set automatically.
No rubric dimension names are built in. Required turn coverage must be complete
and unambiguous before admission; missing evidence is not zero. SAMPO retains its
explicit-turn and all-absent sparse-terminal paths. CAPO's `assistant-turns@1`
error projection maps to eligible original policy positions; GDPO reduces turn
scores to trajectory components under explicit selection before normalization.
Neither projection changes the algorithm loss. Qualified supplied semantic spans
are supported as a separate versioned annotation contract; automatic segmentation
remains plugin-owned. Existing `assistant-turns@1` retains its exact meaning.

Optional online `policy_updates` settings resolve a schedule independently of GPU
execution packing. SAMPO additionally accepts `objective_variant: turn-rows`,
resolving `sampo-turns@1` with turn-wide geometric ratios, local token gradients
and equal-turn token means. This changes the named objective rather than the
meaning of the optimizer's scheduling unit; existing selections are preserved.
An unset catalog `objective_variant` selects the algorithm's reference
objective: `turn-rows` for SAMPO (the authors' per-turn GSPO), `algorithm`
otherwise; explicit values are unchanged.

Episode/turn/token budgets preserve atomic objective contributions and
dependency closure. Policy, KL, ratio and reduction support are distinct.
Overlapping spans use declared set selection; credit composition is separately
defined. Empty selections declare rejection, omission/renormalization or zero.
The engine supports qualified versioned definitions, not arbitrary combinations.

Span assessments identify retained evidence, span, scorer revision/snapshot,
observed input and prefix/current-step/full-trajectory scope. Supplied advantages
also identify estimator, detached meaning, complete required populations and
normalization. Missing evidence cannot become zero. Conditioning views identify
the actual model input for each sampled action, including rolling windows and
branch continuations; final transcript reconstruction cannot substitute for it.

Updates retain sampler, frozen old-score, current and reference policy versions.
Only a committed applied optimizer update advances current-policy version and
the applied-update cursor. FP16 overflow retains the occurrence for bounded retry;
checkpoint recovery restores complete boundaries and rejects changed identities.
Explicit applied limits must agree with any supplied legacy `loop.max_steps`.
Existing settings without `policy_updates` keep their legacy execution semantics
during one release of migration. New capabilities require native qualification.

### `EvaluationPlan`

| Field | Role |
| --- | --- |
| `id` / `revision` | Plan identity |
| `environments` | Env bindings / suite composition (one cell → one Verifiers run) |
| `inference_requirements` | Compatible binding constraints |
| `selection` | Per-environment population filter and distinct-task allocation policy |
| `sampling` | Repetition, initialization controls, generation limits, and retries |
| `metrics_and_slices` | Required measures (projected from traces) |
| `measurement` | Per-environment task estimator and missing-evidence policy |
| `aggregation` | Legacy extension settings retained during migration |
| `comparison` | Parent / foundation / baseline policy |

The model under test is **not** part of the plan; it is a seat on the eval
request.

`TaskDescriptor` is the environment-owned inventory value. It contains a
source-scoped stable key, content fingerprint, optional split, semantic facet
values, and a native source reference sufficient for exact dispatch.
`EvaluationSelectionPolicy` supports full population, uniform distinct-task
sampling, proportional or balanced strata, custom stratum weights, and minimum
per stratum followed by proportional remainder. Resolution produces a
`ResolvedEvaluationManifest`; execution consumes that manifest rather than
reselecting positional rows. Exhaustion, missing allocation facets, and
overlapping memberships follow explicit policy rather than backend defaults.
`EvaluationMeasurementPolicy` independently selects an equal task mean or the
manifest's target-weighted task mean and declares whether missing repetitions
make the headline unavailable or permit an explicitly partial available-case
estimate. Repetitions are reduced within each task before either estimator is
applied.

Verifiers mapping (implementation target): each enabled plan cell becomes an
`EnvConfig` from the env package, merged with client/sampling/budget from the
request into Verifiers `EvalConfig`, then `run_eval` → native traces. See
[02 · Verifiers-backed eval evidence](./02-primitives.md#verifiers-backed-eval-evidence)
and [06 · Verifiers ingest](./06-observation-and-lineage.md#verifiers-ingest-notes).

### `Workload`

Request shapes, a versioned prompt-corpus identity, representative or
controlled cohort, ordered bounded concurrency sweep, saturation methodology,
warmup/repeat policy, and required operating measures. Project throughput,
latency, context, and reliability thresholds are not workload fields.

### `ExecutionTarget`

Device class, memory, placement, host constraints — recorded on every GPU-bound
run.

## Catalog

One **logical** catalog at resolve time: published **global catalog** + zero or
more **project overlays**.

```text
Global (framework-shared package resource)
  + Overlay(s) (project / work-package)
        │
        ▼
  Catalog.resolve(CatalogRef) -> Resolved[Selection]
```

| Rule | Meaning |
| --- | --- |
| Single read API | `catalog.resolve(ref)` only (no dual base-then-project lookup in configs) |
| Overlay wins | Same id in overlay replaces base |
| Scope | Usually project-scoped so overlays do not leak |
| Provenance | Snapshot records `source_layer: base \| overlay` (+ overlay id); `base` is the serialized name for the global layer |
| No silent global mutation | Publishing a shared entry requires a catalog package release |
| First-use materialization | Dataset pointers materialize idempotently into project state; environment bindings verify an installed pinned package |

```text
CatalogRef
  family: model | dataset | environment | inference | training
          | evaluation | workload | target | recipe
  id: str                    # e.g. models/qwen-2b@bf16

Resolved[T]
  ref: CatalogRef
  value: T                   # Selection of that family
  source_layer: base | overlay
  overlay_id: str | None

Catalog
  open(base, overlays, scope) -> Catalog
  resolve(ref) -> Resolved[Selection]
  contains(ref) -> bool
  list(family=None) -> [CatalogRef]
```

YAML / Python configs emit `CatalogRef`s (or inline selections). The job runtime
resolves before calling operations.

```yaml
bindings:
  starting_model: { family: model, id: models/qwen-2b@bf16 }
  training_data: { family: dataset, id: datasets/memory-sft-v3@<digest> }
```

Declarative dataset entries use existing `posttrain.data` adapter vocabulary:

```yaml
dataset:
  datasets/support-sft@1:
    revision: "1"
    source:
      kind: huggingface        # or jsonl | parquet | nemo
      repo: org/support-conversations
      revision: <immutable-revision>
      split: train
    format:
      kind: messages           # auto | messages | prompt-completion | alpaca | sharegpt
```

NeMo project files use `source.kind: nemo` with a project-relative JSONL
`path`. Supervised NeMo entries use format `messages` (or `auto`); preference
entries use format `nemo-ranked` (or `auto`). Materialization routes through
`supervised_from_nemo` / `preferences_from_nemo` and caches the same canonical
HF-normalized JSONL used by other sources.

Environment entries bind a pinned Verifiers package source and serializable
activation. Catalog loading does not import that package. `job pack`
fetches the full Git commit, may build several selected environment
subdirectories from one checkout, records each tree and wheel digest, and
qualifies every activation in the actual-job image. Standard GRPO, distillation,
and evaluation definitions build the existing environment bridges from the
resolved `EnvironmentBinding`; projects do not supply a parallel dataset seat
for environment-only GRPO.

## RunContext

Every operation takes a `RunContext` injected by the `JobRuntime` (or directly
by a library caller):

| Concern | Expectation |
| --- | --- |
| Identity | `project_id`, `work_package_id`, `run_id`, `job_kind`, job definition version |
| Observer | Optional sink for metrics, traces, artifacts, status |
| Workspace | Temp paths; durable evidence via observer/artifacts |
| Cancellation | Cooperative cancel |

Capability packages must not import Trackio or W&B. The job runtime injects an
observer opened by a provider-neutral tracking backend; projects may select
Trackio, W&B, no-op, or another conforming implementation. Trackio remains the
default local backend.

The observer is the operation-facing emission surface. Run start/finish,
provider translation, durable reads, and artifact materialization live behind
`posttrain.tracking` contracts. The framework's `run_id`, `work_package_id`,
logical metric step, artifact identity, and outcome remain authoritative;
provider IDs, groups, row numbers, and states are storage metadata.

## Operations (job kinds)

An **operation** is the public function for a **job kind**. Naming rule:

```text
job kind          package.operation
──────────        ─────────────────
data.prepare   →  posttrain.data.prepare
serve.benchmark→  posttrain.serve.benchmark
serve.smoke    →  posttrain.serve.smoke
eval.general   →  posttrain.eval.general
eval.domain    →  posttrain.eval.domain
train.sft      →  posttrain.train.sft
train.dpo      →  posttrain.train.dpo
train.grpo     →  posttrain.train.grpo
train.sampo    →  posttrain.train.sampo
train.distill  →  posttrain.train.distill
train.self_distill → posttrain.train.self_distill
model.transform→  posttrain.train.transform   # or dedicated owner when split
```

Each call:

1. accepts a **typed request** (resolved seats + settings)
2. validates compatibility
3. uses / creates run identity via `RunContext`
4. executes through an internal adapter
5. returns a **typed result** (status, artifacts, summaries; traces via observer)

### Requests are seat-shaped

```text
# serve.benchmark
ServeBenchmarkRequest
  inference: InferenceBinding
  workload: Workload
  target: ExecutionTarget          # if not already fixed on the binding

# eval.domain / eval.general
EvaluateRequest
  model: ModelVariant | RemotePolicy
  plan: EvaluationPlan
  inference: InferenceBinding | RemoteEvaluationBinding
  target: ExecutionTarget

# train.sft
SFTRequest
  model: ModelVariant
  data: DatasetSelection
  settings: SFTSettings
  training: TrainingBinding          # includes update plan + train target

# train.grpo
GRPORequest
  policy: ModelVariant
  reference: ModelVariant | None
  environment: EnvironmentBinding
  settings: GRPOSettings             # selects grpo or dapo; algorithm only
  training: TrainingBinding          # train target (may differ from rollout)
  inference: InferenceBinding        # rollouts; owns rollout target
  quantization: QuantizationPlan | None   # when QAT

# train.sampo
SAMPORequest
  policy: ModelVariant
  environment: EnvironmentBinding
  settings: SAMPOSettings            # hierarchical agentic objective only
  training: TrainingBinding          # train target (may differ from rollout)
  inference: InferenceBinding        # multi-turn rollouts
  quantization: QuantizationPlan | None

# train.distill
OnPolicyDistillationRequest
  student: ModelVariant
  teacher: ModelVariant                    # frozen; scores student token ids
  environment: EnvironmentBinding          # Verifiers task interaction
  settings: OnPolicyDistillationSettings   # fully on-policy algorithm only
  training: TrainingBinding                # student update + train target
  rollout_inference: InferenceBinding      # current-student generation
  teacher_inference: InferenceBinding      # exact-token teacher scoring
  quantization: QuantizationPlan | None    # when student update requires it

# train.self_distill
SelfDistillationRequest
  policy: ModelVariant
  environment: EnvironmentBinding          # multi-turn Verifiers interaction
  settings: SelfDistillationSettings       # rounds, teacher (ema | start), teacher_context provider, loss tokens
  training: TrainingBinding                # LoRA/QLoRA update + train target
  inference: InferenceBinding              # current-policy rollouts (purpose rollout)
  quantization: QuantizationPlan | None
```

`ServeBenchmarkRequest` does not accept a project-requirements seat. The
project runtime snapshots the typed project brief beside the resolved seats,
while the operation returns the measured concurrency points and their safe
failure states. Representative and controlled workloads retain distinct
identities.

`train.grpo` is environment-only in the current API. A work package binds an
`EnvironmentBinding` reference; it does not bind a dataset, prompt collection,
or exact task-id list. Category filters, deterministic sampling, and task or
interaction budgets belong to the versioned environment binding. The host may
project the environment's resolved tasks into the trainer's internal rollout
dataset shape, but that projection is an adapter detail and never becomes a
second public GRPO seat. Concrete task identities are retained in Verifiers
traces for replay.

`train.sampo` uses the same environment-owned task selection boundary but
requires multi-turn rollout evidence. Every optimized trajectory identifies its
sampled assistant turns by token span and stable preceding user/tool observation
key. Missing intermediate rewards use the explicit sparse-reward convention:
zero before the final turn and the trajectory reward on the final turn.

`train.self_distill` accepts only fresh, consume-once multi-turn trajectories
generated by the current policy, kept as exact token chains (prompt, sampled
actions with their sampling log-probabilities, rendered environment context
with the messages it rendered). It has no teacher model or teacher-scoring
seat: the teacher is an EMA or start-adapter copy of the policy's LoRA adapter.
The `teacher_context` provider is a selection inside the settings (`none`,
`outcome`, or a project `package.module:callable`), so task feedback stays in
the project or environment. A provider is called with one
`SelfDistillationEpisode` (episode and prompt-group ids, reward, truncation,
exact token chain with each action's decoded text, final text, and `native_trace`: the rollout's unchanged
native `TraceObservation`), every episode of its prompt group in the round, and
the settings; it returns a `TeacherView` or `None` to exclude the episode.
`SelfDistillationSettings.untrained_call_parameters` names tool-call parameters
whose values are not trained. The first backend is the CarbonTeq TRL fork's
`MultiTurnSDPOTrainer` with colocated vLLM LoRA hot-swap; its recovery
checkpoint holds the student, teacher (and anchor) adapters, optimizer and RNG
state.

`train.distill` accepts only fresh, consume-once trajectories generated by the
current student through the bound Verifiers environment. The rollout binding
must select the student and declare purpose `rollout`; the teacher binding must
select the teacher and declare purpose `teacher-score`. Preflight verifies an
immutable tokenizer fingerprint covering ordered vocabulary and special-token
ids. Historical traces and teacher-generated completions are not accepted by
this operation.

Do not require `training.target == inference.target`. Colocation is a work-package
choice.

Evaluation has a second subject path for an API-only hosted model. It binds a
hosted-model selector to a versioned external service descriptor rather than
forcing an API model into `ModelVariant`. The descriptor carries an
OpenAI-compatible protocol revision, secret-variable name, safe headers, safe
request defaults, and provider policy. The binding also carries a required exact
provider slug. Runtime composition may also use this model-service-provider
triple to satisfy an auxiliary judge dependency. Missing model or provider
selection is invalid configuration; runtime must verify the exact pair and must
not silently choose a provider. It is never accepted as the
trainable model, rollout inference, ordinary serving input, or model artifact.
The service and hosted model remain separate because the same hosted model may
be called directly or through a router and the same service can expose several
models.

`HostedModel.capabilities` contains only intrinsic model behavior. It must not
contain endpoint transport fields such as `structured-output`.
`HostedInferenceBinding.provider_profile` records transport behavior for the
explicit provider endpoint; its initial required field is
`structured_output: json-schema | json-object`. The binding remains the only
user-authored combination of model, service, and exact provider.

After the live capability probe, composition exposes an internal immutable
resolved judge client. Its evidence records `protocol`, the requested
structured-output contract, the effective provider transport, and the
validation strategy. Judge plugins always request JSON Schema and receive the
same OpenAI-compatible endpoint API. For a JSON-object route the provider
adapter preserves the schema in the instruction and local Pydantic validation
remains mandatory. The resolved client is not a catalog family, job seat, or
user configuration object.

Do not pass a `GenerationHandle` as a public seat across packages. If local eval
or train needs live generation, the **host** (or work-package runner) may start
serve-side generation and pass an opaque, host-owned endpoint descriptor that
satisfies the inference seat — capability packages still speak
`InferenceBinding`, not foreign handles. Remote evaluation instead uses the
typed evaluation-only remote binding described above; its client remains inside
Verifiers and does not become a cross-package generation handle.

Judged training likewise receives no external generation handle as a train
seat. The composition host resolves a named managed, attached, or external
judge service, proves its declared capabilities, injects an ephemeral
credential reference into the environment-owned judge plugin, and retains a
secret-free service receipt. External provider fallback must not change the
judge implementation silently inside one optimizer run; a changed route is a
new explicit provider attempt.

`HostedInferenceBinding.max_cost_usd_micros` is the exact run-wide paid-service
ceiling in millionths of one US dollar. Its framework default is `4_990_000`.
`ExternalInferenceServiceRequest` carries a conservative run usage projection:
maximum request count plus aggregate input and output token ceilings. The
external resolver must reject a live-price estimate above the binding ceiling
before a paid probe and must expose only a run-local metered endpoint to the
judge plugin. Increasing the ceiling requires selecting a different explicit
binding value; retry code, provider adapters, and trainer settings cannot do it.
The same optional named judge-service composition is available to the
`train.grpo` family; the selected Verifiers plugin determines whether it emits
a scalar reward or annotations, while the selected algorithm determines only
how admitted reward evidence is consumed.

### Package surfaces

```text
posttrain.data
  prepare(ctx, DatasetPrepareRequest) -> DatasetPrepareResult

posttrain.serve
  benchmark(ctx, ServeBenchmarkRequest) -> ServeBenchmarkResult
  smoke(ctx, ServeSmokeRequest) -> ServeSmokeResult

posttrain.eval
  general(ctx, EvaluateRequest) -> EvaluateResult
  domain(ctx, EvaluateRequest) -> EvaluateResult
```

`EvaluateResult` points at the retained **native Verifiers evaluation artifact**
(at least `traces.jsonl` + resolved config) and sync stats. Per-rollout detail
lives in observer `VerifiersTrace` records and/or that artifact — not as a
framework-owned parallel score table. Plan-level views in Observatory aggregate
those traces with explicit missing-evidence states.

```text
posttrain.train
  sft(ctx, SFTRequest) -> TrainResult
  dpo(ctx, DPORequest) -> TrainResult
  grpo(ctx, GRPORequest) -> TrainResult
  sampo(ctx, SAMPORequest) -> TrainResult
  distill(ctx, OnPolicyDistillationRequest) -> TrainResult
  self_distill(ctx, SelfDistillationRequest) -> TrainResult
  transform(ctx, TransformRequest) -> ModelVariant   # weight-quant / merge / …
```

`TrainResult` includes recovery checkpoint identities, metric summaries, and an
optional nominated `ModelVariant` when materialization policy says so. Online
RL and on-policy distillation rollouts use the same Verifiers trace authority
as eval when an environment is bound. A distillation result also summarizes
teacher scoring and identifies the fresh policy revision and consumed batch
ids; these summaries do not replace the native trace artifact.

### Status vocabulary

Every result carries one of at least:

`succeeded` | `failed` | `cancelled` | `unsupported` | `partial`

Missing evidence is never coerced to numeric zero.

## Work composition

Thin by design. Projects stay ordinary Python / YAML.

### Recipe

```text
Recipe
  id, revision, stage
  seats: { name -> SelectionFamily }     # what must be bound
  jobs: [ { kind, definition, optional? } ]
  expected_artifacts: [...]
```

### Job definition

```text
JobDefinition
  id, kind
  description                              # stable human-readable purpose
  seats: { name -> expected Selection type }
  operation
```

The description is authored with the versioned definition and copied into each
run snapshot. Evidence readers do not resolve mutable definition text later.

Framework-shipped definitions live in `posttrain.jobs` and include stable ids
for SFT, DPO, GRPO, on-policy distillation, evaluation, serving smoke/benchmark,
and model transform. They resolve catalog seats, invoke existing data adapters
or Verifiers bridges where required, then call the public capability operation.
They do not freeze project learning rates, datasets, environments, targets, or
acceptance policy.

```text
standard_definitions() -> { definition_id: JobDefinition }
```

Projects customize standard jobs through bindings. A `ProjectEntry` may add a
new versioned definition or an unshipped factory, but cannot shadow a standard
definition id with different semantics.

### Work package

```text
WorkPackage
  project_id
  work_package_id
  stage: screen | train | qualify
  description                              # stage-level purpose
  recipe: CatalogRef | inline Recipe
  bindings: { seat -> CatalogRef | Selection }
  enabled_optional_jobs: [...]
  metadata: notes, labels                 # not job outcomes
```

The work-package description is project-authored and copied into every run in
the package. It complements decision questions in metadata; it is not a result,
status, or conclusion.

### Optional runner

```text
run_work_package(ctx, WorkPackage) -> WorkPackageResult
```

Resolves catalog refs, validates seats per job kind, runs enabled jobs, returns
per-job results. Convenience only — not a workflow engine and not a decision
system.

### Project runtime

```text
ProjectExecutionRequest
  project_layout
  catalog
  tracking
  optional entry

ProjectEntry
  configure(runtime) -> None

JobRuntime
  catalog
  definitions
  tracking
  scratch

build_job_runtime(
  ProjectExecutionRequest,
  tracking=None,
  extra_definitions=None,
) -> JobRuntime
```

`JobRuntime` is the preferred public name for the resolved execution registry.
`ProjectExecutionRequest` and `ProjectEntry` describe project composition
without making “host” a developer concept. Existing `WorkPackageHost*` symbols
remain additive compatibility aliases during migration.

## Evidence, tracking, and Observatory

| Concept | Rule |
| --- | --- |
| Artifact | Immutable selection identity (model, dataset, eval bundle, …) + parent links |
| Metric | Named value at lowest trustworthy grain; correlated to run |
| Trace | High-cardinality payload via observer; not jammed into scalars |
| Run snapshot | Resolved selections + job definition version + code revision + target |

```text
posttrain.tracking  # provider-neutral lifecycle and raw evidence reads
  get_run(run_id) -> RunRecord
  list_runs(filter) -> [RunRecord]
  metric_series(run_id, names) -> [MetricSeries]
  traces(run_id, query) -> TracePage
  artifacts(run_id) -> ArtifactSet

posttrain.tracking.RunNoteStore  # separate from readers; optional per backend
  list_notes(run_id, kind?) -> [RunNote]
  note_history(note_id) -> [RunNote]
  add_note(run_id, kind, body_md, source, title?, note_id?) -> RunNote
  revise_note(note_id, expected_revision, body_md, source, kind?, title?) -> RunNote
  delete_note(note_id, expected_revision, source) -> RunNote

posttrain_observatory  # dedicated read product and query/intelligence service
  get_job_telemetry_schema(job_kind) -> JobTelemetryDefinition
  get_run_view(run_id) -> RunView
  get_run_alerts(run_id) -> [RunAlert]
  get_run_delta(run_id, cursor) -> RunDelta
  compare_runs(run_ids) -> RunComparison
  work_package_view(work_package_id) -> WorkPackageView
  stage_view(project_id, stage) -> StageView
  lineage_view(model: ModelVariant) -> LineageView
  serving_capacity_run_view(run_id) -> ServingCapacityRunView
  serving_pareto_view(project_id, screen_work_package_id) -> ParetoView
  export_report(view, format) -> MaterializedReport
  describe_semantics(runs | job_kinds) -> SemanticDescription
  query_semantics(SemanticQuery | SqlQuery) -> SemanticResult
  run_notes(run_id) -> [RenderedRunNote]
  run_note_history(run_id, note_id) -> [RunNote]
  add_run_note / revise_run_note / delete_run_note -> RunNote
  render_note(run_id, body_md) -> RenderedNote
  run_card(run_id) -> RenderedNote
```

The semantic layer is the Observatory's vocabulary for computed views. It
declares, once per job kind, entities (run, update, rollout, evaluation task,
serving load level), dimensions, measures and metrics, each measure with its
single source (a run field, a recorded setting, a metric series, a trace fact
or an evaluation or serving view field); measures come from one metric catalog
that job views share. The query language is read-only SQL (one `SELECT`) over
the semantic tables of the runs in scope. `query_semantics` also accepts a
short form (measures, `by` dimensions, `where` filters, a run scope), which
compiles to SQL; every result carries the SQL that produced it. Queries execute
over a per-query in-memory copy of only the columns and runs they read and
never write. `describe_semantics` returns what the selected runs provide. HTTP
(`/api/v1/semantic/*`), MCP (`describe_semantics`, `query_semantics`) and
`posttrain query` expose the same two calls.

Run notes are the Observatory's one write. A note is Markdown attached to a run
and stored by the tracking backend's `RunNoteStore` (not in run evidence); every
edit is a new revision guarded by `expected_revision`, and a delete is a
tombstone revision. Notes may contain data blocks (named SQL),
views of them (`chart`, `value`, `table`), inline references and run links; the
Observatory renders them. A run card is the job kind's versioned note template
rendered for one run. HTTP (`/api/v1/runs/{run}/notes`, `/card`,
`/api/v1/notes/preview`), MCP (`list_run_notes`, `get_run_note_history`,
`get_run_card`, `render_note_preview`, and, when writing is enabled,
`add_run_note`, `revise_run_note`, `delete_run_note`) and `posttrain run note` /
`posttrain run card` expose them.

Views must expose `missing` | `failed` | `unsupported` | `not_run` |
`reused_from_framework` | `incomparable`. No report API picks a production winner.

Serving-capacity views apply project constraints only after reading evidence.
Their versioned calculator selects the highest-throughput measured point that
satisfies context, latency, reliability, and evidence-completeness constraints.
It reports eligibility against the project minimum throughput and may compute
a Pareto set only across runs with the same requirement snapshot,
representative workload/corpus, target, and calculator version.

Each supported job kind has one versioned `JobTelemetryDefinition` owned by
Observatory and describing summary fields, chart series, health rules,
comparison keys, trace sections, and artifact roles. Python, HTTP, report
exports, the custom frontend, and MCP tools consume the same query service.
`get_run_delta` returns projection changes and alerts, not an unbounded stream
of raw provider rows.

## Config layout (illustrative)

```text
<project>/
  .posttrain/
    project.toml           # identity, tracking, optional entry, paths, state policy
    catalog/               # tracked project overlay
      datasets/...
      inference/...
    work_packages/
      screen_contenders.yaml
      train_sft_bootstrap.yaml
      qualify_sft.yaml
    state/                 # ignored scratch/cache/recovery/provider state
  pyproject.toml           # installed project, dependency pins, and optional [tool.posttrain.pack] source selection
  project_entry.py         # optional escape hatch; absent on the happy path
```

Prefer directory name `work_packages/` (not `packages/`) so it does not collide
with Python packages. The framework base catalog is a versioned package
resource; `.posttrain/catalog/` contains project overlays only. Durable
artifacts remain observer/backend values and do not derive identity from
`.posttrain/state/`.

`[tool.posttrain.pack]` may declare sorted `project_packages` and
`source_includes`. The normal single-package project defaults to installing
`.` and snapshots `pyproject.toml`, `src/`, and a declared readme. Monorepos
declare package roots explicitly. These values select code only; the framework
always adds the selected work package, project manifest, overlays, and project
brief as a closed configuration bundle. Repeatable CLI source options may
override the committed values for an experiment, and their selected bytes
become a different package identity. The packer never implicitly copies
`.git/`, `.posttrain/state/`, credentials, model weights, or unrelated
repository contents.

## Validation

Composition validation and detached planning perform only checks that are safe
on the developer machine: immutable references, required seats, selection
types, and cross-seat compatibility. They do not import CUDA backends,
Verifiers, or independently packaged environments. Explicit materialization
commands may install and validate local dependencies. The selected execution
runtime performs native backend and environment activation immediately before
the operation starts.

Before operation side effects, the composition layer or execution runtime
checks:

- required seats present for the job kind
- renderer/tokenizer alignment across model, dataset, inference, env
- execution target compatible with binding claims
- dataset kind matches training kind

Failures are typed validation errors when possible.

## Extensibility (first-party)

| Need | Path |
| --- | --- |
| New model / inference / workload / target | Catalog entry |
| New environment | Publish env package; `EnvironmentBinding` |
| New evaluation plan | Catalog `evaluation` entry |
| New dataset | `data.prepare` → `DatasetSelection` |
| New technique | New job kind + settings type + adapter in `train` |
| New engine | Adapter inside `serve` / `train`; keep request seats stable |
| New tracking backend | Implement writer and reader contracts; pass logical conformance tests |
| New run view / MCP surface | Extend the shared job telemetry definition and normalized view service |

Non-goals: plugin discovery, user-defined job kinds without a package change,
entry-point backend swapping, a generic operator-graph API.

## Non-goals

- universal training config shared by SFT/DPO/GRPO without kind-specific seats
- automatic checkpoint promotion
- project thresholds inside shared evaluation plans
- Trackio as a required dependency of capability packages
- W&B as a required dependency of capability packages
- provider-specific SQL/API calls in Observatory services or consumers
- cross-imports between `train`, `eval`, and `serve`

## Relationship to other docs

| Doc | Role |
| --- | --- |
| [02 · Primitives](./02-primitives.md) | What selections mean |
| [03 · Work and Evidence](./03-work-and-evidence.md) | Packaging and lineage |
| [04 · Framework](./04-framework.md) | Packages and DX |
| **05 · APIs** | Public names and call shapes |
| [06 · Observation](./06-observation-and-lineage.md) | Metrics, traces, artifacts, wiring |

## Reading order

1. [01 · Workflow](./01-workflow.md)
2. [02 · Primitives](./02-primitives.md)
3. [03 · Work and Evidence](./03-work-and-evidence.md)
4. [04 · Framework](./04-framework.md)
5. **05 · APIs**
6. [06 · Observation, Artifacts, and Lineage](./06-observation-and-lineage.md)
