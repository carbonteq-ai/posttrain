# Train image-and-text conversations with `train.sft`

This ExecPlan is a living document. The sections `Progress`, `Surprises & Discoveries`, `Decision Log`, and
`Outcomes & Retrospective` must be kept up to date as work proceeds. It follows `docs/templates/PLAN.md` and the
planning rules in `AGENTS.md`.


## Purpose / Big Picture

Today a Posttrain supervised fine-tuning job (`train.sft`) can only learn from text. A project can put an image
inside a conversation, and Posttrain will carry that conversation all the way to the GPU, but the trainer then turns
the conversation into text token ids and throws the image away. The model is trained as if the image had never been
there, and nothing reports it.

After this change a project can select a supervised dataset whose user messages contain images (for example a page
scan plus an instruction, with the assistant's answer as the training target) and a model that declares image input
(Qwen3.5 or Gemma 4). Posttrain trains a LoRA adapter on the image and the text together, records how many images and
image tokens it trained on, and exports an adapter that loads strictly and serves in vLLM. A small Lab qualification
proves it end to end on an 8 GB GPU: the loss falls, the adapter reloads, and the trained model scores clearly worse
when its training images are replaced by blank images, which shows the images were actually used.

This work does not change the frozen product baseline in `docs/post-training/`. `train.sft` keeps its meaning
("starting model, supervised data, `SFTSettings`, update plan, training binding/target"), supervised data stays an
immutable conversation dataset, and model capabilities already declare modalities. Images become a kind of message
content that the existing contracts must stop discarding. If implementation shows that a new job kind or a new
product-level dataset kind is needed, stop and add a narrow amendment under `docs/post-training/` first.

Direct preference optimisation (`train.dpo`), online reinforcement learning (`train.grpo` and relatives), video, and
audio are out of scope. They are listed under "Follow-up work" in `Outcomes & Retrospective` so they are not lost.


## Progress

- [x] (2026-12-11) Audited `main` at `42ba1d90` (release 0.5.1 plus #146) for every place an image is dropped, and
  checked the pinned Verifiers, renderers and TRL forks for image support. Findings are in `Context and Orientation`.
- [x] (2026-12-11) Wrote this plan.
- [x] (2026-12-11) Milestone 1: prototype on CPU with tiny Qwen3.5 and Gemma 4 models built from the pinned configs,
  tokenizers and processors. For both families the renderer's tokens equal the processor's own chat-template ids, the
  renderer's pixel tensors equal a direct call of the pinned image processor, image placeholders are never in the
  loss mask, and a forward pass on a collated batch gives a finite loss that changes when the image is swapped.
- [x] (2026-12-11) Milestone 2: image parts in the supervised data contract (`message_image_parts`,
  `SupervisedExample.image_count`, `SupervisedDataset.modalities`), inline data URLs enforced, round trip through
  materialisation into `data.jsonl` tested.
- [x] (2026-12-11) Milestone 3: pinned processor for the renderer, done in Posttrain without a renderers-fork change
  (see Decision Log); `load_processor` loads it at the variant's revision.
- [x] (2026-12-11) Milestone 4: TRL SFT backend trains on images: multimodal class when the dataset has images, LoRA
  kept on the language model, image tokens never labels, refusal instead of truncation, per-batch pixel tensors in
  `MultimodalSFTCollator`, `train/data/images` and `train/data/image_tokens` metrics. Two real TRL SFT steps on a
  tiny Qwen3.5 with images pass on CPU, and the saved adapter reloads strictly.
- [x] (2026-12-11) Milestone 5 (changed): `run_sft` refuses an image dataset for a model without image capability,
  before anything loads; no planning-time check (see Decision Log). The supervised job-kind profile and lock gain
  torchvision, which both processors need (moved to its own change on 2026-12-14, see Decision Log).
- [x] (2026-12-11) Review fixes: the collator checks placeholder tokens against image features (Qwen3.5 from
  `image_grid_thw` and the processor's merge size, Gemma 4 from `num_soft_tokens_per_image`); image datasets accept
  LoRA updates only; the multimodal tests run for Qwen3.5 and Gemma 4 (19 passed on CPU), train through
  `_sft_arguments` with gradient checkpointing on, and check the language-model-only LoRA rule on Gemma 4 12B's
  `Gemma4UnifiedForConditionalGeneration` layout; the qualification scores answers per example and compares
  true-image with blank-image accuracy.
- [x] (2026-12-11) Gaps from the FCH replication review: images are stored as content-addressed dataset assets
  (data model, materialization, typed builders with `file://` workspace images, packager, lock, runtime
  verification); `drop_rows_over_max_length` backend option; configurable builder timeout. Tests: data 52, execution
  175, execution-pack 56, runtime 51, multimodal train 26 (CPU, both families).
- [ ] FCH replication package (claims-benchmark): built dataset from `carbonteq/fch-cms1500-cms1450-sft-priv`,
  Posttrain built-in `train.sft` with FCH's `qwen3.5-0.8b-vision-sft` settings, for the RTX PRO 6000 when free.
- [x] (2026-12-14) Moved torchvision in the supervised job-kind image to its own change
  (branch `feat/supervised-image-torchvision`), so this one leaves every published image current:
  `posttrain-release check` passes and `images plan` reuses all seven images. Until that change is released, image SFT
  on the supervised image stops with an error that names torchvision.
- [x] (2026-12-14) A runtime test packs two image datasets with the real packager, then verifies and loads them through
  the worker's own seat resolver, using only the job manifest JSON and the package directory.
- [x] (2026-12-15 06:16Z) Extended GPU qualification `multimodal-sft-qualification-r4` passed all nine acceptance checks
  on `carbonteq-ai-workstation.lan` (RTX PRO 6000): images read from a materialized dataset's `assets/`, an in-job
  `asset_root` validation set, two-image examples scored in order against swapped, and one over-long example dropped.
  r3 never started because `pop-os.lan` was unreachable.
- [x] (2026-12-11 09:40Z) Milestone 6: GPU qualification `multimodal-sft-qualification-r2` on `pop-os.lan` (RTX 3070
  Ti, 8 GB) passed all six acceptance checks (see Artifacts and Notes). r1 trained correctly but its script looked for
  the adapter in the wrong folder; r2 is the same run with that fixed.


## Surprises & Discoveries

- Observation: both processors need torchvision, which the supervised job-kind image does not ship.
  Evidence: `AutoProcessor.from_pretrained` for Qwen3.5-0.8B and Gemma 4 E2B at their pinned revisions raises
  `ImportError` without torchvision (Qwen's video processor and Gemma's image processor import it).
  `profiles/supervised.txt` had no torchvision; `online-rl-trl-py312` gets it through `vllm-common.txt`. Adding it and
  running `posttrain-release lock-runtime-dependencies` changes `locks/supervised.lock.txt`, so `posttrain-release
  check` fails until the supervised image is republished.

- Observation: TRL's `SFTTrainer` refuses a plain `torch.utils.data.Dataset`.
  Evidence: TRL fork 1.20.0.dev4, `trl/trainer/sft_trainer.py`: "`train_dataset` must be a `Dataset` or
  `IterableDataset`". Rows stay a Hugging Face `Dataset` with a `multimodal_key` column that the collator resolves.

- Observation: renderer image tensors are NumPy arrays; Gemma 4 returns `pixel_values` shaped (images, patches, dim)
  and `image_position_ids`, Qwen3.5 returns (patches, dim) and `image_grid_thw`. Both concatenate along the first axis.
  Evidence: Milestone 1 prototype, 64x48 PNG: Qwen3.5 `pixel_values` (280, 1536), 70 image tokens; Gemma 4
  `pixel_values` (1, 2520, 768), 266 image tokens.

- Observation: the renderers fork already renders images for training; Posttrain discards the result.
  Evidence: `renderers.build_training_sample` returns `RenderedTrainingSample(token_ids, loss_mask, multi_modal_data,
  mm_token_type_ids)` (carbonteq-renderers 0.1.12.post1.dev4, `renderers/base.py`). For Qwen3.5 and Gemma 4 the
  renderer expands each image into the model's placeholder tokens and puts the processor's per-image output
  (`pixel_values`, `image_grid_thw` or `image_position_ids`) in `multi_modal_data.mm_items["image"]`.
  `packages/train/src/posttrain/train/rendering.py::render_supervised` reads only `token_ids` and `loss_mask`.

- Observation: the renderer loads its image processor by name without a revision.
  Evidence: `Qwen35Renderer._get_processor` calls `transformers.AutoProcessor.from_pretrained(tokenizer.name_or_path)`
  when no processor was passed to its constructor, and `renderers.create_renderer(tokenizer, config, *,
  chat_template_kwargs)` has no way to pass one. Posttrain loads the tokenizer by repository id and revision, so
  `name_or_path` is the bare repository id and the processor would come from the repository's newest revision.

- Observation: Qwen3.5 trains through its text-only class, which has no vision tower.
  Evidence: `load_pretrained_base` uses `AutoModelForCausalLM`; transformers 5.25.1 maps `qwen3_5` to
  `Qwen3_5ForCausalLM`. Gemma 4 maps to `Gemma4ForConditionalGeneration` (and Gemma 4 12B, model type
  `gemma4_unified`, to `Gemma4UnifiedForConditionalGeneration`), which already include the vision tower.

- Observation: a LoRA with `target_modules: all-linear` on the multimodal Qwen3.5 class also adapts the vision tower,
  and vLLM then refuses the adapter when it runs with `language_model_only=True`.
  Evidence: GPU check `lora-names-v035-20261211-r1` (vLLM 0.35.0.post1, Qwen3.5-0.8B): 100 of 472 adapter tensors were
  `visual.*`, and the engine died with "While loading LoRA, expected target modules in {...} but received
  ['visual.blocks.0.attn.proj', ...]". With the vision tower loaded the same adapter served correctly. Every built-in
  Qwen3.5 rollout and evaluation binding sets `text_only: true`, which is `language_model_only=True`.

- Observation: vLLM 0.35 serves adapters saved under either the text-only or the multimodal Qwen3.5 module names.
  Evidence: the same GPU check: adapters named `model.layers.*` and `model.language_model.layers.*` both matched the
  HF+PEFT reference within 0.04 mean log-probability per token, with and without the vision tower, through upstream
  vLLM's `LoRAModelManager._get_text_lora_names`.

- Observation: TRL's `SFTTrainer` refuses a plain `torch.utils.data.Dataset`.
  Evidence: TRL fork 1.20.0.dev4, `trl/trainer/sft_trainer.py`: "`train_dataset` must be a `Dataset` or
  `IterableDataset`". With `skip_prepare_dataset=True` it accepts trainer-ready rows and leaves batching to the
  `data_collator`, which is what Milestone 4 relies on.

- Observation: Verifiers already carries images, as OpenAI `image_url` content parts with base64 `data:` URLs.
  Evidence: carbonteq-ai/verifiers at `b735637e` (0.3.2.dev111) types message content as `str | list[TextContentPart
  | ImageUrlContentPart]` and encodes images with `verifiers.v1.utils.image.image_data_url`. Posttrain's
  `packages/data/src/posttrain/data/adapters/verifiers.py::supervised_from_verifiers` dumps those messages unchanged,
  so a trace-derived supervised dataset already stores its images inline in `data.jsonl`.


## Decision Log

- Decision: store images as content-addressed dataset assets; inline data URLs are an input shape only.
  Rationale: FCH's training split is 3,519 claims and 3.4 GB of page images; as data URLs `data.jsonl` would be about
  4.6 GB, too large to package or to pass through a builder's JSON result. Materialization now writes each image once
  to `assets/<sha256>` and rewrites the part to `posttrain-asset:sha256:<sha256>`; the reference carries the digest, so
  `data.jsonl`'s digest still covers every image. Typed builders write image files into their workspace and refer to
  them with `file://` URLs. The packager copies and verifies the assets, `DatasetPackageLock` records their list
  digest (optional fields, so text packages are unchanged), and the runtime admits exactly the locked files and hashes
  every asset. This follows the asset-bundle design of carbonteq-ai/posttrain#85 with content addressing instead of
  per-dataset paths. It supersedes the earlier decision to keep images inline.
  Date/Author: 2026-12-11, plan author.

- Decision: add `drop_rows_over_max_length` as an SFT backend option, under the name FCH's own job uses.
  Rationale: FCH drops claims whose pages do not fit `max_length` (5+ page claims at native resolution). Without the
  option image examples that do not fit are refused; with it every over-long example, text or image, is left out,
  counted in `train/data/dropped_examples` and listed in an `sft_examples_dropped` event, and a population with
  nothing left fails.
  Date/Author: 2026-12-11, plan author.

- Decision: pass the pinned processor to the renderer from Posttrain, not through a renderers-fork change.
  Rationale: every multimodal renderer class in the pinned fork (Qwen3.5, Qwen3-VL, Gemma 4, Inkling, Kimi K2.5,
  Nemotron 3) already accepts `processor=` in its constructor; only `renderers.create_renderer` lacks the argument.
  `posttrain.train.rendering.create_renderer` builds the renderer as before and, when a processor is given, rebuilds
  the same class with it, refusing a renderer whose constructor takes no processor. This keeps the change inside one
  repository; adding `processor=` to the fork's `create_renderer` can follow without changing behaviour.
  Date/Author: 2026-12-11, plan author.

- Decision: the authoritative modality check lives in `run_sft`; no planning-time check in this change.
  Rationale: the settings advisor's snapshot and the work runner's static checks see model and binding selections but
  not dataset contents, and adding dataset modalities to them means a manifest schema change. `run_sft` checks before
  loading the processor or the model, so an image dataset can never quietly train as text. A planning-time check is a
  follow-up.
  Date/Author: 2026-12-11, plan author.

- Decision: validate image parts only; leave other content part types as they are.
  Rationale: existing datasets may carry part types Posttrain does not know (reasoning or tool parts), and rejecting
  them would break them. Image parts are the ones that must be inline for reproducibility.
  Date/Author: 2026-12-11, plan author.

- Decision: image datasets train LoRA updates only.
  Rationale: QLoRA would quantise the frozen vision tower along with the language model, and a full update would
  train the vision tower; neither is qualified. `run_sft` refuses both before loading anything.
  Date/Author: 2026-12-11, plan author.

- Decision: `train.dpo` refuses preference examples with images instead of silently training on text.
  Rationale: `render_preferences` uses text-only rendering; refusing makes the gap visible until DPO support lands.
  Date/Author: 2026-12-11, plan author.

- Decision: qualify with a script that runs the branch's `run_sft` inside the published online-RL TRL job-kind image.
  Rationale: Lab work packages run on published job images, and the supervised image is not yet republished with
  torchvision. The online-RL TRL image carries the same trainer stack plus torchvision and vLLM, so the qualification
  exercises the real code path and the serving check in one job.
  Date/Author: 2026-12-11, plan author.

- Decision: render images through Posttrain's existing renderer path and batch the renderer's image tensors in a
  Posttrain collator, rather than handing raw messages and images to TRL's `DataCollatorForVisionLanguageModeling`.
  Rationale: Posttrain's contract is that the renderer, not a chat template inside the trainer, decides the exact
  token sequence, so training, rollout and serving agree token for token. The renderers fork already implements the
  image expansion for Qwen3.5 and Gemma 4 and documents parity with the Hugging Face processor. TRL's collator would
  re-tokenise with the processor's chat template and bypass that contract. The earlier draft
  carbonteq-ai/posttrain#85 took the TRL route; it is on TRL 1.9.2 and has not been updated since 2026-08-21.
  Date/Author: 2026-12-11, plan author.

- Decision: images travel inside the dataset's `data.jsonl` as `data:` URLs in OpenAI `image_url` content parts.
  Separate image files, remote `http(s)` URLs and local paths are rejected at validation in this plan.
  Rationale: this is the shape Verifiers already writes and Posttrain already packages, so no change to the job
  packer (`packages/execution-pack/src/posttrain/execution_pack/datasets.py`) or the runtime's dataset check
  (`apps/runtime/src/posttrain_runtime/execute.py`) is needed, and the content digest of `data.jsonl` covers every
  image. Remote URLs would make a job depend on the network and on content that can change. The cost is larger
  `data.jsonl` files (base64 stores about 4 bytes per 3 image bytes); a digest-locked asset bundle like #85's is the follow-up if
  that becomes a problem.
  Date/Author: 2026-12-11, plan author.

- Decision: load the multimodal class only when the supervised dataset contains images, and restrict LoRA to the
  language model in that case.
  Rationale: text-only jobs keep exactly today's class, memory and adapter names. For image jobs the vision tower is
  needed for the forward pass but stays frozen; adapting it would break serving with `text_only: true` bindings (see
  `Surprises & Discoveries`) and is not what the first version needs.
  Date/Author: 2026-12-11, plan author.

- Decision: choose `AutoModelForMultimodalLM` by what the dataset contains, not by model family.
  Rationale: carbonteq-ai/posttrain#146 removed the Gemma 4 family special case because `AutoModelForCausalLM`
  already gives every family its previous class. This plan reintroduces the multimodal class for a different reason:
  an image dataset needs the vision tower, whatever the family. Text-only jobs keep the single generic loader.
  Date/Author: 2026-12-11, plan author.

- Decision: image placeholder tokens are never supervised, and pixel tensors are built per batch.
  Rationale: the renderer's loss mask can mark image placeholders as trainable when an image sits inside a trainable
  message, and predicting those tokens teaches the model nothing. Building pixel tensors per batch keeps host memory
  proportional to the batch instead of the dataset.
  Date/Author: 2026-12-11, plan author.

- Decision: ship torchvision in the supervised image as a separate change.
  Rationale: a job-kind lock that differs from its published image makes every `job pack` from that checkout fail, for
  text jobs too, and republishing is a release step that needs the workstation builder. Nothing else here depends on
  it; `load_processor` names the missing package in the meantime.
  Date/Author: 2026-12-14, plan author.

- Decision: no full FCH replication before merging.
  Rationale: it would measure whether two trainers reach the same claims accuracy, which is a recipe question. The
  extended qualification and the packager-to-runtime test cover this change's own risks. Gemma 4 is tested on CPU with
  tiny models only, and memory on long multi-page inputs is not measured.
  Date/Author: 2026-12-14, plan author.

- Decision: a multimodal example longer than `max_length` is an error, not a truncation.
  Rationale: the current SFT path cuts every sequence at `max_length`. Cutting through an image's placeholder tokens
  leaves the model with a different number of image tokens than image features, which fails or, worse, silently
  misaligns. Refusing keeps the dataset honest; the error names the example and its rendered length.
  Date/Author: 2026-12-11, plan author.


## Outcomes & Retrospective

Nothing implemented yet.

Follow-up work deliberately left out of this plan: image support in `train.dpo` (`render_preferences` uses
`render_ids` and drops images); image support in online RL (`packages/train/src/posttrain/train/backends/trl/
online_rl.py` passes `images=None`, and `packages/environment/src/posttrain/environment/verifiers_conditioning.py`
raises "multimodal context is not qualified by causal-text@1"); evaluation bindings without `text_only` for
image tasks; an images column in the Hugging Face dataset adapter; digest-locked image asset bundles for datasets too
large to inline; video and audio.


## Context and Orientation

Posttrain is a monorepo of Python packages under `packages/` and applications under `apps/`. A `train.sft` job is
planned on the developer's machine, packed into a container image together with its datasets, and executed on a GPU
host. The words below are used throughout.

A supervised example is one conversation plus the indices of the messages the model should learn to produce. It is
`posttrain.data.models.SupervisedExample` in `packages/data/src/posttrain/data/models.py`. Messages are plain JSON
mappings with a `role` and either `content` or `tool_calls`. `content` may already be a list of parts; nothing
checks or uses image parts today. A supervised dataset (`SupervisedDataset`, same file) is an immutable collection
of examples that is materialised once to `data.jsonl` plus `manifest.json` and identified by a content digest.

An image content part is the OpenAI chat format `{"type": "image_url", "image_url": {"url":
"data:image/png;base64,..."}}`. A data URL holds the image bytes in the message itself.

A renderer turns a conversation into token ids for one model family. Posttrain uses the CarbonTeq fork of the
`renderers` package (pinned in `uv.lock` as `carbonteq-renderers` 0.1.12.post1.dev4). For a multimodal model the
renderer also needs the model's processor, the Hugging Face object that resizes an image and converts it into
`pixel_values` and grid or position tensors. When a message contains an image, the renderer inserts the model's
image placeholder tokens (for Qwen3.5 `<|vision_start|>`, N × `<|image_pad|>`, `<|vision_end|>`; for Gemma 4
`<|image>`, N × `<|image|>`, `<image|>`), where N depends on the image size, and returns the processor output for
that image in `multi_modal_data`. It also returns `mm_token_type_ids`, one integer per token: 0 for text, 1 for
image.

The SFT path is:

1. `packages/train/src/posttrain/train/backends/trl/sft.py::run_sft` loads the tokenizer and the trainable model,
   calls `render_supervised`, and builds a Hugging Face `Dataset` whose rows are `example_id`, `input_ids` and
   `labels`. It passes that dataset to TRL's `SFTTrainer` with `dataset_kwargs={"skip_prepare_dataset": True}` and
   `processing_class=tokenizer`, so TRL does no tokenisation of its own.
2. `packages/train/src/posttrain/train/rendering.py::render_supervised` creates the renderer with
   `create_renderer(tokenizer, model, renderer)` and calls `renderers.build_training_sample` per example. It keeps
   `token_ids` and `loss_mask`, truncates both to `max_length`, and returns `RenderedSFTExample(id, input_ids,
   labels, source_length, source_supervised_tokens)`.
3. `packages/train/src/posttrain/train/backends/trl/common.py::load_trainable_model` loads the base through
   `load_pretrained_base` (always `AutoModelForCausalLM`) and wraps it with a PEFT `LoraConfig` whose
   `target_modules` come from the update plan (default `all-linear`).

The model capabilities in `packages/common/src/posttrain/common/models.py::ModelCapabilities.modalities` declare
`("text", "image")` for Qwen3.5 and `("text", "image")` or `("text", "image", "audio")` for Gemma 4, and `("text",)`
for LFM2.5 and the others. Nothing reads this field when planning a job.

The model inputs the trainer must pass, from transformers 5.25.1 (the version `packages/train/pyproject.toml` pins):
`Qwen3_5ForConditionalGeneration.forward` takes `input_ids`, `labels`, `pixel_values`, `image_grid_thw` and
`mm_token_type_ids`, and computes its rotary positions itself from those. `Gemma4ForConditionalGeneration.forward`
(and the 12B `Gemma4UnifiedForConditionalGeneration`) takes `pixel_values`, `image_position_ids` and
`mm_token_type_ids`.


## Plan of Work

The work proceeds in six milestones. Each ends in something a reader can run.

### Milestone 1: prototype the rendered batch on CPU

This milestone proves the approach before any production code changes. Write a throwaway script under
`scripts/prototypes/multimodal_sft_batch.py` (delete it at the end of the plan, or keep it as a documented spike if
reviewers prefer). It builds a tiny Qwen3.5 (one decoder layer, 32 hidden units, one vision block) and a tiny Gemma 4
from config, saves them with a real tokenizer and processor from the pinned Qwen3.5-0.8B and Gemma 4 E2B revisions in
`packages/catalog/src/posttrain/catalog/base/models.yaml`, renders two conversations that each contain one small
generated PNG as a data URL, collates them into one batch, and runs a forward pass with `labels`.

The script must show four things: the rendered token count includes the image placeholders and matches what the
model's own processor produces for the same conversation; `multi_modal_data.mm_items["image"]` holds the tensors
listed in `Context and Orientation`; the forward pass returns a finite loss; and replacing the image with a blank one
changes the loss. It must also show that running the pinned processor directly on the same image gives tensors equal
to the renderer's, because Milestone 4 rebuilds pixel tensors per batch from the processor instead of keeping the
renderer's copies, and that Qwen3.5 computes its image-aware rotary positions from `image_grid_thw` and
`mm_token_type_ids` without Posttrain passing `position_ids`. Record the exact keys and shapes per family in
`Surprises & Discoveries`. If parity with the
processor fails, stop and record why: the collator design depends on it.

### Milestone 2: image content in the supervised data contract

In `packages/data/src/posttrain/data/models.py`, add a validation step to `_freeze_messages` that, when `content` is
a list, accepts only parts of type `text` and `image_url`, and for `image_url` accepts only `data:image/...;base64,`
URLs whose base64 body decodes. Reject `http(s)` URLs and file paths with an error that names the example and says
images must be inlined. Add a read-only property `SupervisedExample.image_count` and
`SupervisedDataset.modalities`, which returns `("text",)` or `("text", "image")`. Record the modalities in the
dataset manifest's metadata when it is materialised (`packages/data/src/posttrain/data/materialization.py`), so job
planning can read them without loading every example. This is metadata, not a schema change, so
`SupervisedDataset.schema_version` stays 1.

Add tests in `packages/data/tests/` for: a valid data URL part is accepted and counted; an `http` URL, a path and an
unknown part type are rejected with clear messages; a text-only dataset reports `("text",)`; and
`supervised_from_verifiers` on a Verifiers trace with an image yields an image dataset.

### Milestone 3: a pinned processor for the renderer

The renderer must receive a processor loaded from the model's pinned revision, never from the repository's newest
revision. This needs a small change in the renderers fork: give `renderers.create_renderer` a keyword-only
`processor` argument that it passes to multimodal renderer constructors (Qwen3.5, Qwen3-VL, Gemma 4, Inkling) and
ignores for text-only ones. Follow `docs/tooling/forks.md`: change the fork, add a regression test there that a passed
processor is used and that no network load happens, update the fork's `CARBONTEQ_FORK.md`, publish a new internal
build with the existing `.github/workflows/publish-renderers-internal.yml` workflow, then update the pin in
`packages/train/pyproject.toml` and `uv.lock` and the consumer page under `docs/tooling/`.

In Posttrain, extend `packages/train/src/posttrain/train/rendering.py::create_renderer` with an optional `processor`
argument and add `load_processor(model, imports)` next to `load_tokenizer` in
`packages/train/src/posttrain/train/backends/trl/common.py`, calling `AutoProcessor.from_pretrained(repo_id,
revision=model.base.revision, trust_remote_code=...)` exactly as `load_tokenizer` does. Only image datasets load a
processor.

Confirm the processor's files reach the job. The TRL backend loads the tokenizer and the model from the Hub by
repository id and pinned revision (`load_tokenizer` and `load_pretrained_base` in
`packages/train/src/posttrain/train/backends/trl/common.py`), so `AutoProcessor.from_pretrained` at the same revision
fetches `preprocessor_config.json` or `processor_config.json` the same way when the job host has network access.
Check the job host's Hugging Face cache and offline settings: if a host runs with `HF_HUB_OFFLINE=1` against a
pre-filled cache (the veRL backend handles that case in `packages/train/src/posttrain/train/backends/verl/worker.py
::_model_path`), the processor files must be in that cache too. Add a test that `load_processor` uses the pinned
revision, and record what the qualification host does in `Surprises & Discoveries`.

### Milestone 4: the TRL SFT backend trains on images

`render_supervised` gains a `processor` argument and returns, per example, the renderer's `mm_token_type_ids`
alongside the ids and labels, plus `image_parts`: the example's image content parts in order. It must not keep the
renderer's pixel tensors. A page image is several megabytes of float tensors, so holding every example's tensors for
a few thousand images would take tens of gigabytes of host memory, once per dataloader worker. The up-front pass
keeps only what is small: token ids, labels, image token flags, lengths and the image parts (the data URLs, which are
already in memory as the dataset). Pixel tensors are produced per batch by the collator, which runs the same pinned
processor on that batch's images. This is deterministic: the processor resizes and normalises with no randomness, so
a batch's tensors are identical however often it is built, and Milestone 1 checks that they equal what the renderer
produced for the same image. Apply the label rule: every token whose `mm_token_type_ids` value is not 0 gets label
-100, even when the message holding the image is a trainable message (an image inside a sampled tool response, for
example), so image placeholder tokens are never supervised. Apply the truncation rule:
when an example has images and its rendered length exceeds `max_length`, raise `ValueError` naming the example, its
rendered length and the limit. Text-only examples keep today's truncation.

In `run_sft`, when the dataset's modalities include `image`:

- load the processor and pass it to rendering;
- load the base through `AutoModelForMultimodalLM` instead of `AutoModelForCausalLM` (both classes are already in
  `framework_imports`'s reach; add `AutoModelForMultimodalLM` and `AutoProcessor` back to the imports);
- restrict LoRA to the language model by setting `LoraConfig(exclude_modules=...)` to a pattern matching every module
  outside the decoder. Find the decoder's path generically with `base.get_decoder()` and `base.named_modules()`, the
  same way for Qwen3.5 (`model.language_model`) and Gemma 4, and keep the update plan's `target_modules` unchanged;
- keep the image tensors out of the Hugging Face `Dataset`, which would store them as nested Python lists. TRL's
  `SFTTrainer` only accepts a Hugging Face `Dataset` or `IterableDataset` (see `Surprises & Discoveries`), so keep
  the rows as today (`example_id`, `input_ids`, `labels`) plus an integer `example_index`, hold the rendered image
  data in a Python list owned by the collator, and pass `SFTTrainer` a new `data_collator` with
  `remove_unused_columns=False` so `example_index` reaches it;
- refuse inside `run_sft` as well as at planning: if the dataset contains images and the model's capabilities do not
  include `image`, raise before loading anything. `run_sft` is where the model class is chosen, so an image dataset
  must never quietly take the text-only path even if a planning check is bypassed;
- write the collator in a new module `packages/train/src/posttrain/train/backends/trl/multimodal.py`. It pads
  `input_ids`, `labels` and `mm_token_type_ids` to the batch's longest sequence exactly as TRL's text collator pads
  `input_ids` and `labels` (check TRL 1.20.0.dev4's `DataCollatorForLanguageModeling` for the pad side and label
  value), runs the pinned processor on the batch's image parts in example order, concatenates their `pixel_values`,
  and stacks `image_grid_thw` (Qwen3.5) or `image_position_ids` (Gemma 4). It never reorders images, because the model
  matches image features to placeholder tokens by order, and it checks that the number of image placeholder tokens in
  the batch equals the number of image features the processor produced.

Text-only datasets must take the existing path byte for byte. Add metrics to `_emit_rendered_profile` for image jobs:
`train/data/images` and `train/data/image_tokens`.

Tests go in `packages/train/tests/test_trl_multimodal.py`, skipped without torch and transformers like the existing
real-model tests in `test_trl_common.py`: rendering an image example returns image token flags and image parts; image
placeholder tokens are never labels, including inside a trainable message; an over-long image example raises; an image
dataset with a text-only model is refused by `run_sft` before any model loads; the collator keeps image order and pads correctly; the multimodal LoRA has no
adapted module outside the decoder; and a two-step SFT run on a tiny Qwen3.5 with one image per example produces a
finite loss and an adapter whose weights all load with `load_peft_adapter`.

### Milestone 5: planning and packaging

In job planning, refuse an SFT job whose dataset modalities are not a subset of the model's
`ModelCapabilities.modalities`, with an error such as "dataset images-v1 contains images, but model
lfm2.5-1.2b-thinking accepts text only". Put the check where the training selection and dataset are first known
together. The settings advisor's static rules in `packages/advisor/src/posttrain/advisor/compatibility.py` are the
natural home, since a rule with severity `error` already blocks launch in
`packages/work/src/posttrain/work/runner.py`, but first verify that the snapshot those rules receive carries the
dataset's manifest metadata. If it does not, put the check in the runner where datasets are resolved. Either way,
`run_sft` keeps its own check from Milestone 4.

No packer change is expected, because images are inside `data.jsonl`. Prove it: pack a small image dataset with the
existing `posttrain` pack path and confirm the packed `data.jsonl` digest equals the materialised one and that the
runtime's `_verify_datasets` accepts it.

### Milestone 6: Lab qualification on an 8 GB GPU

Add a fixture dataset of about 32 generated images under `packages/data/src/posttrain/data/fixtures/` (for example
coloured shapes with the assistant naming colour and shape, so the answer is impossible without the image), a Lab
training selection for Qwen3.5-0.8B with LoRA rank 8 and `max_length` large enough for one small image, and a work
package `apps/lab/.posttrain/work_packages/qwen08b_visual_sft_qualification.yaml`, classified in
`apps/lab/src/posttrain_lab/qualification/gates.toml` like the other qualification packages. Run it on an 8 GB
GPU; Qwen3.5-0.8B in bf16 with the frozen vision tower and a rank-8 adapter fits.

Acceptance for the qualification: training loss falls across 20 steps; `train/data/images` equals the fixture's image
count; the adapter loads with `load_peft_adapter` and contains no `visual.*` tensors; on held-out fixture examples the
trained adapter's mean assistant-token log-probability with the true images is at least 1.0 nat per token higher
than with blank images substituted; and vLLM 0.35 serving the base model without `text_only`, with the adapter, answers
an image prompt from the fixture correctly.


## Concrete Steps

All commands run from the repository root, `posttrain/`.

    uv sync --all-packages --locked --python 3.13
    uv run pytest packages/data/tests -k "image or modalit" -q
    uv run pytest packages/train/tests/test_trl_multimodal.py -q
    uv run ruff check . && uv run pyright && uv run lint-imports

The multimodal train tests need torch, transformers and PEFT. On a machine without the `trl` extra they skip; run
them where the supervised runtime is installed, or on CPU with:

    uv run --with 'torch==2.14.0+cpu' --with 'transformers==5.25.1' --with 'peft==0.22.0' \
      --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
      pytest packages/train/tests/test_trl_multimodal.py -q

Expected after Milestone 4:

    packages/train/tests/test_trl_multimodal.py ......                [100%]
    6 passed

The qualification is submitted like the existing Lab qualification packages; record the run id, GPU, and the
acceptance numbers in `Artifacts and Notes`.


## Validation and Acceptance

The change is accepted when: every new unit test passes, and the multimodal training test would fail against `main`
(there, an image example trains with no image input); a text-only SFT job produces the same rendered token ids,
labels and metrics as before (compare `train/data/*` metrics for an existing text fixture before and after); an image
dataset paired with a text-only model is refused at planning with the message above; and the Milestone 6
qualification meets all five acceptance numbers. Run the full validation ladder from `AGENTS.md` before opening the
pull request.


## Idempotence and Recovery

All code steps are additive and can be re-run. The text-only path does not change, so a partial implementation can
be merged milestone by milestone without affecting existing jobs; until Milestone 5 lands, an image dataset still
trains text-only, exactly as today, so do not announce the feature before then. The renderers fork change is backward
compatible (a new optional argument); if publishing it fails, Posttrain can keep the old pin and Milestone 4 can be
tested with a processor attached through a test-only helper, but it must not merge that way. The qualification run
writes only to its own run workspace and can be repeated with a new run id.


## Artifacts and Notes

Milestone 6, run `multimodal-sft-qualification-r2`, 2026-12-11, `pop-os.lan` (RTX 3070 Ti 8 GB), image
`posttrain-kind-online-rl-trl-py312@sha256:58ff0d4b...` with this branch's `common`, `data`, `environment` and
`train` sources. Qwen3.5-0.8B, LoRA rank 8 on the language model, 48 training images (12 colour-and-shape pairs x 4
renderings), 40 steps of batch 4 in 68 s. Held out: 3 pairs never seen in training, 4 renderings each.

    training loss                 first five steps 0.512 mean -> last five 6.9e-06
    train/data/images             48 of 48 examples
    adapter                       372 tensors, 0 vision-tower tensors, reloads with load_peft_adapter
    held-out answer log-prob      trained, true image -0.00007 nats per example
                                  trained, blank image -10.92
                                  base model, true image -10.72
    vLLM 0.35, image prompts      12 of 12 held-out answers correct ("A red square.", "A green triangle.", ...)
    vLLM 0.35, blank images       0 of 12 ("A grey.", "A white square.")
    vLLM 0.35, language_model_only  adapter loads and generates

The held-out pairs (red square, green triangle, yellow circle) never appeared together in training, so naming both
colour and shape from the image is the only way to score; with a blank image the trained adapter scores no better
than the base model.

Extended qualification, run `multimodal-sft-qualification-r4`, 2026-12-15, `carbonteq-ai-workstation.lan` (RTX PRO 6000),
same image, this branch at `bed067ab`. 72 kept training examples (48 with one image, 24 with two) plus one over-long
example, 60 steps of batch 4 in 51 s; validation on 20 held-out examples (12 with one image, 8 with two).

    training loss                 first five steps 0.358 mean -> last five 1.4e-05
    validation loss               1.100 before training -> 4.2e-05
    train/data/images             96 of 96 images in kept examples
    train/data/dropped_examples   1, and the event names rows/000072, the over-long example
    adapter                       372 tensors, 0 vision-tower tensors, reloads with load_peft_adapter
    held-out answer log-prob      true image -0.0005, blank image -13.84, base model with true image -10.83
    held-out two-image log-prob   images in order -0.0003, images swapped -22.42
    vLLM 0.35                     12 of 12 correct with images, 0 of 12 with blank images; language_model_only loads

Evidence from the audit that motivated this plan, 2026-12-11, `main` at `42ba1d90`:

    rendering.py::render_supervised    keeps sample.token_ids and sample.loss_mask only
    sft.py::run_sft                    Dataset rows: example_id, input_ids, labels; processing_class=tokenizer
    common.py::load_pretrained_base    AutoModelForCausalLM -> Qwen3_5ForCausalLM (no vision tower)
    lora-names-v035-20261211-r1        all-linear adapter on the multimodal class: vLLM language_model_only
                                       refuses visual.* LoRA modules and the engine dies


## Interfaces and Dependencies

At the end of the plan these exist:

In `packages/data/src/posttrain/data/models.py`:

    class SupervisedExample:
        @property
        def image_count(self) -> int: ...

    class SupervisedDataset:
        @property
        def modalities(self) -> tuple[str, ...]: ...   # ("text",) or ("text", "image")

In `packages/train/src/posttrain/train/rendering.py`:

    @dataclass(frozen=True, slots=True)
    class RenderedSFTExample:
        id: str
        input_ids: tuple[int, ...]
        labels: tuple[int, ...]
        source_length: int
        source_supervised_tokens: int
        mm_token_type_ids: tuple[int, ...] | None = None
        image_parts: tuple[Mapping[str, Any], ...] = ()   # OpenAI image_url parts, in order

    def render_supervised(tokenizer, model, dataset, renderer, *, max_length: int,
                          processor: Any | None = None) -> tuple[RenderedSFTExample, ...]: ...

In `packages/train/src/posttrain/train/backends/trl/common.py`:

    def load_processor(model: ModelVariant, imports: dict[str, Any]) -> Any: ...

In the new `packages/train/src/posttrain/train/backends/trl/multimodal.py`:

    MULTIMODAL_KEY = "multimodal_key"   # trainer-row column naming the rendered example ("train:3", "validation:0")
    def decode_image(part: Mapping[str, Any]) -> PIL.Image.Image: ...
    def language_model_exclusion(base: Any) -> str: ...   # regex for LoraConfig.exclude_modules
    class MultimodalSFTCollator:
        def __init__(self, rendered: Mapping[str, RenderedSFTExample], image_processor: Any, pad_token_id: int,
                     model_input_names: Iterable[str]) -> None: ...   # holds token ids and image parts, never pixels
        def __call__(self, rows: list[Mapping[str, Any]]) -> dict[str, torch.Tensor]: ...

Dependencies: carbonteq-renderers gains `create_renderer(..., processor=...)` in a new internal build; TRL stays at
the fork's 1.20.0.dev4 (its `SFTTrainer` accepts a Hugging Face `Dataset` of trainer-ready rows with
`skip_prepare_dataset` and a custom `data_collator`); transformers 5.25 and PEFT 0.22 already provide the multimodal classes and
`LoraConfig.exclude_modules`.


Revision note (2026-12-11): first version, written from the audit of `main` at `42ba1d90`, the Verifiers and
renderers forks, and the vLLM 0.35 adapter-name GPU check. Same day: pixel tensors moved from the up-front render to
the collator (memory), image placeholders excluded from labels, processor files and the advisor snapshot added as
checks, and `run_sft` given its own modality check.
