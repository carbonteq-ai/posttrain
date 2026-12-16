# Run pinned Posttrain jobs on isolated Nebius spot capacity

## Purpose / Big Picture

A researcher can select one H200 or RTX PRO 6000 for a bounded dstack job.
Spot capacity can disappear mid-run. Preserve the GPU choice, bid, image,
model revision and recovery boundary across planning and execution. If no
eligible offer exists, wait within the configured window or fail. This
uses existing placement and artifact contracts from the frozen baseline.

## Progress

- [x] December 14. Added two targets, isolated scheduling, offline revision
  resolution and separate inference and recovery exports.
- [x] December 16. Applied the scoped changes to public framework main at
  `13d15ff1a2e19daf42d167e31fd93935485cc05b`. Bound dedicated credentials
  to the isolated project and tested controller reattachment.
- [x] December 16. Verified the published dstack component and exercised
  plan and submission in an isolated server with synthetic inventory.
- [x] December 16. Verified that Nebius planning and submission use a
  project secret reference even without a machine-level Trackio mapping.
- [ ] Verify deployment receipts, both live offer plans and both budgeted
  canaries before enabling the machine route for general use.

## Surprises & Discoveries

An offline vLLM engine can fail a base lookup even with the pinned model
cached if it resolves the default revision. A default on-demand fleet also
returns no eligible plans for an exclusive spot job. A separate project
alone still reuses the default submitter's token unless the SDK selects a
separate credential file. RTX PRO 6000 has 96 GB and differs from RTX A6000.

## Decision Log

The submitting machine selects the project and scoped credentials. Persist
the project and protected file path in the admission receipt, never the
token. A disposable task cannot reuse a worker's mount or automatically
recover after interruption. Resume explicitly from a complete, remote
trainer checkpoint. Use LoRA projections for inference only.

## Outcomes & Retrospective

The in-process SQLite scheduler returned one qualifying offer for each
profile and accepted both jobs. Tests cover rejection of on-demand offers,
price and identity drift, unrelated host mounts, malformed bindings, and
incomplete credential files even when an ambient token is available.
These tests establish client and scheduler behavior under simulated
capacity. The live deployment and interruption gates remain separate.

## Context and Orientation

Read `docs/post-training/02-primitives.md` through
`06-observation-and-lineage.md` for target, admission, provider, recovery,
and artifact ownership. The catalog is in
`packages/catalog/src/posttrain/catalog/base/targets.yaml`. The machine
binding in `apps/cli/src/posttrain_cli/execution_config.py` selects the SDK
interpreter and separate submitter credentials. See the
[dstack consumer guide](../tooling/dstack/README.md) for exact settings.

## Plan of Work

1. Publish the CarbonTeq dstack component and record the immutable source
   in its `CARBONTEQ_FORK.md`. In that checkout run
   `python -m pytest src/tests/_internal/core/backends/nebius`.
2. Pin the component in the infrastructure repository. Follow its
   `docs/operations/nebius-spot.md` for deployment, component readback,
   scoped project credentials, image readiness and a zero-node fleet.
3. Use `execution_planning.py` and `execution_provider.py` to freeze the
   route. In `packages/execution-dstack/src/posttrain_execution_dstack`,
   check the placement in `adapter.py` and validate the returned plans
   and offers in `sdk_bridge.py`. Use `purge_surface.py` to inspect both
   projects if receipts go missing.
4. In `packages/train/src/posttrain/train/backends/trl/common.py` pass the
   base revision to vLLM and export only adapter and tokenizer files from
   the trainer checkpoint. Preserve all state required for full recovery.

## Concrete Steps

From the framework root with the Python 3.13 environment and TRL extras,
adjust sibling paths for a linked checkout.

    export POSTTRAIN_DSTACK_TEST_PYTHON="$PWD/../ai-infra/.venv/bin/python"
    export POSTTRAIN_TEST_DSTACK_SOURCE="$PWD/../dstack"
    export POSTTRAIN_TEST_NEBIUS_FLEET="$PWD/../ai-infra/dstack/fleets/nebius-spot-workers.dstack.yml"
    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 .venv/bin/python -m pytest packages/execution-dstack/tests packages/catalog/tests apps/cli/tests packages/train/tests -q
    .venv/bin/ruff check .
    .venv/bin/lint-imports
    git diff --check

## Validation and Acceptance

Run the live read-only checks in the consumer guide, then submit bounded
canaries using a published job digest and scoped service credentials.
Verify one GPU, spot billing, price, worker start, direct remote checkpoint
readback and explicit recovery. Verify teardown of VM, boot disk and price
policy. Reconcile actual billed usage against the authorized total.

## Idempotence and Recovery

A pre-start capacity wait may retry within the admission window. After a
spot interruption confirm the original writer has exited, verify the last
complete training checkpoint and use `--resume-from-run` together with
`--checkpoint-step`. Remove both optional binding keys to suspend new
admissions. Retain the credential file for existing receipts and cleanup.

## Artifacts and Notes

Store deployment and billing receipts in protected operator state.
Never commit job payloads, raw trajectories, access tokens or signed URLs.

## Interfaces and Dependencies

`ExecutionTarget` and the existing `DstackExecutionProvider` protocol remain
the public boundary. Use the [published dstack component](https://github.com/carbonteq-ai/dstack/commit/9a741d7527bcca7e7bea193933ea4835a40095a7)
through the infrastructure interpreter. The framework's Python dependency
lock remains unchanged.
