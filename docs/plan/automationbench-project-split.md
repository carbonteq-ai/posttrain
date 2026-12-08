# Move AutomationBench work into its own project

This ExecPlan is a living document. Keep `Progress`, `Surprises & Discoveries`,
`Decision Log` and `Outcomes & Retrospective` current. It follows
`docs/templates/PLAN.md`. A copy lives in the new project at
`docs/plan/automationbench-project-split.md`.

## Purpose / Big Picture

AutomationBench (Zapier business-workflow benchmark) experiments grew inside the
Posttrain framework repository: SDPO/CRSD self-distillation ablations, LFM 2.6B
algorithm comparisons, task manifests, reward/assessment qualification, and
backend-parity gates that used AutomationBench as their workload. The framework
should carry generic capability only. After this change, AutomationBench work
lives in a separate project, `/home/hammad/projects/automationbench-posttrain`
(a new local git repository), that consumes Posttrain as a dependency. In the
framework, the reference lab (`apps/lab`) no longer holds any AutomationBench
gate, work package, catalog overlay, task policy or qualification script.

This does not change the frozen product baseline (`docs/post-training/01-06`).
Those documents mention AutomationBench only as an example workload.

## Progress

- [x] (2026-12-08) Inventory and boundary confirmed with the user: new sibling
  repository; move committed material too; move all AutomationBench gates,
  including backend-parity, changed-weight and precision canaries; move the
  machine-local state data now.
- [x] (2026-12-08) Moved 28 GB of `.posttrain/state` (AutomationBench run payloads,
  replays, feedback audit, reward qualification state, note probe) into the new
  project's `.posttrain/state` by rename on the same disk. Symlinks remain at the
  old `rl/.posttrain/state/<name>` paths so existing scripts and the
  `/tmp/automationbench-feedback-audit.UnWWCn` link keep resolving.
- [x] (2026-12-08) Copied into the new project: 80 work packages, 2 overlays plus the
  entries they need from 4 lab overlays, the environment task policy and its test,
  ~45 qualification scripts and fixtures, 20 committed plans, 351+ research files,
  10 uncommitted plans/notes from the main checkout, the uncommitted fork and
  Verifiers notes, and a snapshot of the 489 runner scripts kept in state.
- [x] (2026-12-08) New project validates against framework main `45013509`:
  catalog valid (214 project entries), 73/80 work packages valid (the other 7 fail
  identically in the framework before the move), project tests 2/2.
- [x] (2026-12-08) Framework: removed the moved material, 80 gates, 22 qualification
  surfaces, 4 lab selections, the AutomationBench smoke job and scenario; lab
  tests and lint pass.
- [x] (2026-12-08) With the user's approval, deleted the 124 copied untracked
  AutomationBench docs from the framework main checkout and reverted its dirty
  `docs/tooling/automationbench/README.md` and `docs/tooling/verifiers/README.md`
  (their notes live in the project's `docs/tooling/`). The `verifiers.py` facet
  edit there was left alone.
- [ ] Switch the project from the pinned framework checkout to the published
  Posttrain 0.5.0 package once 0.5.0's fork pins are pushed and the wheel is on
  pypi.lan (`posttrain.pin`, then `uv lock` in the project).
- [ ] Give the project's qualification-script tests an environment with
  `automationbench_v1`, Verifiers and safetensors (5 test modules need them).
- [ ] Remove the `rl/.posttrain/state` back-links once no session or script uses
  the old paths.
- [ ] Decide whether the base-catalog AutomationBench entries in
  `packages/catalog/src/posttrain/catalog/base/` stay as library examples.

## Surprises & Discoveries

- Every committed AutomationBench work package was a registered lab qualification
  gate, including backend-parity gates that only used AutomationBench as workload.
  The user chose to move all of them.
- The moved work packages also depended on AutomationBench entries in shared lab
  overlays (`verl-vortex-parity.yaml`, `algorithm-qualification.yaml`,
  `precision-qualification.yaml`) and on lab execution targets. The project gets
  copies of exactly the referenced entries; `verl-vortex-parity.yaml` had no other
  users and was removed from the framework.
- The Posttrain 0.5.0 candidate (`3a7b12a2`) is not installable yet: it pins an
  unpublished vLLM fork commit. The project is pinned to framework main
  `45013509` until 0.5.0 publishes.
- Most untracked files in the main checkout already existed, identical or newer, on
  main; the main checkout's branch was behind main.

## Decision Log

- Decision: new sibling repository `automationbench-posttrain`, not the context
  engine repository. Rationale: the engine is a library with its own release;
  the project is experiment configuration and evidence. Date/Author: 2026-12-08, user.
- Decision: move all AutomationBench gates out of the lab, including parity gates.
  Date/Author: 2026-12-08, user.
- Decision: keep generic surfaces in the framework: the Verifiers adapter (and its
  list-valued task facet fix), the base-catalog AutomationBench environment entry,
  the eval program, the fork consumer page `docs/tooling/automationbench/README.md`
  and the fork registry, `scripts/qualification/agentic_benchmark` (rollout
  performance tooling), and the SAMPO multi-run analysis. Date/Author: 2026-12-08, agent.
- Decision: copy files without history; provenance is recorded in the project
  README (framework main `45013509` and the AutomationBench branches).
  Date/Author: 2026-12-08, agent.
- Decision: until 0.5.0 is published, run the project through a clean detached
  framework worktree (`../worktrees/posttrain-automationbench`) via `bin/posttrain`,
  which checks the commit in `posttrain.pin` and refuses a dirty checkout. The
  project package sits at the repository root so the framework's entry loader
  (which puts the project root on `sys.path`) imports it. Date/Author: 2026-12-08, agent.

## Outcomes & Retrospective

The framework lab is free of AutomationBench gates and experiments; the project
runs on its own checkout. Remaining work is listed as unchecked Progress items.

## Context and Orientation

Framework: `/home/hammad/projects/rl` (carbonteq-ai/posttrain). The reference lab
`apps/lab` holds qualification gates (`apps/lab/src/posttrain_lab/qualification/gates.toml`),
work packages and catalog overlays under `apps/lab/.posttrain/`. A Posttrain
project is a directory with `.posttrain/project.toml`; the `posttrain` CLI
discovers it from the working directory.

## Plan of Work / Concrete Steps

Done as recorded in Progress. To repeat validation:

    cd /home/hammad/projects/automationbench-posttrain
    bin/posttrain catalog validate
    for f in .posttrain/work_packages/*.yaml; do bin/posttrain work-package validate "$f"; done
    bin/pytest

    cd /home/hammad/projects/rl   # framework, on the cleanup commit
    uv run ruff check . && uv run pyright && uv run lint-imports
    uv run pytest apps/lab -q -m 'not gpu and not network and not docker'

## Validation and Acceptance

Accepted when the project catalog validates, work packages validate except the 7
pre-existing failures, project tests pass, and the framework lab tests, ruff,
pyright and import contracts pass without AutomationBench material.

## Idempotence and Recovery

The state move is a rename on one filesystem; to undo, remove a back-link and
`mv` the directory back. Framework deletions are one commit; revert it to restore.

## Artifacts and Notes

Inventory and proposal note: the side-session notes folder
`automationbench-project-split-proposal.md`.

## Interfaces and Dependencies

Project entry: `automationbench_posttrain.entry:configure`. Project id:
`automationbench`. Posttrain pin: `posttrain.pin`.
