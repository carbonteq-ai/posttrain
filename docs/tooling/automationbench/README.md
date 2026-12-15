# AutomationBench

AutomationBench work moved out of the framework on 2026-12-08. The
`../automationbench-posttrain` project, which consumes Posttrain, owns:
the CarbonTeq AutomationBench compatibility fork (`carbonteq-ai/AutomationBench`)
and its consumer page, environment selections, work packages, experiments
and evidence. The page that used to live here is now
`docs/tooling/automationbench-fork-consumer.md` in that project.

The framework keeps one example: the base-catalog environment
`automationbench-zapier-simple-grpo` in
`packages/catalog/src/posttrain/catalog/base/environments.yaml`. It shows how
to select a published external Verifiers environment package
(`environments/automationbench_v1` in `carbonteq-ai/verifiers-environments`).
