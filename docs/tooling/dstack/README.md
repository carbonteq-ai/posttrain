# dstack

## Consumer path

Developers submitting remote GPU jobs should follow
[getting-started.md](../../getting-started.md) § “Run on dstack”: install
`posttrain[dstack]`, bind the client interpreter and a named protected
credential source in `~/.config/posttrain/config.toml`, and use
`posttrain job run --provider dstack --target …`. This page is the fork/ops
ledger, not that walkthrough.

The client config never owns worker storage. The execution-dstack adapter and
ai-infra Ansible deployment define the worker paths beneath
`/var/lib/posttrain`; this repository's machine config only locates the dstack
client and selects its project.

## Nebius spot release candidate

Use `targets/nebius-h200-141gb-spot` or
`targets/nebius-rtx-pro-6000-96gb-spot`. Each asks for one GPU and at least
160 GB of disk. The hourly GPU bid is capped at USD 2. Storage, other
resources, startup and retries count separately toward an experiment budget.
The RTX PRO 6000 has 96 GB. It is distinct from the RTX A6000.

The published [CarbonTeq dstack component](https://github.com/carbonteq-ai/dstack/commit/2e0fec596b9cb28d654fada5765c5b4f7d81897d)
is pinned at `2e0fec596b9cb28d654fada5765c5b4f7d81897d` for this candidate.
It accepts both uppercase and lowercase USD in the provider's pricing
policy response while preserving the bid and currency checks.
It uses Nebius SDK 0.6.52 and gpuhunt 0.1.27. The SDK interpreter, server,
runner and shim are selected in `../ai-infra`. The framework invokes the
external interpreter and has no dstack SDK pin in its own `uv.lock`.
The previous RunPod release lacks these controls. Keep the optional route
disabled until the live gates below pass on the deployed component.

Follow `../ai-infra/docs/operations/nebius-spot.md`. Supply explicit project
IDs covering all requested regions so the scoped service account can use
project reads without tenant-wide discovery. Set `spot_only: true` and
`spot_max_price_per_gpu: 2.0` on the isolated backend. Require the digest
readiness precondition and store its bearer token in protected credentials.
Create a dedicated spot fleet with zero idle nodes. A default on-demand
fleet produces no matching task plans.

Upgrade all controllers sharing the machine settings first. Add
`nebius_spot_project = "nebius-spot"` and
`nebius_spot_credentials = "nebius-spot"` to the existing
`[providers.dstack]` table. Leave `project` and `credentials` unchanged.
Define `[credentials.nebius-spot]` with `file` pointing to the absolute
path of the separate mode-0600 `ai-infra/.state/dstack/nebius-spot.env`.
It must contain `DSTACK_PROJECT=nebius-spot`, `DSTACK_SERVER_URL` and
`DSTACK_TOKEN` for a non-admin submitter. The SDK can use an optional
`REQUESTS_CA_BUNDLE` on the submitting host. Configure worker runtime
secret names independently in the isolated dstack project.
When tracking with Trackio, provision a project secret named
`TRACKIO_WRITE_TOKEN` in the isolated project. The SDK bridge always
uses this secret reference for Nebius worker jobs. A local tracking
credential remains available to the submitting controller. The ordinary
dstack project's runtime mappings are unchanged.
The project recorded at admission is retained for status, cancellation and
cleanup. The CLI rejects a missing binding, a mixed backend or local execution.
Use a cloud-accessible registry and tracking endpoint. The CarbonTeq job
builder publishes the root by tag under `registry.carbonteq.com/carbonteq/`.
The server checks the exact digest before creating capacity. No LAN worker
mounts, private CA files, managed volumes or warm nodes are used.

Run the isolated tests from the framework root with a prepared dstack
development checkout and the deployment template.

    export POSTTRAIN_DSTACK_TEST_PYTHON="$PWD/../ai-infra/.venv/bin/python"
    export POSTTRAIN_TEST_DSTACK_SOURCE="$PWD/../dstack"
    export POSTTRAIN_TEST_NEBIUS_FLEET="$PWD/../ai-infra/dstack/fleets/nebius-spot-workers.dstack.yml"
    .venv/bin/python -m pytest packages/execution-dstack/tests/test_adapter.py -k nebius -q

The in-process submission tests exercise real plan and apply routes with
synthetic inventory and SQLite. For read-only offer qualification set
`POSTTRAIN_NEBIUS_TEST_ENV` to the protected scoped credentials path and
`POSTTRAIN_NEBIUS_TEST_IMAGE` to a published job reference with its SHA-256
digest. Rerun with `-k nebius_live_plan`. Both native plans must return
eligible offers. Live qualification still requires a budgeted canary on
each GPU, evidence of the effective price and billing class, a successful
worker start and checkpoint readback, and confirmed disposal of the VM,
boot disk and pricing policy. Reconcile ambiguous creation failures by
resource identity before retrying.

Only pre-start capacity waits retry automatically. A spot interruption
can remove all local files. Confirm the writer has exited, inspect the
last remotely complete trainer checkpoint, and start a new run with
`--resume-from-run` and `--checkpoint-step`. An inference adapter alone
cannot restore optimizer, scheduler, RNG or curriculum state. Never launch
a second GPU just to clean a container-local workspace.

## Selection

The local AI infrastructure uses dstack `0.20.29` for SSH-fleet GPU placement
and provider lifecycle. The framework does not recreate its scheduler: durable
framework admission owns research concurrency and retained-evidence release,
while dstack owns offers, placement, startup, cancellation, and worker state.
Optional catalog `placement.instances: [{hostname: …}]` is an exact instance
constraint passed through to dstack; it is not a posttrain admission lock.
Prefer capacity-only
targets (`device_class` / `memory_gb`) unless you need a specific worker — see
[getting-started.md](../../getting-started.md) § “Run on dstack”.

The protected dstack binding sets `capacity_wait_seconds` to 86,400 for the
24-hour capacity-admission window. Training jobs on persistent storage also retry provider-confirmed
interruptions for at most two hours from the first interruption and at most
five recoveries. Neither clock resets after successful provisioning, and
arbitrary runtime errors remain fail-fast. Use `posttrain run queue` to
inspect provider-native waiting independently of `posttrain workers`, which
reports framework admission placements. `posttrain run status RUN_ID` reports
the requested logical target and hostname constraints separately from the
assigned hostname and provider run identity.

A target's GPU count and minimum per-GPU memory are scheduling constraints.
They do not authorize fractional sharing of one physical GPU. Each current SSH
worker advertises one scheduling block, so two one-GPU jobs run concurrently
when both physical workers match; otherwise the unmatched job remains in
dstack's capacity wait. Omit `placement.instances` when any matching worker is
acceptable, and use an exact hostname only when qualification requires that
specific machine.

The last qualified pre-Nebius release used matching CarbonTeq server, runner, and shim from
commit `fcf257da683879bd93d863c1d870ae8b549ff8fb`. It makes live RunPod
discovery authoritative for single-node on-demand GPUs and invalidates cached
offers after provider capacity rejection. The immutable server/component
readback, rolling worker gate, graceful-cancellation canary, live on-demand
A100 plan, and independent preservation of the active cloud GRPO job passed.
This selected release includes regional
failover, bounded retry budgets, and failed-region cooldowns and passed the
immutable release, component, idle-worker rolling, and scheduler-cancellation
gates.
The branch includes exact-host server credential injection and live RunPod GPU
discovery, exact-digest image-readiness admission, a bounded RunPod
provisioning-timeout override for large cold image pulls, and immediate
provider-absence reporting while a Pod is provisioning or running. It also
supports opt-in, per-logical-run RunPod network storage for single-node spot
tasks, including retry reuse, pre-start regional failover, and terminal
cleanup. Runner diagnostics emit environment names only and never values.
Live spot offers are also cross-checked against RunPod's authenticated
per-data-center GPU stock before managed storage is created.
The release also preserves the current core offer-query contract when the
RunPod backend supplies either adjusted or full offers. Production keeps Low
stock eligible as a fallback after High and Medium because RunPod's Low signal
means scarce rather than unavailable; provider create races still use bounded
retry and failed-region cooldown.

Single-node GPU planning must never infer on-demand availability from the
offline hardware catalog. Live discovery applies to both on-demand and spot
requests, while the requested spot policy filters the returned prices. RunPod's
Pod mutation remains final authority because Low stock can disappear between
discovery and creation. An authoritative `SUPPLY_CONSTRAINT` response clears
the provider's filtered-offer cache before the next bounded retry.

## Maintained fork behavior

The fork fixes graceful task cancellation. Upstream resolves
`stop_duration` but the installed and current upstream runner path gives the
application about ten seconds before forced termination. This can kill the
stable post-training runtime while it is finalizing Trackio state or a bounded
checkpoint.

The fork propagates finite and zero values through the server payload, Go
runner deadline, and server container-removal deadline. It rejects `off` for
new task submissions and preserves a 300-second compatibility fallback for
legacy stored jobs. The detailed maintained delta and validation commands are
in `/home/hammad/projects/dstack/CARBONTEQ_FORK.md`.

The same fork also applies server-owned default registry credentials
to an already-qualified image hostname only when that hostname exactly equals
the configured default registry and run-level auth is absent. This supports one
digest-pinned canonical image across LAN and cloud placement without teaching
dstack about R2, mirrors, or split DNS. Prefix, suffix, and port mismatches do
not receive credentials.

Runner diagnostic logs contain environment variable names only, never their
values. This is required for cloud operation because provider, registry, and
tracking credentials can all be present in the job environment.

RunPod pulls and unpacks the job image before its dstack runner becomes
reachable. ai-infra configures the release's optional
`provisioning_timeout_seconds` for the actual-job canary and dstack persists the
resolved value with the provider attempt. Omitting the setting preserves the
upstream 20-minute RunPod default; it is not a task runtime limit and does not
change `max_duration`.

If RunPod removes an interruptible Pod before runner connection, the adapter
now treats provider absence as authoritative and fails that provisioning
attempt immediately. A Pod that still exists without runtime port metadata
continues waiting. Live qualification before promotion waited for
R2 verification with zero Pods, then completed the actual CUDA image on an
A100 in `EUR-IS-1`; the Pod and temporary registry objects were absent after
cleanup.

For single-node spot tasks, ai-infra may configure RunPod `run_storage` with a
Secure Cloud region pool, size, and absolute mount path. Dstack cross-checks
each live offer against RunPod's authenticated per-data-center GPU stock,
rejects regions without reported stock, and ranks `High`, `Medium`, then `Low`
before price and configured order. Only then does it create one
network volume owned by the logical run, injects that generated mount into the
persisted run and job specifications, reuses it across interruption retries,
and schedules it for deletion only when the logical run becomes terminal. A
unique run owner is the fencing boundary. Explicit volumes, services,
multinode tasks, on-demand placement, and other providers keep their existing
behavior. Provider delete failures remain retryable and do not create a false
deleted event or timestamp.

The stock signal is admission evidence, not a capacity reservation. If provider
allocation or volume creation still fails before any Pod has provisioned,
the fork deletes the still-empty volume and reuses its logical row in the
next eligible region. Any provisioning record or attachment closes
that failover path permanently, so checkpoint-bearing storage never moves
between regions. A failed region cools down for ten minutes; when every region
is cooling down, the run waits instead of immediately cycling through them.
The managed mount remains recognizable after dstack persists it into the run
specification, while arbitrary user volumes remain untouched. Rotation counts
only no-capacity failures recorded after the current regional volume became
active, preventing an earlier region's failure from evicting a newly created
replacement.

The infrastructure pool must contain only regions that support RunPod network
volumes. The backend sets `minimum_stock_status: low`, so Low rows remain an
eligible last fallback after High and Medium. Workloads retain their own GPU
and price requirements. The current pool contains only volume-proven zones.
`EUR-IS-2` is deliberately
excluded because a live volume-create probe returned RunPod's authoritative
"does not support network volumes" error.

RunPod can return HTTP 500 after creating a network volume. Provider volume
names are therefore deterministic per logical volume and region. Dstack adopts
an existing exact name before create and performs bounded read-after-error
reconciliation; region and size must match. This makes a delayed provider
result recoverable on the next cooldown visit instead of leaving an unowned
random-suffix volume.

The maintained retry logic stores compact per-event attempt counters and
the first event timestamp on the logical run, independent of pruned submission
rows. Pending retries use the existing 15s, 30s, 1m, 2m, 5m, 10m exponential
base schedule with stable per-run, per-attempt jitter of plus or minus 20
percent. The ten-minute value is the base cap, so the jittered delay is bounded
between eight and twelve minutes once the cap is reached.

The immutable `663974b8` candidate passed the automatic-storage interruption
canary on 2026-08-30. Logical run
`dfed0521-0f75-4773-b86e-38358a19fd98` created one 10 GB volume in
`CA-MTL-3`, lost its first A100 Pod through a direct provider API deletion,
observed a distinct retry after 51.059 seconds, recovered the exact marker from
the same volume, and finished `done`. Dstack then removed both Pods and the
owned volume. The cost estimate was $0.0302 and final provider inventory was
empty.

Qualification r21 additionally proved the framework cleanup boundary for a
successful managed-storage job. Dstack removed the terminal Pod and run-owned
volume; Posttrain then retained seven Trackio artifact records and completed
reconciliation from provider-confirmed volume absence without scheduling an
impossible exact-host cleanup task on the deleted cloud worker.

## Operational configuration

The ai-infra release must:

1. build the server, runner, and shim from one full CarbonTeq fork commit;
2. pin the server image by registry digest;
3. expose versioned runner and shim binaries over trusted internal HTTPS;
4. set `DSTACK_RUNNER_VERSION`, `DSTACK_SHIM_VERSION`, and their download URL
   templates to the same component release;
5. allow dstack component reconciliation to update both retained workers; and
6. retain the existing locked dstack Python client because the patch does not
   change the client protocol; and
7. keep the canonical pull username and password only in protected server
   environment variables alongside the exact canonical registry hostname.

Framework jobs use a bounded stop duration and execute
`posttrain-runtime` without an intermediate shell that swallows signals.
`stop_duration: off` is not part of the supported contract.

## Qualification evidence

Source validation currently proves 83 SQLite-focused Python cases with 21
PostgreSQL variants skipped, all 104 PostgreSQL-enabled cases, and 35
top-level Go executor/schema cases including three schema subtests. Ruff,
Python and Go formatting, and diff checks pass. It does not prove a deployed
release.

The immutable actual-job placement path was requalified on 2026-07-29. DAPO
MTP run `verl-dapo-mtp-fixed-20260729` used
`carbonteq-ai-workstation.lan` while capacity-only serve run
`capacity-concurrency-4090-20260729` was independently assigned to
`pop-os.lan`. dstack reported both healthy instances `1/1` busy concurrently,
and both provider runs finished `done`.

The release gate remains:

- immutable CarbonTeq fork commit and remote;
- server image and runner/shim receipts from that commit;
- a greater-than-ten-second finalizer completing before the configured
  deadline;
- Trackio reporting `cancelled` without recovery mutation;
- exact container removal;
- both GPU workers returning healthy and idle; and
- a normal framework `run reconcile` plus evidence-gated cleanup.

Selected production commit:
`85cab941fb4f8e243c7014c278ea01705f89651e`. The immutable server image and
runner/shim components were deployed together; the protected running job kept
the same run, submission, hostname, and status through the rollout. The idle
Pop!_OS worker passed exact-component and graceful-cancellation gates. A live
read-only offer query then returned Low-stock A100 and RTX PRO 6000 offers from
the configured network-volume-capable region pool without creating a Pod.
