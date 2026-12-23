# Self-hosted GPU runner — configuration and threat model

This document records the RTX 5080 runner configuration and its trust boundary.

Closes the documentation criterion of #44.

## What runs where

| Job | Workflow | Runner |
|---|---|---|
| `numerical` | `julia.yml` | `ubuntu-latest` |
| `test-cpu` | `julia.yml` | `ubuntu-latest` |
| `test` | `cuda.yml` | Self-hosted RTX 5080, runs native CUDA tests and visual kernels |

Julia CI runs on pull requests, including forks, and on pushes to main.
Once `cuda.yml` is on the default branch, use **Actions → CUDA validation →
Run workflow** with a trusted ref and the workstation runner online. The workflow checks the host
with `nvidia-smi` and requires CUDA.jl to initialize and load the package
extension before executing the three visual kernels.

## Validation before the first merge

GitHub enables manual dispatch after the workflow file reaches the default
branch. To validate earlier, use a disposable checkout of the trusted PR ref
on the RTX 5080 workstation with Julia 1.12.0. Installing CUDA.jl modifies the
checkout's `Project.toml`, so use a checkout reserved for validation.

```bash
set -e
depot_path=$(mktemp -d)
export JULIA_DEPOT_PATH="$depot_path:"
nvidia-smi
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.add(name="CUDA", version=v"6.1.0")'
julia --project=. .github/scripts/validate_cuda_visuals.jl
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Runner registration

| | |
|---|---|
| Name | `Surrogate-Viz-sm120` |
| Labels | `self-hosted, Linux, X64, GPU, julia-cuda, sm120` |
| Mode | persistent — ephemeral is **off**, and should stay off unless a supervisor is running (see below) |
| Supervision | systemd **user** service, `github-runner-surrogate-viz` |
| Working dir | `~/actions-runner/Surrogate_Viz.jl-runner` |

Workflows request `gpu`; the runner registers `GPU`. That is fine — GitHub
states all runner labels are case-insensitive.

Supervision is a *user* service, not a system one, so no root and no `sudo` is
involved:

```bash
systemctl --user status  github-runner-surrogate-viz
systemctl --user restart github-runner-surrogate-viz
journalctl --user -u github-runner-surrogate-viz -f
```

`loginctl` lingering is enabled for the account, so the service survives logout
and starts at boot. `svc.sh install` is deliberately **not** used: it writes a
unit to `/etc/systemd/system` and needs root, which would mean either an
interactive password prompt on every runner operation or a `NOPASSWD` sudoers
rule. Given the shared-host exposure described below, granting passwordless root
to the account that executes CI jobs is not a trade worth making.

### Ephemeral mode is off, and two leftovers can silently switch it back on

**Current state — ephemeral is not in use.** Verified three ways:

| Source | Value |
|---|---|
| `.runner` (note: UTF-8 BOM, read with `utf-8-sig`) | `ephemeral` key absent |
| `gh api …/actions/runners` | `ephemeral` absent / false |
| live unit `ExecStart` | `…/Surrogate_Viz.jl-runner/run.sh` |

**But the machinery to re-enable it by accident is still on disk.** Two
leftovers from the previous configuration sit in the runner directory:

- `run-ephemeral.sh` — a loop that, after every job, deletes `.runner`,
  `.credentials` and `.credentials_rsaparams` and re-registers with
  `--ephemeral`.
- `github-runner.service` — a *system* unit template whose `ExecStart` points at
  that script.

So `sudo ./svc.sh install`, or installing that template by hand, would do two
harmful things at once: silently restore ephemeral mode, and start a second
supervisor competing with the user service that is already running. Neither is
obvious from the command you typed.

**If you are not going to use ephemeral mode, delete both.** They are not
referenced by anything live:

```bash
cd ~/actions-runner/Surrogate_Viz.jl-runner
rm -f run-ephemeral.sh github-runner.service
```

### Why ephemeral was abandoned

The registration was previously created with `--ephemeral`. An ephemeral runner
accepts one job and then de-registers itself; `run-ephemeral.sh` existed to
re-register in a loop, but nothing kept it alive. The result was that after its
last job the runner silently vanished from GitHub while the local `.runner` file
still claimed it was configured — so `config.sh` refused with "already
configured" *and* `config.sh remove` demanded a removal token it could no longer
validate.

Ephemeral mode is worth revisiting only alongside a supervisor that is actually
running, because a clean workspace per job would genuinely narrow the
shared-host exposure described below. It is the supervision, not the mode, that
was missing.

If that state recurs, `--local` is the escape:

```bash
cd ~/actions-runner/Surrogate_Viz.jl-runner
./config.sh remove --local          # clears LOCAL config without contacting GitHub
TOKEN=$(gh api -X POST repos/rmems/Surrogate_Viz.jl/actions/runners/registration-token --jq .token)
./config.sh --url https://github.com/rmems/Surrogate_Viz.jl --token "$TOKEN" \
  --name Surrogate-Viz-sm120 --labels gpu,sm120,julia-cuda --unattended --replace
systemctl --user restart github-runner-surrogate-viz
```

`--labels` takes only the custom labels; `self-hosted,Linux,X64` are added
automatically.

### A job that queues forever looks identical to a broken runner

If no online runner carries every label in a job's `runs-on` list, GitHub keeps
the job **queued for 24 hours** and then cancels it. `timeout-minutes` does not
help: it bounds how long a job may *run*, not how long it may wait. PR #48 is
the worked example — its self-hosted jobs sat queued for exactly 24h00m01s.

So a label typo produces a day-long silent hang, not a fast failure. Verify
labels after any re-registration:

```bash
gh api repos/rmems/Surrogate_Viz.jl/actions/runners \
  --jq '.runners[] | {name, status, labels: [.labels[].name]}'
```

**Do not copy `runs-on` blocks between this repo and `rmems/corinth-canal`.**
They target the same physical machine but spell the architecture label
differently — `sm120` here, `sm_120` there. A copied snippet will never match a
runner and will hang rather than fail.

## Controls that are in place

- **Manual dispatch only.** `cuda.yml` uses `workflow_dispatch`. GitHub
  requires repository write access to dispatch it. Pull requests, pushes, and
  comments do not trigger the GPU jobs. Only select a ref whose code you trust
  to execute on the workstation.

- **Dedicated labels.** GPU jobs select `gpu, sm120, julia-cuda`, which no
  hosted runner carries, so a job cannot land there by accident.

- **Least-privilege token.** `cuda.yml` grants only `contents: read` and
  disables credential persistence in the checkout.
- **Isolated Julia depot.** Each validation job creates its own depot under
  `RUNNER_TEMP` and excludes the runner account's default user depot. Native
  validation uses Julia 1.12.0 and CUDA.jl 6.1.0.

## What is NOT mitigated

These are real, open exposures. They are recorded here rather than omitted,
because a threat model that lists only the controls is misleading.

### The host is shared across repositories with no isolation

`~/actions-runner/` holds **eight** per-repo runner directories
(Surrogate_Viz.jl, corinth-canal, silicon-hdl, blackwell-kernel-lab,
myelin-accelerator, LiquidCortex.jl, Theseus-Quarry, XAIDissect_Viz), all owned
by the same OS user, with several listeners live at once. Jobs run directly on
the host — no container, no user namespace, no per-job sandbox.

Consequently, code executing in **any** job on this machine runs as the account
that owns **every** repository's runner credentials. This includes code you did
not write: a compromised or typosquatted Julia package resolved during
`Pkg.instantiate()`, or a third-party action pinned to a tag its maintainer can
move.

A manually dispatched GPU job runs the selected ref on that shared host.

Related: `corinth-canal-runner/.secrets` is a symlink to the account's real
secrets file, and stale `.credentials.bak.corinth` / `.runner.bak.corinth`
(mode 0644) remain in the bare `~/actions-runner`. Those backups carry the auth
scheme and client id, not the runner's private key — no
`.credentials_rsaparams` backup exists — so they are stale-file hygiene rather
than a leaked identity, but they should be deleted.

Reducing this properly means one unprivileged OS user per runner, or
container-per-job execution. Both are host-level changes outside this
repository.

### There is no branch protection

`branches/main/protection` returns 404 and no rulesets are configured, so **no
check is required to merge** — including `test-cpu` and every security bot.
Merge decisions are entirely human.

Caveat for whoever re-runs this check later: GitHub's branch-protection
sub-endpoints require admin (or owner) permission on the repo, and a 404 from
`branches/{branch}/protection` is what you get both when no protection is
configured *and* when the caller lacks that permission — the response does
not distinguish the two. The finding above was confirmed with an
admin-permission token (`gh api repos/<owner>/<repo> --jq '.permissions'`
showed `admin: true`), so it is conclusive here, but re-running this check
with a lower-privileged token would produce the same 404 for the wrong
reason.

## If you are reviewing a PR that touches `.github/workflows/`

Verify that `julia.yml` keeps both CPU jobs on GitHub-hosted runners and that
`cuda.yml` keeps manual dispatch as its sole trigger. Review changes to
runner labels and token permissions against the controls above.
