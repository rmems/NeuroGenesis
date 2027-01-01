# NeuroGenesis numerical package

Use this isolated Julia 1.12 environment for the first numerical corpus.
The root Surrogate_Viz environment remains available for existing analysis.
No plots, GPU runtime, or symbolic search packages are required here.

The numerical tests include a small offline known-law recovery fixture for
dimensionless subthreshold leaky-integrator dynamics. A closed-form source
generates trajectories with two seeded initial conditions per constant drive.
The fit set uses four drive regimes, while the two outer regimes are held out
as whole groups. The test fits the one-step decay using the fit set and scores
recursive rollouts against the analytic trajectories under the held-out drives.
The fixture records its source digest, seed, Julia version, and sampling
interval. Its time constant is ground truth for evaluation. A future search
should receive only the fit observations. This is a benchmark for known-law
recovery with a fixed time constant, without spikes or resets.

```sh
julia --project=numerical -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
SYNTHETIC_FACTORY=/path/to/synthetic-factory julia --project=numerical numerical/test/runtests.jl
```

The second command and the numerical CI job also check the five oracle-grounded/v1 families against
the [round-one fixtures](https://github.com/rmems/synthetic-factory/tree/d91a019d5cfbd005873c978df619322ac0f34a1d/tests/fixtures/oracle-grounded/golden-r01).
Use that revision for reproducibility. The checked-in manifest digest pins all
ten accepted and rejected payloads. The fixture contains 20 simulations, two
rejections and no publishable rows. It is a migration test only. A matching
digest neither reproduces a measurement nor grants permission to train.

`trial_plan(seed; count=4, round=1)` gives the expected identities in family
then index order, with at most 100 trials per family. IDs are local to a run.
Keep the run seed with the plan. Never split data by round alone because a
new round with the same seed repeats the original scenarios.

## Reference replay

With `SYNTHETIC_FACTORY` set, the test also runs `replay_reference(path)`.
Use a trusted local Git checkout on Linux with Python 3.12+ and Git available.
For Julia 1.12's LibGit2, use Git's default `files` ref format. Checkouts
using `reftable` are unsupported. Keep the checkout unchanged during replay.
The adapter executes that checkout's code. The digest checks for measurement
drift and is not a sandbox. No provider, external runtime, or GPU is needed.

Julia reads the selected checkout's HEAD with LibGit2 and sends that revision
and the ordered plan to a single isolated Python process. Julia checks HEAD
again when the process exits and rejects a changed revision. The adapter
uses the existing reference generator and oracle, validates each verdict and
reproduces each measurement. It records the current commit but leaves dirty
state unknown. Julia compares every other field with the pinned originals,
including the two rejected cases. Neither the original rows nor the source
repo are modified. Replaying the same engine is a migration test, not
independent physical validation.

## Generate a local numerical corpus

```sh
julia --project=numerical numerical/bin/corpus.jl /path/to/synthetic-factory 9127 4 > /tmp/pairs.json
```

The Julia driver first checks all five families against the pinned reference.
It then plans a new seeded run, asks the source generator and oracle to
execute it, and builds paired observations from verified measurements.
The new records must identify the same checkout revision as the live replay.
Use a clean, stationary checkout. Uncommitted edits outside the pinned
measurement modules are not authenticated.
Only a successful command emits the JSON document on stdout. The CLI uses
round 1. The Julia API also accepts a round number.

Each `neurogenesis/pairs-v1` sample preserves the source ID, decimal-string
trial seed, oracle ID and source proposal/result hashes. Recreate the complete
source envelopes with `NeuroGenesis.reference_run(factory, seed; count, round)`
at the recorded source revision. Keep the original Factory generator available.

| Family | Paired observations |
| --- | --- |
| Encoder | Reconstruction vectors in normalized signal units, with encoding names |
| Neuron | Before/after spike times in ms, empty for silence |
| Delay | First arrivals per node in ms, null for no arrival |
| Credit | Synaptic weights before and after the update |
| Memory | Output spike counts at the indicated delay for baseline and cue ablation |

The separate rejected list retains identity and findings only. The document
excludes natural-language questions and proposed answers. It is for offline
research only, with no automatic training, release or hardware claim.
Use the same seed, count, round and checkout to reproduce a run. Keep both
members of each pair together during analysis.

## Training contract v1

The [S02 reader](https://github.com/rmems/synaptic-forger/issues/50) can use
the two files under `numerical/test/fixtures/training-v1/` without Factory.
Only the pinned synthetic example is eligible for an offline Synaptic Forger
smoke test. Validation performs zero updates. No real data, publication or
general training is authorized. The [migration](https://github.com/rmems/synthetic-factory/issues/76)
and [receiver parity](https://github.com/rmems/synthetic-factory/issues/79)
checks above remain independent. A `neurogenesis/pairs-v1` document returns
`research_only` even if someone adds an eligibility flag.

From the repository root with the numerical environment instantiated, run

```sh
julia --project=numerical numerical/bin/training_data.jl generate
julia --project=numerical numerical/bin/training_data.jl generate --restricted
julia --project=numerical numerical/bin/training_data.jl validate numerical/test/fixtures/training-v1/eligible.json
julia --project=numerical numerical/bin/training_data.jl validate numerical/test/fixtures/training-v1/restricted.json
```

Generation writes one document to stdout. Validation writes one verdict.
The expected verdicts in order are exit 0 and exit 1.

```json
{"eligible":true,"reason":"accepted","scope":"synaptic-forger/offline-synthetic-smoke","manifest_sha256":"a5cdad261862831827115abcac65450aa17fde4723acaf89b7615431942b78ba"}
{"eligible":false,"reason":"rights"}
```

The CLI accepts regular files up to 8192 bytes including whitespace.
Other file types return `unsupported_file` and larger files return `too_large`.
Require exactly three top-level keys, `manifest`, `manifest_sha256` and
`rows`. Extra members return `invalid_contract` only after earlier checks pass.
For example, the restricted fixture still returns `rights` with an extra member.

Both documents use `neurogenesis/training-v1`. Hash the ordered `rows` array
and the `manifest` object separately with SHA-256 over compact UTF-8 JSON,
recursively sorted object keys, no trailing newline. Require this encoding
for the whole document apart from surrounding JSON whitespace (space, tab, CR or LF).
The manifest binds the rows via `rows_sha256`. The outer `manifest_sha256` must match
the recomputed digest and the approved pin. The restricted control has
manifest digest `9878a07234f45ca9b6db96707f2bef56dee71162b8ef5b8e9d9e83769b22239f`.
Both have rows digest `1466076cacb993825f50c747eecb971a85a434b26cea5e3932757418c0bde2b8`.
Require explicit eligibility and exact permitted use even with matching hashes.

Generator revision `rmems/NeuroGenesis/bit-recall@1` starts at seed 33.
Train, validation and test own parent seeds 33, 67 and 101 respectively.
Each source pulse-<seed> supplies adjacent windows at ticks 0 and 4.
Each window pairs base and inverted variants in that order. Reject repeated
row IDs and any source, parent seed or pair spanning splits independently.
The validator replays all 12 rows and requires exact fields, order and values.
Changing the generator or admitting additional sources requires a new review
and pin.

Only `input` feeds the model. Each column is one millisecond. The single
channel contains the parent seed's bits from least significant to most
significant, complemented for the inverted variant. Input, target and their
Boolean masks are channels × time (1 × 4). Reset before the first tick of
every row, including each paired variant. Consume all four inputs and score
the previous bit at columns 2–4 only. The masked first target is zero.
Keep identities, seeds, targets and metadata outside features.
No oracle state is present.
