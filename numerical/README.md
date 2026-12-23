# NeuroGenesis numerical package

Use this isolated Julia 1.12 environment for the first numerical corpus.
The root Surrogate_Viz environment remains available for existing analysis.
No plots, GPU runtime, or symbolic search packages are required here.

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
