# NeuroGenesis numerical package

Use this isolated Julia 1.12 environment for the first numerical corpus.
The root Surrogate_Viz environment remains available for existing analysis.
No plots, GPU runtime, or symbolic search packages are required here.

```sh
julia --project=numerical -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
SYNTHETIC_FACTORY=/path/to/synthetic-factory julia --project=numerical numerical/test/runtests.jl
```

The second command also checks the five oracle-grounded/v1 families against
the [round-one fixtures](https://github.com/rmems/synthetic-factory/tree/d91a019d5cfbd005873c978df619322ac0f34a1d/tests/fixtures/oracle-grounded/golden-r01).
Use that revision for reproducibility. The checked-in manifest digest pins all
ten accepted and rejected payloads. The fixture contains 20 simulations, two
rejections and no publishable rows. It is a migration test only. A matching
digest neither reproduces a measurement nor grants permission to train.

`trial_plan(seed; count=4, round=1)` gives the expected identities in family
then index order, with at most 100 trials per family. IDs are local to a run.
Keep the run seed with the plan. Never split data by round alone because a
new round with the same seed repeats the original scenarios.
