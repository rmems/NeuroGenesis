# Validation Commands

This file collects exact smoke-test commands for CI, contributors, and PR verification.

All commands assume the working directory is the repo root (`Surrogate_Viz.jl/`).

## 1. Install Dependencies

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## 2. Run Full Test Suite

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

Expected: all tests pass including SAAQ bundle, compute backend, and grok-ozempic tests.

## SAAQ Bundle Smoke Tests

### Validate a single SAAQ fixture bundle

```bash
julia --project=. scripts/validate_saaq_bundle.jl test/fixtures/bundles/successful_synthetic/
# Expected: exit code 0, prints run details

julia --project=. scripts/validate_saaq_bundle.jl test/fixtures/bundles/skipped_run/
# Expected: exit code 0

julia --project=. scripts/validate_saaq_bundle.jl test/fixtures/bundles/failed_run/
# Expected: exit code 0 (failed bundles are valid bundles, just with failed status)

julia --project=. scripts/validate_saaq_bundle.jl test/fixtures/bundles/nonexistent/
# Expected: exit code 1, error message
```

### Ingest all SAAQ fixture bundles → normalized CSVs

```bash
julia --project=. scripts/ingest_saaq_bundles.jl test/fixtures/bundles/ /tmp/saaq_normalized/
# Expected: writes runs_table.csv, metrics_table.csv, warnings_table.csv under /tmp/saaq_normalized/
# 7 runs ingested, including synthetic_fallback_run with one warning
```

By default, ingest logs each load error, lists the count and paths of skipped
bundles, and writes the remaining runs. Use `--strict` before the two paths
(or `normalize_bundles_dir(input_dir; strict=true)` in Julia) to fail before
writing tables if any bundle cannot load. A valid bundle with a `failed` or
`skipped` run status still loads in strict mode.

### Build dashboard from normalized SAAQ fixtures

```bash
julia --project=. scripts/build_saaq_dashboard.jl /tmp/saaq_normalized/ /tmp/saaq_reports/
# Expected: writes dashboard.html, summary.md, runs_table.csv, metrics_table.csv,
#           warnings_table.csv under /tmp/saaq_reports/<yyyy-mm-dd>/
```

Both reports should show one warning for `synthetic_fallback_run`. The HTML
heatmap counts runs across all statuses by model, telemetry provenance and
sviz prompt profile. It uses `condition`, then the normalized `extra_condition`,
then `prompt_profile` (for example, `math_logic` maps to `sviz_math_logic`).
Runs without a recognized profile stay in the summary and are omitted from
the heatmap. This view supersedes the historical paired delta heatmap from GH#25.

### Check historical comparison diagnostics

```bash
julia --project=. compare_saaq1_5_baseline_pair.jl
julia --project=. compare_full_lineup_saaq1_5.jl
```

Both scripts require historical `baseline` and `treatment` runs. In a fresh
checkout without a local `data/selected_runs.toml`, each reads the
[example manifest](../scripts/selected_runs.template.toml) for diagnostics
and exits with code 1. The report lists the filters and the observed
`sviz_math_logic`, `sviz_rust_syntax` and `sviz_english_snn` conditions.
These prompt profiles have no control pair, so neither script writes a plot.

## Grok-Ozempic Bundle Smoke Tests

### Validate a single grok-ozempic fixture bundle

```bash
julia --project=. scripts/validate_grok_ozempic_bundle.jl test/fixtures/grok_ozempic/pass/
# Expected: exit code 0, prints report details (status=PASS, 770 tensors, 0 failures)

julia --project=. scripts/validate_grok_ozempic_bundle.jl test/fixtures/grok_ozempic/fail/
# Expected: exit code 0, prints report details (status=FAIL, 3 failures, 2 warnings)

julia --project=. scripts/validate_grok_ozempic_bundle.jl test/fixtures/grok_ozempic/warnings_only/
# Expected: exit code 0, prints report details (status=PASS, 2 warnings)

julia --project=. scripts/validate_grok_ozempic_bundle.jl test/fixtures/grok_ozempic/missing_optional/
# Expected: exit code 0, prints report details (status=PASS, defaults for omitted fields)

julia --project=. scripts/validate_grok_ozempic_bundle.jl test/fixtures/grok_ozempic/nonexistent/
# Expected: exit code 1, error message
```

### Ingest all grok-ozempic fixture bundles → normalized CSVs

```bash
julia --project=. scripts/ingest_grok_ozempic_bundles.jl test/fixtures/grok_ozempic/ /tmp/grok_normalized/
# Expected: writes runs_table.csv, metrics_table.csv, issues_table.csv under /tmp/grok_normalized/
# 4 bundles ingested (pass, fail, warnings_only, missing_optional)
```

## Fixture Coverage

### SAAQ Fixtures

| Fixture | Run Status | Coverage |
|---|---|---|
| `successful_synthetic/` | `synthetic` | Complete manifest + summary |
| `skipped_run/` | `skipped` | Missing metrics (ticks_completed=0) |
| `failed_run/` | `failed` | error field set, validation_status=failed |
| `missing_optional/` | `real` | Many optional manifest fields absent |
| `unknown_extras/` | `real` | Unknown extra fields in manifest + summary.metrics |
| `synthetic_smokescreen/` | `synthetic` | Full fixture with model_slug, repeat_idx/count |
| `synthetic_fallback_run/` | `real` | Completed with fabricated telemetry and one warning in `warnings.jsonl` |

### Grok-Ozempic Fixtures

| Fixture | Status | Coverage |
|---|---|---|
| `pass/` | `PASS` | Complete report, 770 tensors, byte match, no failures/warnings |
| `fail/` | `FAIL` | 3 failures (missing_tensor, router_policy_violation, shape_mismatch), 2 warnings |
| `warnings_only/` | `PASS` | 2 unresolved expert projection warnings, no failures |
| `missing_optional/` | `PASS` | Omitted optional fields (source_tensor_count, source_total_bytes, etc.) |

## What Is Real vs Synthetic

Use `telemetry_provenance(telemetry_source)` to classify the numbers in a run.
The normalizer writes this classification to `runs_table.csv` and sets
`telemetry_measured` to true only for `measured`.

| `telemetry_provenance` | Meaning |
|---|---|
| `measured` | The producer reports reading a CSV named by `csv_<stem>` with a nonempty stem. |
| `synthetic` | The producer deliberately generated the telemetry. |
| `synthetic_fallback` | The requested telemetry was unavailable, so the producer fabricated a replacement. |
| `unknown` | The source is absent, empty or unrecognized, including a bare `csv_`. |

`run_status` describes execution. For example, `synthetic_fallback_run` has
`validation_status = "completed"` and no error, so its `run_status` is `real`.
Its `telemetry_source` is `synthetic_fallback`, so the numbers are fabricated.
All seven fixtures are test data, including those that simulate a measured source.

## Notes

- **corinth-canal is not yet ready.** All SAAQ bundles come from synthetic fixtures
  under `test/fixtures/bundles/`. Real corinth-canal integration will be documented
  once the pipeline is live.
- Optional `warnings.jsonl` contains one JSON object per nonblank line with
  `message` and optional `category`, `tensor_name` and `severity` (default `info`).
  A malformed record fails the bundle load and identifies the file and line.
- `artifacts.json` is defined in the schema but not emitted. Artifact references
  are not yet supported in this ingestion layer.
- Unknown manifest and metrics fields are preserved in the `extra` dict on each struct
  and exposed as `extra_<field>` columns in the runs/metrics tables.
- Grok-ozempic bundles only read embedded `failures`/`warnings` arrays in
  `validation.report.json`. Sidecar files (`validation.failures.json`,
  `validation.warnings.json`) are not yet supported.

## Sourcery finding (LIM-1441)

The 2026-12-17 `Manifest.toml` secret alert is a **false positive**. Julia
records dependency source trees with `git-tree-sha1` in the tracked
[`dev/Manifest.toml`](../dev/Manifest.toml). The flagged hash identifies
package contents and grants no access. No credential rotation is needed.
