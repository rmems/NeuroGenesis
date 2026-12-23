# NeuroGenesis

[![Julia CPU CI](https://github.com/rmems/NeuroGenesis/actions/workflows/julia.yml/badge.svg?branch=main)](https://github.com/rmems/NeuroGenesis/actions/workflows/julia.yml)

The [numerical package](numerical/README.md) plans seeded experiments, checks
five Synthetic Factory reference families and produces paired observations
for offline research. It runs independently of the visualization and symbolic
search dependencies. The reference simulators still live in Synthetic Factory.

## Continuous integration

NeuroGenesis uses CPU-first scientific data generation and equation discovery.
Julia CI runs `numerical` and `test-cpu` on GitHub-hosted runners for pull
requests and pushes to main, with no Docker requirement. The numerical suite checks generation and replay
against a pinned Synthetic Factory reference.

When changes affect the optional CUDA backend or visual kernels, or a measured
workload such as batched simulation warrants GPU validation, use **Actions →
CUDA validation → Run workflow** once `cuda.yml` is on the default branch.
Select a trusted ref while the self-hosted RTX 5080 runner is available.
The [runner notes](.github/RUNNER.md#validation-before-the-first-merge) include
commands for validating a trusted checkout before the first merge.

## Surrogate_Viz.jl

Julia-based SymbolicRegression + visualization workbench for
[corinth-canal](../corinth-canal) SAAQ telemetry. Consumes dual-SAAQ CSVs
and tick telemetry emitted by the Rust simulator and produces SR.jl
hall-of-fame discoveries plus paired-run validation dashboards.

> **Status:** corinth-canal is not yet ready. All SAAQ bundles currently
> come from synthetic fixtures under `test/fixtures/bundles/`. Real
> corinth-canal integration will be documented once the pipeline is live.

## Quick Start

```bash
# Install dependencies
julia --project=. -e 'using Pkg; Pkg.instantiate()'

# Run the full test suite
julia --project=. -e 'using Pkg; Pkg.test()'

# Validate a single SAAQ bundle
julia --project=. scripts/validate_saaq_bundle.jl test/fixtures/bundles/successful_synthetic/

# Ingest SAAQ fixtures into normalized CSV tables
julia --project=. scripts/ingest_saaq_bundles.jl test/fixtures/bundles/ /tmp/saaq_normalized/

# Validate a single grok-ozempic bundle
julia --project=. scripts/validate_grok_ozempic_bundle.jl test/fixtures/grok_ozempic/pass/

# Ingest grok-ozempic fixtures into normalized CSV tables
julia --project=. scripts/ingest_grok_ozempic_bundles.jl test/fixtures/grok_ozempic/ /tmp/grok_normalized/
```

## MoE Target Models

Current experimentation targets the following active mixture-of-experts models
(organized by corinth-canal lineup slug from selected_runs.toml). GGUF-style
placeholder directories under `data/` and top-level `outputs/` were removed
as part of the GH#40/MET-115 hygiene cleanup (Grok Build 0.1 model) — only
active slugs under `data/corinth_runs/<slug>/` and `outputs/<slug>/` remain.

| # | corinth-canal slug          | Notes |
|---|-----------------------------|-------|
| 1 | `olmoe_1b_7b_f16`           | (was olmoe_baseline / olmoe-1b-7b placeholder) |
| 2 | `qwen3_moe_iq3_m`           | (was qwen3_moe_i1_iq3_m / qwen3-moe-i1-GGUF placeholder) |
| 3 | `gemma4_26b_a4b_iq4_nl`     | (was gemma-4-26B-A4B-it-UD-IQ4_NL.gguf placeholder) |
| 4 | `deepseek_coder_v2_lite_q6_k_l` | |
| 5 | `llama_3_2_dark_champion_q5_k_m` | |
| 6 | `zaya1_8b_q8_0`             | |
| 7 | `kimi_vl_a3b_q6_k`          | |
| 8 | `marco_nano_base_q8_0`      | (qwen3moe family) |

`glm46v_flash_q8_0` was an unused placeholder (produced no results in current lineup) and was removed.

Select the active model at runtime with the `MODEL` env var, e.g.
`MODEL="qwen3_moe_iq3_m" julia plot_saaq1_5_validation.jl`.

> **Note on terminology (historical):** Older experiments used a `condition_signal`
> (aka heartbeat control) with `baseline` / `treatment` labels. The current sviz
> prompt-profile runs and telemetry do not emit `condition_signal`. Plot/report
> code has been updated accordingly (Grok Build cleanup). Old full_lineup scripts
> remain for historical paired-run analysis only. GGUF placeholders were cleaned in GH#40.

## Project Structure

```
Surrogate_Viz.jl/
├── src/
│   ├── Surrogate_Viz.jl          # Main module: includes, exports, paired-run logic
│   ├── telemetry_inventory.jl    # Historical input checks for discovery scripts
│   ├── backend.jl                # ComputeBackend abstraction (CPUBackend / CUDABackend)
│   ├── kernels.jl                # CPU dispatch targets for compute kernels
│   ├── cuda_backend.jl           # CUDA-backed implementations via runtime loading
│   ├── grok_ozempic.jl           # Grok-ozempic bundle structs, loader, validator
│   └── normalizers/
│       ├── SaaqNormalizer.jl     # SAAQ bundle → DataFrames
│       └── GrokOzempicNormalizer.jl  # Grok-ozempic bundle → DataFrames
├── scripts/
│   ├── validate_saaq_bundle.jl   # Validate a single SAAQ bundle
│   ├── ingest_saaq_bundles.jl    # Walk directory → normalized CSVs
│   ├── build_saaq_dashboard.jl   # Build static HTML dashboard
│   ├── validate_grok_ozempic_bundle.jl  # Validate a single grok-ozempic bundle
│   └── ingest_grok_ozempic_bundles.jl   # Walk directory → normalized CSVs
├── test/
│   ├── runtests.jl               # Full test suite (SAAQ + CUDA + grok-ozempic)
│   └── fixtures/
│       ├── bundles/              # SAAQ synthetic fixture bundles
│       └── grok_ozempic/         # Grok-ozempic synthetic fixture bundles
├── docs/
│   └── validation.md             # Smoke-test commands for CI
├── data/                         # Tracked history alongside ignored local inputs
│   ├── README.md                 # Provenance, units and missing evidence
│   ├── telemetry_inventory.toml  # SHA-256 quarantine inventory
│   ├── hardware_telemetry.csv
│   ├── snn_latent_telemetry.csv  # Legacy latent input
│   ├── english_snn_tick_telemetry.txt
│   ├── math_logic_tick_telemetry.txt
│   └── corinth_runs/
│       ├── imported_runs_index.csv        # Tracked historical snapshot
│       └── imported_runs_index.local.csv  # Generated locally, gitignored
├── outputs/                      # (gitignored) generated dashboards + SR results
│   # Cleaned per GH#40 / MET-115 (Grok Build 0.1 model): GGUF-style dupe
│   # placeholder folders removed (they contained only .gitkeep). Results now
│   # live only under clean slugs matching selected_runs / corinth_runs (e.g.
│   # qwen3_moe_iq3_m/, deepseek_coder_v2_lite_q6_k_l/, etc.).
│   ├── olmoe_1b_7b_f16/
│   │   ├── dashboards/           # created by plot_saaq1_5_validation.jl etc.
│   │   └── sr_results/
│   ├── qwen3_moe_iq3_m/
│   │   ├── dashboards/           # (populated as Qwen hygiene part of #40)
│   │   └── sr_results/
│   ├── gemma4_26b_a4b_iq4_nl/
│   │   ├── dashboards/
│   │   └── sr_results/
│   ├── deepseek_coder_v2_lite_q6_k_l/
│   │   ├── dashboards/
│   │   └── sr_results/
│   ├── llama_3_2_dark_champion_q5_k_m/
│   │   ├── dashboards/
│   │   └── sr_results/
│   ├── zaya1_8b_q8_0/
│   │   ├── dashboards/
│   │   └── sr_results/
│   ├── kimi_vl_a3b_q6_k/
│   │   ├── dashboards/
│   │   └── sr_results/
│   └── marco_nano_base_q8_0/
│       ├── dashboards/
│       └── sr_results/
├── SAAQ_discovery.jl             # Hardware prototype with a synthetic SNN proxy
├── SAAQ_latent_discovery.jl      # Imported per-run latent telemetry
├── SAAQ_quality_discovery.jl     # External quality target from a sweep CSV
├── plot_saaq1_5_validation.jl    # SAAQ 1.5 paired-run validation dashboard
├── plot_latent_space.jl          # Latent space exploration plot
├── compare_full_lineup_saaq1_5.jl
├── compare_saaq1_5_baseline_pair.jl
├── import_corinth_runs.jl
└── Project.toml
```

## Data provenance

The four tracked telemetry files and the import index are **quarantined**.
Keep them out of discovery, SAAQ comparisons, scientific claims and training
exports. See the [data inventory](data/README.md) for sources, units, hashes
and gaps in the historical record. The synthetic bundle fixtures are separate.

[.gitignore](.gitignore) excludes local run directories, `data/selected_runs.toml`
and GGUF checkpoint directory contents. It allows the import index and
`.gitkeep` placeholders. Files directly under `data/` are generally trackable.

## Discovery drivers

Use independently documented inputs. All three drivers reject quarantined
files by content, including renamed copies and LF or CRLF checkouts. Passing
this check does not establish rights or scientific validity.

Run from the repository root after setup. These examples skip the search.
Set `SR_ITERATIONS` to a positive count for regression (default 30).

```bash
TELEMETRY_PATH=/path/to/hardware.csv SR_ITERATIONS=0 julia --project=. SAAQ_discovery.jl
RUN_ID=your_imported_run_id SR_ITERATIONS=0 julia --project=. SAAQ_latent_discovery.jl
QUALITY_CSV=/path/to/sweep.csv SR_ITERATIONS=0 julia --project=. SAAQ_quality_discovery.jl
```

- **Hardware** requires `TELEMETRY_PATH`. It uses `gpu_temp_c` as a synthetic
  firing-rate proxy and builds a target from `gpu_power_w` and
  `cpu_package_power_w`. This exercises the pipeline only. `ROW_LIMIT`
  defaults to 1,000.
- **Latent** reads `latent_telemetry.csv` from [imported runs](#importing-corinth-canal-runs)
  listed in `data/selected_runs.toml`. Use `RUN_ID` or filter by `MODEL`,
  `CAMPAIGN`, `CONDITION`, `REPEAT_IDX`, `TELEMETRY_SOURCE` and `RULE`.
  Without filters it selects every listed run. Fitting `saaq_delta_q_target`
  can reproduce a generating rule without measuring quantization quality.
  Results go to `outputs/<model>/sr_results/<run_id>/`.
- **Quality** reads an external sweep such as the output of
  `grok-ozempic/scripts/grok1_tau_quality_sweep.py`. Defaults are
  `TARGET_COL=reconstruction_cosine` and `FEATURE_COLS=gif_threshold,rms,kurtosis,mean_abs,std`.
  Set `OUT_DIR` to a subdirectory of this checkout's `outputs/`, for example
  `outputs/my-sweep`. Relative paths start at the repository root. The default
  is `outputs/quality_discovery/<csv-stem>/`. Use regular directories and files
  for these results. The driver rejects symbolic links in the output path.

Latent and quality dry runs still write `sr_manifest.json`. Use a fresh
quality output directory because the driver clears any old `pareto_front.csv`.

## Compute Backend

`Surrogate_Viz` supports both CPU and (optional) GPU acceleration via a
compute backend abstraction:

| Backend | Description |
|---|---|
| `CPUBackend()` | Default. Pure-Julia computation on the CPU. |
| `CUDABackend()` | GPU acceleration via CUDA.jl. Falls back to CPU if CUDA is unavailable. |

### CUDA Setup

CUDA is an **optional dependency** — it's never installed unless you explicitly
add it. If you have a CUDA-capable GPU:

```text
using Pkg
Pkg.add("CUDA")
using CUDA
```

Then pass `backend=CUDABackend()` to `summarise_run`, `pairwise_summary`,
or `compute_delta_per_tick`. If CUDA is not installed or not functional, the
CUDA backend automatically falls back to CPU with a warning.

The CUDA-backed path uses runtime loading plus normal Julia dispatch so the core
package remains usable on CPU-only environments while still enabling GPU
acceleration when CUDA is available.

## SAAQ Bundle Ingestion

`Surrogate_Viz.jl` can ingest corinth-canal run bundles directly from
`artifacts/<campaign>/<model>/<telemetry_source>/<condition>/<run_id>/`
directories without needing the old `selected_runs.toml` workflow.

Each bundle contains:

| File | Purpose |
|---|---|
| `run_manifest.json` | Run identity, model, SAAQ rule, telemetry source, router policy |
| `summary.json` | Metrics: ticks completed, latent rows, timing, repeat determinism |

### Validate a single bundle

```bash
julia --project=. scripts/validate_saaq_bundle.jl /path/to/run_dir
```

Exit code 0 means the bundle is valid. Exit 1 means it has errors.

### Ingest a directory tree into normalized CSV tables

```bash
julia --project=. scripts/ingest_saaq_bundles.jl <input_dir> <output_dir>
```

Walks `<input_dir>` recursively, finds all `run_manifest.json` files,
loads each bundle, and writes three CSV files to `<output_dir>/`:

- `runs_table.csv` — one row per run (identity, status, model, SAAQ rule, telemetry)
- `metrics_table.csv` — one row per metric (run_id, name, value, category)
- `warnings_table.csv` — one row per warning (run_id, category, message, severity)

### Build a static HTML dashboard from normalized tables

```bash
julia --project=. scripts/build_saaq_dashboard.jl <normalized_dir> <report_dir>
```

Reads the CSV tables from `<normalized_dir>` and writes:

```
<report_dir>/<yyyy-mm-dd>/
  dashboard.html    # compact HTML dashboard with tables
  summary.md        # markdown summary with run overview table
  runs_table.csv    # (copied)
  metrics_table.csv # (copied)
  warnings_table.csv # (copied)
```

## Grok-Ozempic Bundle Ingestion

`Surrogate_Viz.jl` can ingest grok-ozempic validation report bundles.
Each bundle is a directory containing a `validation.report.json` file.

### Report Schema

The `GrokOzempicReport` struct captures:

| Field | Type | Description |
|---|---|---|
| `status` | `String` | `"PASS"` or `"FAIL"` |
| `source_tensor_count` | `Int64` | Number of source tensors |
| `artifact_tensor_count` | `Int64` | Number of artifact tensors |
| `router_count` | `Int64` | Router count |
| `protected_router_violations` | `Int64` | Protected router violations |
| `protected_norm_violations` | `Int64` | Protected norm violations |
| `expert_association_count` | `Int64` | Expert association count |
| `unknown_unresolved_warning_count` | `Int64` | Unresolved warnings |
| `checksum_coverage` | `String` | Checksum coverage description |
| `source_total_bytes` | `Int64` | Total source bytes |
| `artifact_total_bytes` | `Int64` | Total artifact bytes |
| `byte_accounting_result` | `String` | `"match"` or `"mismatch"` |
| `failures` | `Vector{GrokOzempicFailure}` | Failure entries |
| `warnings` | `Vector{GrokOzempicWarning}` | Warning entries |
| `extra` | `Dict{String,Any}` | Unknown fields preserved as `extra_<field>` |

### Validate a single bundle

```bash
julia --project=. scripts/validate_grok_ozempic_bundle.jl /path/to/bundle_dir
```

### Ingest a directory tree into normalized CSV tables

```bash
julia --project=. scripts/ingest_grok_ozempic_bundles.jl <input_dir> <output_dir>
```

Writes three CSV files to `<output_dir>/`:

- `runs_table.csv` — one row per bundle (status, tensor counts, byte accounting)
- `metrics_table.csv` — one row per metric (bundle_path, name, value, category)
- `issues_table.csv` — one row per failure/warning (bundle_path, issue_category, tensor, message, severity)

### Programmatic API

```text
using Surrogate_Viz

# Load a single bundle
bundle = load_grok_ozempic_bundle("path/to/bundle_dir")

# Validate (non-throwing)
is_valid, errors = validate_grok_ozempic_bundle("path/to/bundle_dir")

# Normalize to DataFrames
runs_df, metrics_df, issues_df = normalize_grok_ozempic_to_tables(bundle)

# Batch: normalize entire directory tree
runs_df, metrics_df, issues_df = normalize_grok_ozempic_dir("path/to/bundles/")
```

## Repo Separation: Surrogate_Viz.jl vs corinth-canal

| Concern                                  | Owner              |
| ---------------------------------------- | ------------------ |
| SNN simulator, SAAQ rules, CSV emission  | `corinth-canal`    |
| Simulator unit/integration tests         | `corinth-canal`    |
| Dual-SAAQ + telemetry schema             | `corinth-canal`    |
| SymbolicRegression.jl driver scripts     | `Surrogate_Viz.jl` |
| Plots / dashboards / exploratory notes   | `Surrogate_Viz.jl` |
| `pareto_front.csv` + PNG artifacts       | `Surrogate_Viz.jl/outputs/` |

**One-way data flow:** imported simulator runs land under
`data/corinth_runs/<model>/` in this repo. Generated artifacts live under
`outputs/<model>/{dashboards,sr_results}/`. Never edit simulator code or
commit raw simulator CSVs from this side.

## Full Lineup Comparison (legacy)

`compare_full_lineup_saaq1_5.jl` is retained for historical "full_lineup"
heartbeat-paired runs (campaign = "full_lineup", control-off vs control-on).
Current selected runs use sviz_* prompt conditions instead. The script
errors early if no matching legacy runs are present (to avoid empty PNGs).
See outputs/full_lineup/ for prior results. (Updated during Grok Build cleanup.)

```
julia --project=. import_corinth_runs.jl
julia --project=. compare_full_lineup_saaq1_5.jl
# outputs/full_lineup/full_lineup_saaq1_5_comparison.md
# outputs/full_lineup/<model_slug>.png  (one per model)
```

## Importing corinth-canal runs

`corinth-canal` remains the producer of SAAQ artifacts under its own
`artifacts/` tree. `Surrogate_Viz.jl` only imports selected runs from
that repo and builds local comparison plots/reports from the imported
files.

The selected baseline runs are listed in `data/selected_runs.toml`.
Import them into deterministic local paths under
`data/corinth_runs/<model>/<telemetry_source>/<condition>/<run_id>/`
with:

```bash
julia import_corinth_runs.jl
```

Imports write `data/corinth_runs/imported_runs_index.local.csv` and leave the
historical `imported_runs_index.csv` intact. They prefer symlinks for the three source files
(`latent_telemetry.csv`, `tick_telemetry.txt`, `summary.json`) and fall
back to copies if symlinks are unavailable. Re-import in overwrite mode
with `FORCE_IMPORT=true julia import_corinth_runs.jl`.

After importing, compare the blessed OLMoE RE4 SAAQ 1.5 paired-run
baseline for repeat `0` with:

```bash
julia compare_saaq1_5_baseline_pair.jl
```

This writes a compact PNG plus markdown summary under
`outputs/olmoe_1b_7b_f16/dashboards/`.

## Tests

Run the test suite from the repo root:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using Pkg; Pkg.test()'
```

Tests cover the `Surrogate_Viz` module's shared utilities — import paths,
telemetry column detection, paired-run comparison mechanics, bundle
loading, normalization, compute backend abstraction, and number
formatting — using synthetic neutral-paired-run fixtures. No simulator
data or condition-specific behavior is required.

### Test coverage

| Test set | What it covers |
|---|---|
| Module exports | All public names are exported |
| `fmt`, `to_float64_vec`, `to_int_ms` | Utility functions |
| `detect_delta_column`, `maybe_entropy_column` | Column detection |
| `summarise_run`, `pairwise_summary` | Paired-run mechanics (CPU backend) |
| Path validation | Traversal rejection, absolute-path rejection |
| `SaaqBundleLoader` | Bundle loading, validation, missing/extra fields |
| `SaaqNormalizer` | Normalization to DataFrames, directory ingestion |
| `ComputeBackend` | CPUBackend / CUDABackend types, `has_cuda()` |
| `compute_delta_per_tick` | CPU backend delta computation |
| CUDA path (if available) | GPU ↔ CPU parity checks |
| `GrokOzempic` | Bundle loading, validation, all 4 fixture types |
| `GrokOzempicNormalizer` | Normalization, directory ingestion |
