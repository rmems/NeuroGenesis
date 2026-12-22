# Historical telemetry inventory

**All five snapshots are quarantined.** Preserve them for inspection and software
tests. Exclude them and their derivatives from discovery, SAAQ comparisons,
scientific claims and training exports. None has a verified train, validation or
test split. Data licenses and reuse rights are **unknown** for all five, including
the index. The repository contains a [GPLv3 license](../LICENSE) but no
separate data license was identified for these snapshots.

| Tracked snapshot | Data rows | Git bytes | First appearance of these contents |
|---|---:|---:|---|
| [hardware_telemetry.csv](hardware_telemetry.csv) | 2,000 | 85,633 | `488446a` as `telemetry.csv` |
| [snn_latent_telemetry.csv](snn_latent_telemetry.csv) | 2,000 | 119,634 | `1c7032f` as `snn_latent_telemetry.csv` |
| [english_snn_tick_telemetry.txt](english_snn_tick_telemetry.txt) | 10,000 | 408,895 | `1c7032f` as `smoke_test_output.txt` |
| [math_logic_tick_telemetry.txt](math_logic_tick_telemetry.txt) | 10,000 | 409,591 | `aec01cf` as `telemetry_olmoe_math_logic.txt` |
| [corinth_runs/imported_runs_index.csv](corinth_runs/imported_runs_index.csv) | 24 | 4,288 | `47c7b33` |

[telemetry_inventory.toml](telemetry_inventory.toml) gives the full SHA-256
hashes. Each `[[files]]` record uses a repository-relative `path`. The `bytes`
and `sha256` fields cover the exact Git file contents, including the final newline.
The index uses CRLF and the four traces use LF. `sha256_alt_eol` covers the
opposite checkout convention. Row counts exclude CSV headers.

## What the files record

- **Hardware.** Commit `488446a` attributes the file to `gaming-telemetry`.
  The README at that commit describes Resident Evil 4 Remake on “Ship of
  Theseus” with an NVIDIA RTX 5080 and Ryzen 9 9950X. This is a reported
  measurement. The collector revision, sampling method, clock, capture date
  and exact invocation are unverified. If `timestamp_ms` is Unix milliseconds,
  the rows span 2026-04-12 11:09:19.648 to 11:11:12.712 UTC. `gpu_temp_c` and
  `cpu_tctl_c` are in °C, `gpu_power_w` and `cpu_package_power_w` in watts.
  The hardware driver constructs a synthetic firing rate and a power-based
  target. Neither is a measured SNN signal.
- **Latent.** The original `SAAQ_latent_discovery.jl` at `1c7032f` expected
  a `corinth-canal` export. This is its **legacy input**. Today's driver loads
  imported per-run files. All 2,000 `timestamp_ms` values match the hardware
  CSV in order. That alone cannot establish the parent run or generation
  method. `avg_pop_firing_rate_hz` is in Hz. Units for `membrane_dv_dt`,
  the scale or log base of `routing_entropy`, and units for `saaq_delta_q_prev`
  and `saaq_delta_q_target` are unknown. Treat the targets as potential rule
  outputs, with no independent quality measurement.
- **English and math/logic tick logs.** Each line contains `tick` (step number),
  `best_walker` (index) and `elapsed_us` (microseconds, timing scope unknown).
  The math/logic file is the default for `plot_latent_space.jl` and a raster
  test input. The plot labels a historical diagnostic whenever the tick log
  or the optional firing data matches the inventory. Neither filename verifies
  a prompt, checkpoint or exporter.
  For both logs and the latent file, the actual producer revision, host/GPU,
  capture date, run configuration, seeds and measured versus synthetic input
  lineage are unknown.
- **Import index.** Derived metadata for selected `corinth-canal` runs.
  `id`, `model`, `family`, `telemetry_source`, `condition` and `rule` are labels,
  `repeat_idx` is an integer, `blessed` a flag and `import_mode` a list of
  file operations. A source label or flag cannot establish measurement or
  admission. The original selection, import command, time, host and underlying
  run identities beyond those labels are unknown.

## Verification and regeneration

From the repository root, run `julia --project=. test/telemetry_inventory.jl`
to verify the snapshots and quarantine checks. Julia consumers can load the
same digest map without importing the analysis packages.

```julia
include("src/telemetry_inventory.jl")
blocked = TelemetryInventory.quarantine_index()  # lowercase SHA-256 => original path
```

Check both digests before using an input. The [discovery drivers](../README.md#discovery-drivers)
reject matching bytes under any name and reserve the original paths. Gzip inputs
are checked after decompression. Nested compression is refused. A different
digest cannot establish provenance. Crops, joins and other transformations need
independent lineage checks.

There is no verified recipe for regenerating the four traces. For new data, record
the producer and revision, command, host, clock, units, parent hashes, rights
and split assignments. [Importing selected runs](../README.md#importing-corinth-canal-runs)
writes an ignored `corinth_runs/imported_runs_index.local.csv` with additional
path columns. The tracked `imported_runs_index.csv` stays intact.
