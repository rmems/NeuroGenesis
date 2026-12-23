#!/usr/bin/env julia
# ingest_saaq_bundles.jl
# Walk a directory tree of corinth-canal run bundles, load each one,
# and write normalized CSV tables to the output directory.

using Pkg

# Only take over the active project when run as a script. Activating at load
# time would switch the caller's project out from under them if this file is
# ever `include`d (e.g. by a test).
if abspath(PROGRAM_FILE) == @__FILE__
    Pkg.activate(joinpath(@__DIR__, ".."))
end

import Surrogate_Viz as SV
using CSV
using DataFrames

function usage(io::IO)
    println(io, "Usage: julia --project=. scripts/ingest_saaq_bundles.jl [--strict] <input_dir> <output_dir>")
    println(io, "")
    println(io, "  Walks <input_dir> recursively, finds all run_manifest.json files,")
    println(io, "  loads each bundle, and writes normalized CSV tables to <output_dir>/.")
    println(io, "  --strict stops before writing tables if any bundle failed to load.")
end

function main(args=ARGS)
    if !isempty(args) && args[1] in ("--help", "-h")
        usage(stdout)
        exit(0)
    end

    strict = "--strict" in args
    paths = filter(!=("--strict"), args)
    if length(paths) != 2
        usage(stderr)
        exit(1)
    end

    input_dir, output_dir = paths

    if !isdir(input_dir)
        println(stderr, "Error: input directory not found: $(input_dir)")
        exit(1)
    end

    println("Ingesting bundles from: $(input_dir)")
    println("Writing output to:      $(output_dir)")

    runs_df, metrics_df, warnings_df = SV.normalize_bundles_dir(input_dir; strict)
    mkpath(output_dir)

    runs_path = joinpath(output_dir, "runs_table.csv")
    metrics_path = joinpath(output_dir, "metrics_table.csv")
    warnings_path = joinpath(output_dir, "warnings_table.csv")

    CSV.write(runs_path, runs_df)
    CSV.write(metrics_path, metrics_df)
    # A standalone carriage return in a warning otherwise starts a new CSV row.
    CSV.write(warnings_path, warnings_df; quotestrings=true)

    println("✓ Ingested $(nrow(runs_df)) runs")
    println("  runs_table.csv:     $(runs_path)")
    println("  metrics_table.csv:  $(metrics_path)")
    println("  warnings_table.csv: $(warnings_path)")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
