using Pkg

if abspath(PROGRAM_FILE) == @__FILE__
    Pkg.activate(@__DIR__)
    ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")
    ENV["QT_QPA_PLATFORM"] = get(ENV, "QT_QPA_PLATFORM", "offscreen")
end

import Surrogate_Viz as SV
using DataFrames
using Plots

const REPO_ROOT = @__DIR__
const SCRIPT_NAME = basename(@__FILE__)
# This selector is only for historical OLMoE pairs. Current prompt profiles
# have no control condition and must never be relabeled as a pair.
const CAMPAIGN = "baseline_csv"
const MODEL_CHECKS = (
    ("model", "olmoe_baseline", r -> get(r, "model", nothing) == "olmoe_baseline"),
    ("family", "Olmoe", r -> get(r, "family", nothing) == "Olmoe"),
)
include(joinpath(@__DIR__, "scripts", "compare_saaq_common.jl"))

const OUTPUT_DIR = joinpath(REPO_ROOT, "outputs", "olmoe_1b_7b_f16", "dashboards")
const REPORT_PATH = joinpath(OUTPUT_DIR, "saaq1_5_re4_condition_comparison.md")
const PLOT_PATH = joinpath(OUTPUT_DIR, "saaq1_5_re4_condition_comparison.png")

function selected_repeat_idx()
    if !isempty(ARGS)
        return parse(Int, ARGS[1])
    end
    return parse(Int, get(ENV, "REPEAT_IDX", "0"))
end

function blessed_pair(runs::AbstractVector, repeat_idx::Int; manifest_path=SELECTED_RUNS_PATH)
    blessed_runs = matching_runs(runs, repeat_idx)
    isempty(blessed_runs) && error(no_match_report(runs, repeat_idx; manifest_path))

    off_matches = filter(run -> run["condition"] == "baseline", blessed_runs)
    on_matches = filter(run -> run["condition"] == "treatment", blessed_runs)
    length(off_matches) == 1 || error(
        "compare_saaq1_5_baseline_pair.jl: expected exactly 1 baseline run, found " *
        "$(length(off_matches)) among $(length(blessed_runs)) blessed runs " *
        "(repeat_idx=$(repeat_idx)).",
    )
    length(on_matches) == 1 || error(
        "compare_saaq1_5_baseline_pair.jl: expected exactly 1 treatment run, found " *
        "$(length(on_matches)) among $(length(blessed_runs)) blessed runs " *
        "(repeat_idx=$(repeat_idx)).",
    )
    return only(off_matches), only(on_matches)
end

function build_plot(off_df::DataFrame, on_df::DataFrame, joined_df::DataFrame, delta_col::Symbol, entropy_col::Union{Nothing,Symbol})
    default(fontfamily = "Helvetica", legend = :topright, lw = 2.5, size = (1400, entropy_col === nothing ? 900 : 1200), dpi = 180)

    p1 = plot(
        off_df.timestamp_ms,
        off_df[!, delta_col];
        label = SV.pretty_condition("baseline"),
        color = :navy,
        xlabel = SV.pretty_column("timestamp_ms"),
        ylabel = SV.pretty_column(delta_col),
        title = "SAAQ 1.5 Baseline Pair: $(SV.pretty_column(delta_col))",
    )
    plot!(p1, on_df.timestamp_ms, on_df[!, delta_col]; label = SV.pretty_condition("treatment"), color = :crimson)

    p2 = plot(
        joined_df.timestamp_ms,
        joined_df.delta_on_minus_off;
        label = "$(SV.pretty_condition("treatment")) - $(SV.pretty_condition("baseline"))",
        color = :darkgreen,
        xlabel = SV.pretty_column("timestamp_ms"),
        ylabel = "Delta Difference",
        title = "Pairwise Delta Difference",
    )
    hline!(p2, [0.0]; label = "zero", color = :black, linestyle = :dash)

    if entropy_col === nothing
        return plot(p1, p2; layout = (2, 1))
    end

    p3 = plot(
        off_df.timestamp_ms,
        off_df[!, entropy_col];
        label = "$(SV.pretty_column("routing_entropy")) (off)",
        color = :purple4,
        xlabel = SV.pretty_column("timestamp_ms"),
        ylabel = SV.pretty_column(entropy_col),
        title = "Routing Entropy",
    )
    plot!(p3, on_df.timestamp_ms, on_df[!, entropy_col]; label = "$(SV.pretty_column("routing_entropy")) (on)", color = :orange3)

    return plot(p1, p2, p3; layout = (3, 1))
end

function write_report(
    off_run::Dict{String,<:Any},
    on_run::Dict{String,<:Any},
    repeat_idx::Int,
    delta_col::Symbol,
    entropy_col::Union{Nothing,Symbol},
    run_summaries::Vector{Dict{String,Any}},
    pair_summary::Dict{String,Any},
)
    lines = String[]
    push!(lines, "# SAAQ 1.5 RE4 Paired-Run Comparison")
    push!(lines, "")
    push!(lines, "- Repeat index: `$(repeat_idx)`")
    push!(lines, "- Model: `$(off_run["model"])` (`$(off_run["family"])`)")
    push!(lines, "- Telemetry source: `$(off_run["telemetry_source"])`")
    push!(lines, "- Rule: `$(off_run["rule"])`")
    push!(lines, "- Equation source: `outputs/20260414_194227_v2pNMk/pareto_front.csv` (SymbolicRegression discovery)")
    push!(lines, "- Delta column: `$(delta_col)`")
    push!(lines, "- Routing entropy column: `$(entropy_col === nothing ? "not present" : string(entropy_col))`")
    push!(lines, "- Plot: `$(relpath(PLOT_PATH, REPO_ROOT))`")
    push!(lines, "")
    push!(lines, "| Run | Condition | Rows | First ms | Last ms | Mean delta | Max delta | Final delta | Mean entropy | Final entropy |")
    push!(lines, "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    for row in run_summaries
        push!(
            lines,
            "| `$(row["run_id"])` | `$(row["condition"])` | $(row["rows"]) | $(row["first_ms"]) | $(row["last_ms"]) | $(SV.fmt(row["mean_delta"])) | $(SV.fmt(row["max_delta"])) | $(SV.fmt(row["final_delta"])) | $(SV.fmt(row["mean_entropy"])) | $(SV.fmt(row["final_entropy"])) |",
        )
    end

    push!(lines, "")
    push!(lines, "## Pairwise Summary")
    push!(lines, "")
    push!(lines, "| Metric | Value |")
    push!(lines, "| --- | ---: |")
    push!(lines, "| Paired rows | $(pair_summary["paired_rows"]) |")
    push!(lines, "| Mean delta (on - off) | $(SV.fmt(pair_summary["mean_delta_on_minus_off"])) |")
    push!(lines, "| Max abs delta (on - off) | $(SV.fmt(pair_summary["max_abs_delta_on_minus_off"])) |")
    push!(lines, "| Final delta (on - off) | $(SV.fmt(pair_summary["final_delta_on_minus_off"])) |")
    if haskey(pair_summary, "mean_entropy_on_minus_off")
        push!(lines, "| Mean entropy (on - off) | $(SV.fmt(pair_summary["mean_entropy_on_minus_off"])) |")
        push!(lines, "| Final entropy (on - off) | $(SV.fmt(pair_summary["final_entropy_on_minus_off"])) |")
    end

    push!(lines, "")
    push!(lines, "## Imported Inputs")
    push!(lines, "")
    push!(lines, "- `$(relpath(SV.imported_latent_path(off_run), REPO_ROOT))`")
    push!(lines, "- `$(relpath(SV.imported_latent_path(on_run), REPO_ROOT))`")

    open(REPORT_PATH, "w") do io
        write(io, join(lines, "\n"))
        write(io, "\n")
    end
end

function main(; manifest_path=comparison_manifest(), repeat_idx=selected_repeat_idx())
    runs = load_selected_runs(manifest_path)
    off_run, on_run = blessed_pair(runs, repeat_idx; manifest_path)

    off_df = SV.load_latent_df(off_run)
    on_df = SV.load_latent_df(on_run)

    delta_col = SV.detect_delta_column([off_df, on_df])
    entropy_col = SV.maybe_entropy_column([off_df, on_df])

    run_summaries = [
        SV.summarise_run(off_df, off_run, delta_col, entropy_col),
        SV.summarise_run(on_df, on_run, delta_col, entropy_col),
    ]
    joined_df, pair_summary = SV.pairwise_summary(off_df, on_df, delta_col, entropy_col)

    mkpath(OUTPUT_DIR)
    fig = build_plot(off_df, on_df, joined_df, delta_col, entropy_col)
    savefig(fig, PLOT_PATH)
    write_report(off_run, on_run, repeat_idx, delta_col, entropy_col, run_summaries, pair_summary)

    println("Compared blessed OLMoE baseline runs for repeat $(repeat_idx)")
    println("Loaded control-off from $(SV.imported_latent_path(off_run))")
    println("Loaded control-on from $(SV.imported_latent_path(on_run))")
    println("Saved plot to $(PLOT_PATH)")
    println("Saved markdown report to $(REPORT_PATH)")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
