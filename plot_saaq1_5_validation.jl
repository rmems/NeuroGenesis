using Pkg

if abspath(PROGRAM_FILE) == @__FILE__
    Pkg.activate(@__DIR__)
    ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")
    ENV["QT_QPA_PLATFORM"] = get(ENV, "QT_QPA_PLATFORM", "offscreen")
end

using CSV
using DataFrames
using Plots
import Dates
import Random
import Surrogate_Viz
const SV = Surrogate_Viz
include(joinpath(@__DIR__, "src", "telemetry_inventory.jl"))

const HARDWARE_CHANNELS = (:gpu_temp_c, :gpu_power_w, :cpu_tctl_c, :cpu_package_power_w)
const LATENT_CHANNELS = (:avg_pop_firing_rate_hz, :routing_entropy)
const TICK_FIELDS = ("tick", "best_walker", "elapsed_us")

# Sourced from the label registry rather than retyped. Previously this list and
# compare_full_lineup_saaq1_5.jl's MODEL_ORDER were byte-identical copies of
# MODEL_DISPLAY's key set, so the GH#40/MET-115 slug rename (dropping GGUF
# placeholder names) had to be applied by hand in three places.
const MODELS = SV.KNOWN_MODEL_SLUGS

function model_name()
    m = get(ENV, "MODEL", MODELS[1])  # default olmoe-1b-7b
    m in MODELS || @warn "Unknown MODEL=$(m); expected one of $(MODELS)"
    return m
end

function default_dashboard_path()
    stamp = Dates.format(Dates.now(), "yyyymmdd_HHMMSS")
    suffix = Random.randstring(6)
    dir = joinpath(@__DIR__, "outputs", model_name(), "dashboards", string(stamp, "_", suffix))
    mkpath(dir)
    return joinpath(dir, "saaq1_5_validation_dashboard.png")
end

# NOTE (Grok Build 0.1 model, GH#40 / MET-115 hygiene cleanup):
# Old flat data/<model>/ placeholder dirs were deleted. Active telemetry lives
# under data/corinth_runs/<slug>/csv_re4_path_tracing_telemetry/sviz_*/<run_id>/...
# Always prefer explicit paths for current sviz runs. The defaults below now
# error with guidance if no args provided (addresses bot feedback on broken defaults).
function latent_input_path()
    if length(ARGS) >= 1
        return ARGS[1]
    end
    error("No latent telemetry path provided as first argument.\n" *
          "Post GGUF placeholder cleanup (see plan and GH#40/MET-115), use explicit path e.g.\n" *
          "data/corinth_runs/<slug>/csv_re4_path_tracing_telemetry/sviz_math_logic/<run_id>/latent_telemetry.csv\n" *
          "Old data/<model>/snn_latent_telemetry.csv paths no longer exist.")
end

function tick_input_path()
    if length(ARGS) >= 2
        return ARGS[2]
    end
    error("No tick telemetry path provided as second argument.\n" *
          "Post GGUF placeholder cleanup (see plan and GH#40/MET-115), use explicit path e.g.\n" *
          "data/corinth_runs/<slug>/csv_re4_path_tracing_telemetry/sviz_math_logic/<run_id>/tick_telemetry.txt\n" *
          "Old data/<model>/tick_telemetry.txt paths no longer exist.")
end

output_path() = length(ARGS) >= 3 ? ARGS[3] : default_dashboard_path()

function numeric_reading(raw)
    value = raw isa AbstractString ? tryparse(Float64, raw) : raw
    return SV.is_finite_visual(value) ? Float64(value) : missing
end

function load_latent_data(path::AbstractString)
    bytes = TelemetryInventory.telemetry_bytes(path)
    historical = TelemetryInventory.historical_source(path, bytes)
    df = CSV.read(bytes, DataFrame)
    required = [:timestamp_ms, LATENT_CHANNELS...]
    absent = setdiff(required, propertynames(df))
    isempty(absent) || error("Missing required latent columns in $(path): $(join(absent, ", "))")
    nrow(df) > 0 || error("No latent rows found in $(path)")
    all(t -> t isa Real && !(t isa Bool) && isfinite(t), df.timestamp_ms) ||
        error("Expected finite numeric timestamp_ms values in $path")

    # A single non-numeric token can make CSV infer strings for a whole column.
    delta = SV.detect_delta_column([df])
    for channel in (delta, LATENT_CHANNELS..., HARDWARE_CHANNELS...)
        hasproperty(df, channel) || continue
        raw = df[!, channel]
        readings = numeric_reading.(raw)
        invalid = count(ismissing, readings) - count(ismissing, raw)
        if invalid > 0
            kind = channel in HARDWARE_CHANNELS ? "hardware" : "latent"
            channel == delta && (kind = "target")
            @warn "Invalid $kind readings treated as missing" invalid channel path
        end
        df[!, channel] = readings
    end

    sort!(df, :timestamp_ms)
    metadata!(df, "historical_source", historical; style=:note)
    return df
end

function tick_fields(line)
    fields = Dict{String,String}()
    for token in split(line)
        parts = split(token, '='; limit=2)
        length(parts) == 2 || continue
        key, value = parts
        haskey(fields, key) && return nothing
        fields[key] = value
    end
    required = map(TICK_FIELDS) do key
        raw = get(fields, key, "")
        occursin(r"^[0-9]+$", raw) ? tryparse(Int, raw) : nothing
    end
    any(isnothing, required) && return nothing
    return required, fields
end

function load_tick_data(path::AbstractString)
    ticks = Int[]
    best_walkers = Int[]
    elapsed_us = Int[]
    hardware = NamedTuple{HARDWARE_CHANNELS}(Union{Missing,Float64}[] for _ in HARDWARE_CHANNELS)

    bytes = TelemetryInventory.telemetry_bytes(path)
    historical = TelemetryInventory.historical_source(path, bytes)
    invalid = 0
    skipped = 0
    for line in eachline(IOBuffer(bytes))
        isempty(strip(line)) && continue
        parsed = tick_fields(line)
        if isnothing(parsed)
            skipped += 1
            continue
        end
        (tick, walker, elapsed), fields = parsed
        push!(ticks, tick)
        push!(best_walkers, walker)
        push!(elapsed_us, elapsed)
        for channel in HARDWARE_CHANNELS
            raw = get(fields, string(channel), missing)
            value = numeric_reading(raw)
            !ismissing(raw) && ismissing(value) && (invalid += 1)
            push!(hardware[channel], value)
        end
    end
    invalid > 0 && @warn "Invalid hardware readings treated as missing" invalid path
    skipped > 0 && @warn "Skipped malformed tick rows" skipped path

    isempty(ticks) && error("No tick data found in $(path).")
    df = DataFrame(; tick = ticks, best_walker = best_walkers, elapsed_us, hardware...)
    metadata!(df, "historical_source", historical; style=:note)
    return df
end

function build_dashboard(latent_df::DataFrame, tick_df::DataFrame)
    delta = SV.detect_delta_column([latent_df])
    for channel in (delta, LATENT_CHANNELS...)
        any(SV.is_finite_visual, latent_df[!, channel]) || error("No finite values in $(channel)")
    end
    series = delta == :saaq_delta_q_v15_target ? "SAAQ 1.5" : "SAAQ"
    historical_latent = !isnothing(metadata(latent_df, "historical_source", nothing))
    historical_ticks = !isnothing(metadata(tick_df, "historical_source", nothing))
    title = historical_latent ? "$series — Quarantined historical latent telemetry" : "$series — Diagnostic (provenance unverified)"
    historical_ticks && !historical_latent && (title *= " — Quarantined tick log")
    walker_title = historical_ticks ? "Walker Activity — Quarantined tick log" : "Walker Activity"

    function latent_panel(column, heading, color)
        plot(
            latent_df.timestamp_ms, latent_df[!, column];
            xlabel = SV.pretty_column(:timestamp_ms), xformatter = :plain,
            ylabel = SV.pretty_column(column), title = heading,
            color, lw = 2, legend = false,
            marker = :circle, markersize = 2, markerstrokewidth = 0,
        )
    end

    panels = [
        latent_panel(delta, title, :crimson),
        latent_panel(:avg_pop_firing_rate_hz, "Firing Rate", :navy),
        latent_panel(:routing_entropy, "Routing Entropy", :darkgreen),
        scatter(
            tick_df.tick, tick_df.best_walker;
            xlabel = SV.pretty_column(:tick), ylabel = SV.pretty_column(:best_walker),
            title = walker_title, color = :purple4, legend = false,
            markersize = 2, markerstrokewidth = 0, markeralpha = 0.65,
        ),
    ]

    # Latent samples and walker ticks have independent clocks and row counts.
    # Keep gaps in each channel and omit hardware panels without any readings.
    for (df, axis) in ((latent_df, :timestamp_ms), (tick_df, :tick))
        channels = filter(HARDWARE_CHANNELS) do col
            hasproperty(df, col) && any(SV.is_finite_visual, df[!, col])
        end
        isempty(channels) && continue
        panel = plot(;
            xlabel = SV.pretty_column(axis), xformatter = :plain,
            title = "Hardware Telemetry", legend = :topright,
        )
        for col in channels
            plot!(
                panel, df[!, axis], df[!, col]; label = SV.pretty_column(col), lw = 2,
                marker = :circle, markersize = 1.5, markerstrokewidth = 0,
            )
        end
        push!(panels, panel)
    end

    n = length(panels)
    return plot(
        panels...; layout = (n, 1), size = (1500, 300 * n), dpi = 180,
        fontfamily = "Helvetica", margin = 5Plots.mm, right_margin = 13Plots.mm,
    )
end

function main()
    latent_path = latent_input_path()
    tick_path = tick_input_path()
    output_file = output_path()

    latent_df = load_latent_data(latent_path)
    tick_df = load_tick_data(tick_path)
    fig = build_dashboard(latent_df, tick_df)
    savefig(fig, output_file)

    println("Loaded $(nrow(latent_df)) latent rows from $(latent_path)")
    println("Loaded $(nrow(tick_df)) tick rows from $(tick_path)")
    println("Saved dashboard to $(output_file)")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
