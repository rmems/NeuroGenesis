using Test
using CSV
using DataFrames
using Statistics
using TOML

using Surrogate_Viz
using Surrogate_Viz: real, synthetic, skipped, failed
using Surrogate_Viz: load_saaq_bundle, validate_saaq_bundle
using Surrogate_Viz: normalize_bundle_to_tables, normalize_bundles_dir
using Surrogate_Viz: RunManifest, RunMetrics, RunWarning, SaaqBundle, RunStatus
using Surrogate_Viz: CPUBackend, CUDABackend, has_cuda, compute_delta_per_tick
using Surrogate_Viz: pairwise_summary, summarise_run

@testset "Surrogate_Viz module exports" begin
    @test :imported_latent_path in names(Surrogate_Viz)
    @test :load_latent_df in names(Surrogate_Viz)
    @test :detect_delta_column in names(Surrogate_Viz)
    @test :maybe_entropy_column in names(Surrogate_Viz)
    @test :summarise_run in names(Surrogate_Viz)
    @test :pairwise_summary in names(Surrogate_Viz)
    @test :fmt in names(Surrogate_Viz)
    @test :to_float64_vec in names(Surrogate_Viz)
    @test :to_int_ms in names(Surrogate_Viz)
    @test :IMPORT_ROOT in names(Surrogate_Viz)
    @test :pretty_condition in names(Surrogate_Viz)
    @test :pretty_column in names(Surrogate_Viz)
    @test :pretty_model in names(Surrogate_Viz)
    @test :classify_walkers in names(Surrogate_Viz)
    @test :walker_label in names(Surrogate_Viz)
    @test :prepare_path_raster in names(Surrogate_Viz)
    @test :prepare_spike_overlay in names(Surrogate_Viz)
    @test :is_finite_visual in names(Surrogate_Viz)
end

@testset "human-readable label registry" begin
    @test pretty_condition("sviz_math_logic") == "Math & Logic"
    @test pretty_condition("unknown_condition") == "unknown_condition"

    @test pretty_column("avg_pop_firing_rate_hz") == "Population Firing Rate (Hz)"
    @test pretty_column(:gpu_temp_c) == "GPU Temperature (°C)"
    @test pretty_column("cpu_tctl_c") == "CPU Temperature (°C)"
    @test pretty_column("elapsed_us") == "Elapsed Time (μs)"
    @test pretty_column("unknown_column") == "unknown_column"

    @test pretty_model("olmoe_1b_7b_f16") == "OLMoE 1B-7B"
    @test pretty_model("unknown_model") == "unknown_model"
end

@testset "KNOWN_MODEL_SLUGS — single source for the model roster" begin
    slugs = Surrogate_Viz.KNOWN_MODEL_SLUGS

    # Order is part of the contract: scripts iterate this to lay out panels and
    # table rows, so a reordering is a presentation change, not a no-op.
    @test slugs == [
        "olmoe_1b_7b_f16",
        "qwen3_moe_iq3_m",
        "gemma4_26b_a4b_iq4_nl",
        "deepseek_coder_v2_lite_q6_k_l",
        "llama_3_2_dark_champion_q5_k_m",
        "zaya1_8b_q8_0",
        "kimi_vl_a3b_q6_k",
        "marco_nano_base_q8_0",
    ]

    @test length(slugs) == 8
    @test allunique(slugs)

    # The list and MODEL_DISPLAY are two views of one roster — the list carries
    # order, the dict carries display names. Nothing in the language keeps them
    # aligned, so adding to one without the other must fail here rather than
    # drift silently.
    @test Surrogate_Viz.known_model_slugs_consistent()
    @test Set(slugs) == Set(keys(Surrogate_Viz.MODEL_DISPLAY))

    # Every slug must resolve to a real display name, not fall through
    # pretty_model's identity default.
    for s in slugs
        @test pretty_model(s) != s
    end

    # The placeholder slugs removed in GH#40/MET-115 must not come back. The
    # rename is why this roster was consolidated in the first place.
    for stale in ("olmoe_baseline", "qwen3_moe_i1_iq3_m", "olmoe-1b-7b")
        @test !(stale in slugs)
    end
end

@testset "walker behavioral labels" begin
    tick_data = DataFrame(best_walker = vcat(fill(10, 50), fill(20, 49), [30]))
    groups = classify_walkers(tick_data; attractor_threshold=0.5, rare_threshold=0.02)
    groups_by_id = Dict(group.id => group for group in groups)

    @test groups_by_id[10].role == :attractor
    @test groups_by_id[10].label == "Attractor #10"
    @test groups_by_id[20].role == :explorer
    @test groups_by_id[20].label == "Explorer #20"
    @test groups_by_id[30].role == :rare
    @test groups_by_id[30].label == "Rare #30"
    @test walker_label(groups, 20) == "Explorer #20"
    @test walker_label(groups, 99) == "Walker #99"

    @test isempty(classify_walkers(DataFrame(best_walker = Int[])))
    @test_throws ErrorException classify_walkers(DataFrame(tick = [1]))
end

@testset "walker role thresholds — inclusive occupancy cutoffs" begin
    walkers = vcat(fill(1, 100), fill(2, 99), fill(3, 2), [4], fill(5, 1798))
    ticks = DataFrame(best_walker = walkers)
    roles = Dict(g.id => g.role for g in classify_walkers(ticks))
    @test roles[1] == :attractor  # 100 / 2000 = 5%
    @test roles[2] == :explorer
    @test roles[3] == :explorer   # 2 / 2000 = 0.1%
    @test roles[4] == :rare
    @test_throws ArgumentError classify_walkers(ticks; rare_threshold=0.1)
    @test_throws ArgumentError classify_walkers(ticks; attractor_threshold=NaN)
end

@testset "fmt — -0.0 normalization" begin
    @test Surrogate_Viz.fmt(0.0) == "0.0"
    @test Surrogate_Viz.fmt(-0.0) == "0.0"
    @test Surrogate_Viz.fmt(1.234567) == "1.234567"
    @test Surrogate_Viz.fmt(-1.5e-7) == "0.0"
    @test Surrogate_Viz.fmt(missing) == "-"
    @test Surrogate_Viz.fmt("hello") == "hello"
end

@testset "to_float64_vec — skips missing" begin
    @test Surrogate_Viz.to_float64_vec([1.0, 2.0, 3.0]) == [1.0, 2.0, 3.0]
    @test Surrogate_Viz.to_float64_vec([1.0, missing, 3.0]) == [1.0, 3.0]
    @test isempty(Surrogate_Viz.to_float64_vec([missing, missing]))
end

@testset "to_int_ms — rounding" begin
    @test Surrogate_Viz.to_int_ms(100.4) == 100
    @test Surrogate_Viz.to_int_ms(100.5) == 100
    @test Surrogate_Viz.to_int_ms(101.5) == 102
    @test Surrogate_Viz.to_int_ms(0.0) == 0
end

@testset "detect_delta_column" begin
    v15_df = DataFrame(saaq_delta_q_v15_target = [0.1], timestamp_ms = [0])
    legacy_df = DataFrame(saaq_delta_q_legacy_target = [0.2], timestamp_ms = [0])
    both_df = DataFrame(saaq_delta_q_v15_target = [0.1], saaq_delta_q_legacy_target = [0.2], timestamp_ms = [0])

    @test Surrogate_Viz.detect_delta_column([v15_df]) == :saaq_delta_q_v15_target
    @test Surrogate_Viz.detect_delta_column([both_df]) == :saaq_delta_q_v15_target
    @test Surrogate_Viz.detect_delta_column([legacy_df]) == :saaq_delta_q_legacy_target

    @test_throws ErrorException Surrogate_Viz.detect_delta_column(DataFrame[])

    no_delta_df = DataFrame(timestamp_ms = [0], avg_pop_firing_rate_hz = [1.0])
    @test_throws ErrorException Surrogate_Viz.detect_delta_column([no_delta_df])
end

@testset "maybe_entropy_column" begin
    with_entropy = DataFrame(routing_entropy = [0.5], timestamp_ms = [0])
    without_entropy = DataFrame(timestamp_ms = [0], avg_pop_firing_rate_hz = [1.0])

    @test Surrogate_Viz.maybe_entropy_column([with_entropy]) == :routing_entropy
    @test Surrogate_Viz.maybe_entropy_column([without_entropy]) === nothing
    @test Surrogate_Viz.maybe_entropy_column(DataFrame[]) === nothing
end

@testset "summarise_run — neutral paired-run fixtures" begin
    control_off_df = DataFrame(
        timestamp_ms = [0, 100, 200, 300],
        saaq_delta_q_v15_target = [0.5, 0.6, 0.7, 0.8],
    )

    control_on_df = DataFrame(
        timestamp_ms = [0, 100, 200, 300],
        saaq_delta_q_v15_target = [1.5, 1.6, 1.7, 1.8],
        routing_entropy = [0.1, 0.2, 0.3, 0.4],
    )
    off_run = Dict{String,Any}("id" => "run_001", "condition" => "baseline", "model" => "test_model", "telemetry_source" => "csv_re4_path_tracing_telemetry", "family" => "test")

    on_run = Dict{String,Any}("id" => "run_002", "condition" => "treatment", "model" => "test_model", "telemetry_source" => "csv_re4_path_tracing_telemetry", "family" => "test")

    delta_col = :saaq_delta_q_v15_target
    entropy_col = :routing_entropy

    off_summary = Surrogate_Viz.summarise_run(control_off_df, off_run, delta_col, nothing)
    @test off_summary["rows"] == 4
    @test off_summary["delta_samples"] == 4
    @test off_summary["entropy_samples"] == 0
    @test off_summary["mean_delta"] ≈ 0.65
    @test off_summary["final_delta"] == 0.8
    @test off_summary["mean_entropy"] === missing

    on_summary = Surrogate_Viz.summarise_run(control_on_df, on_run, delta_col, entropy_col)
    @test on_summary["rows"] == 4
    @test on_summary["mean_delta"] ≈ 1.65
    @test on_summary["mean_entropy"] ≈ 0.25
    @test on_summary["final_entropy"] == 0.4
end

@testset "summarise_run — independent sample counts" begin
    run = Dict("id" => "sample", "condition" => "baseline")
    df = DataFrame(timestamp_ms = [0, 100, 200, 300],
                   delta = [0.1, 0.3, 0.4, missing],
                   entropy = [missing, 0.2, missing, 0.6])
    row = summarise_run(df, run, :delta, :entropy)
    @test row["rows"] == 4
    @test row["delta_samples"] == 3
    @test row["mean_delta"] ≈ 0.8 / 3
    @test row["final_delta"] == 0.4
    @test row["entropy_samples"] == 2
    @test row["mean_entropy"] ≈ 0.4
    @test row["final_entropy"] == 0.6

    df.entropy .= missing
    row = summarise_run(df, run, :delta, :entropy)
    @test row["entropy_samples"] == 0
    @test ismissing(row["mean_entropy"])
    @test ismissing(row["final_entropy"])
    df.delta .= missing
    @test_throws "empty after dropping missing" summarise_run(df, run, :delta, :entropy)
    @test_throws "empty DataFrame" summarise_run(df[1:0, :], run, :delta, nothing)
end

@testset "summarise_run and pairwise_summary — invalid telemetry" begin
    run = Dict("id" => "sample", "condition" => "baseline")
    valid = DataFrame(timestamp_ms = [0.0, 100.0, 200.0], delta = [0.1, 0.2, 0.3], entropy = [0.6, 0.7, 0.8])
    for col in (:delta, :entropy, :timestamp_ms), bad in (NaN, Inf, -Inf)
        df = copy(valid)
        df[2, col] = bad
        @test_throws "run sample: expected a finite value in $col at row 2" summarise_run(df, run, :delta, :entropy)
        # Reject bad data even when its timestamp would be dropped by the join.
        @test_throws "on: expected a finite value in $col" pairwise_summary(valid[[1, 3], :], df, :delta, :entropy)
    end
    no_time = copy(valid)
    no_time.timestamp_ms = [0, missing, 200]
    @test_throws "timestamp_ms at row 2" summarise_run(no_time, run, :delta, nothing)
    unordered = valid[[1, 3, 2], :]
    @test_throws "run sample: timestamp_ms must be in increasing order" summarise_run(unordered, run, :delta, :entropy)
    duplicate = valid[[1, 1, 3], :]
    @test_throws "duplicate timestamp_ms" summarise_run(duplicate, run, :delta, nothing)
    @test_throws "off: duplicate timestamp_ms" pairwise_summary(duplicate, valid, :delta, nothing)
    @test_throws "on: duplicate timestamp_ms" pairwise_summary(valid, duplicate, :delta, nothing)

    large = DataFrame(timestamp_ms = [0, 1], delta = fill(floatmax(Float64), 2))
    @test_throws "non-finite mean_delta" summarise_run(large, run, :delta, nothing)
    negative = DataFrame(timestamp_ms = [0, 1], delta = -large.delta)
    @test_throws "pairwise_summary: non-finite" pairwise_summary(large, negative, :delta, nothing)
end

@testset "pairwise_summary — neutral paired-run mechanics" begin
    control_off_df = DataFrame(
        timestamp_ms = [0, 100, 200],
        saaq_delta_q_v15_target = [0.5, 0.6, 0.7],
        routing_entropy = [0.1, 0.2, 0.3],
    )

    control_on_df = DataFrame(
        timestamp_ms = [0, 100, 200],
        saaq_delta_q_v15_target = [1.5, 1.6, 1.7],
        routing_entropy = [0.4, 0.5, 0.6],
    )

    delta_col = :saaq_delta_q_v15_target
    entropy_col = :routing_entropy

    joined, summary = @test_logs pairwise_summary(control_off_df, control_on_df, delta_col, entropy_col)

    @test summary["unmatched_off"] == summary["unmatched_on"] == 0
    @test nrow(joined) == 3
    @test summary["paired_rows"] == 3
    @test summary["mean_delta_on_minus_off"] ≈ 1.0
    @test summary["max_abs_delta_on_minus_off"] ≈ 1.0
    @test summary["final_delta_on_minus_off"] == 1.0
    @test summary["mean_entropy_on_minus_off"] ≈ 0.3
    @test summary["final_entropy_on_minus_off"] == 0.3
end

@testset "pairwise_summary — exact timestamp overlap" begin
    off = DataFrame(timestamp_ms = [0, 100, 200, 300], delta = [0.5, 1.0, 2.0, 3.0])
    on = DataFrame(timestamp_ms = [200, 0, 400], delta = [2.5, 1.75, 4.0])
    joined, summary = @test_logs (:warn, r"unmatched timestamps .*off=2, on=1, paired=2") begin
        pairwise_summary(off, on, :delta, nothing)
    end
    @test joined.timestamp_ms == [0, 200]
    @test summary["paired_rows"] == 2
    @test summary["unmatched_off"] == 2
    @test summary["unmatched_on"] == 1
    @test summary["mean_delta_on_minus_off"] == 0.875
    @test summary["final_delta_on_minus_off"] == 0.5
    @test_logs (:warn, r"off=1, on=0, paired=3") pairwise_summary(off, off[1:3, :], :delta, nothing)

    # Distinct keys can have the same rounded display timestamp.
    a = DataFrame(timestamp_ms = [100.4], delta = [1.0])
    b = DataFrame(timestamp_ms = [100.5], delta = [2.0])
    @test_throws "No overlapping timestamps" pairwise_summary(a, b, :delta, nothing)
end

@testset "pairwise_summary — keep missing measurements aligned by tick" begin
    off = DataFrame(timestamp_ms = [0, 1, 2, 3], delta = [1.0, missing, 3.0, 4.0], entropy = fill(0.5, 4))
    on = DataFrame(timestamp_ms = [0, 1, 2, 3], delta = [2.0, 4.0, 6.0, missing], entropy = fill(0.75, 4))
    joined, summary = @test_logs pairwise_summary(off, on, :delta, :entropy)
    @test isequal(joined.delta_on_minus_off, [1.0, missing, 3.0, missing])
    @test summary["paired_rows"] == 4
    @test summary["delta_samples"] == 2
    @test summary["entropy_samples"] == 4
    @test summary["mean_delta_on_minus_off"] == 2.0
    @test summary["final_delta_on_minus_off"] == 3.0
    on.delta .= missing
    @test_throws "no complete delta pairs" pairwise_summary(off, on, :delta, nothing)
end

@testset "pairwise_summary — missing entropy values" begin
    control_off_df = DataFrame(
        timestamp_ms = [0, 100, 200],
        saaq_delta_q_v15_target = [0.5, 0.6, 0.7],
        routing_entropy = [0.1, missing, 0.3],
    )

    control_on_df = DataFrame(
        timestamp_ms = [0, 100, 200],
        saaq_delta_q_v15_target = [1.5, 1.6, 1.7],
        routing_entropy = [0.4, 0.5, 0.6],
    )

    joined, summary = Surrogate_Viz.pairwise_summary(control_off_df, control_on_df, :saaq_delta_q_v15_target, :routing_entropy)

    @test nrow(joined) == 3
    @test summary["paired_rows"] == 3
    @test summary["mean_delta_on_minus_off"] ≈ 1.0
    @test summary["entropy_samples"] == 2
    @test haskey(summary, "mean_entropy_on_minus_off")
    @test summary["mean_entropy_on_minus_off"] ≈ 0.3
    @test haskey(summary, "final_entropy_on_minus_off")
    @test summary["final_entropy_on_minus_off"] ≈ 0.3
end

@testset "pairwise_summary — no entropy column" begin
    control_off_df = DataFrame(
        timestamp_ms = [0, 100],
        saaq_delta_q_v15_target = [0.5, 0.6],
    )

    control_on_df = DataFrame(
        timestamp_ms = [0, 100],
        saaq_delta_q_v15_target = [1.5, 1.6],
    )

    joined, summary = Surrogate_Viz.pairwise_summary(control_off_df, control_on_df, :saaq_delta_q_v15_target, nothing)

    @test nrow(joined) == 2
    @test summary["paired_rows"] == 2
    @test !haskey(summary, "mean_entropy_on_minus_off")
    @test !haskey(summary, "final_entropy_on_minus_off")
end

@testset "import contract — selected_runs.toml parsing" begin
    fixture_path = joinpath(@__DIR__, "fixtures", "selected_runs.toml")
    @test isfile(fixture_path)

    runs = TOML.parsefile(fixture_path)
    @test haskey(runs, "runs")
    run_list = runs["runs"]
    @test length(run_list) == 2

    off_run = run_list[1]
    on_run = run_list[2]

    @test off_run["condition"] == "baseline"
    @test on_run["condition"] == "treatment"
    @test off_run["model"] == "test_model"
    @test off_run["campaign"] == "test_campaign"
    @test off_run["blessed"] == true
    @test on_run["id"] == "test_on_001"
end

@testset "import contract — local_run_dir path structure" begin
    off_run = Dict{String,Any}(
        "id" => "run_abc",
        "model" => "olmoe-1b-7b",
        "telemetry_source" => "csv_re4_path_tracing_telemetry",
        "condition" => "baseline",
        "family" => "olmoe",
    )

    expected = joinpath(Surrogate_Viz.IMPORT_ROOT, "olmoe-1b-7b", "csv_re4_path_tracing_telemetry", "baseline", "run_abc", "latent_telemetry.csv")
    @test Surrogate_Viz.imported_latent_path(off_run) == expected
end

@testset "import contract — IMPORT_ROOT is normalized" begin
    @test !occursin("..", Surrogate_Viz.IMPORT_ROOT)
    @test !occursin("//", Surrogate_Viz.IMPORT_ROOT)
end

@testset "import contract — path traversal rejection" begin
    traversal_run = Dict{String,Any}(
        "id" => "../etc/passwd",
        "model" => "test_model",
        "telemetry_source" => "csv_re4_path_tracing_telemetry",
        "condition" => "baseline",
    )
    @test_throws ErrorException Surrogate_Viz.imported_latent_path(traversal_run)

    abs_run = Dict{String,Any}(
        "id" => "run_abc",
        "model" => "/etc",
        "telemetry_source" => "csv_re4_path_tracing_telemetry",
        "condition" => "baseline",
    )
    @test_throws ErrorException Surrogate_Viz.imported_latent_path(abs_run)

    backslash_run = Dict{String,Any}(
        "id" => "run_abc",
        "model" => "test_model",
        "telemetry_source" => "csv_re4\\path_tracing_telemetry",
        "condition" => "baseline",
    )
    @test_throws ErrorException Surrogate_Viz.imported_latent_path(backslash_run)

    good_run = Dict{String,Any}(
        "id" => "run_abc",
        "model" => "olmoe-1b-7b",
        "telemetry_source" => "csv_re4_path_tracing_telemetry",
        "condition" => "baseline",
    )
    @test Surrogate_Viz.imported_latent_path(good_run) isa String
end

@testset "SAAQ_latent_discovery — column validation with fixture" begin
    fixture_csv = joinpath(@__DIR__, "fixtures", "latent_telemetry.csv")
    @test isfile(fixture_csv)

    df = CSV.read(fixture_csv, DataFrame)
    required_cols = [:avg_pop_firing_rate_hz, :membrane_dv_dt, :routing_entropy, :saaq_delta_q_prev, :saaq_delta_q_target]
    missing_cols = setdiff(required_cols, propertynames(df))
    @test isempty(missing_cols)
end

@testset "SAAQ_latent_discovery — feature matrix shape" begin
    fixture_csv = joinpath(@__DIR__, "fixtures", "latent_telemetry.csv")
    df = CSV.read(fixture_csv, DataFrame)

    X = Matrix{Float64}(hcat(
        df.avg_pop_firing_rate_hz,
        df.membrane_dv_dt,
        df.routing_entropy,
        df.saaq_delta_q_prev,
    )')

    y = Float64.(df.saaq_delta_q_target)

    @test size(X, 1) == 4
    @test size(X, 2) == 3
    @test length(y) == 3
end

@testset "SAAQ_latent_discovery — run selection by RUN_ID" begin
    fixture_path = joinpath(@__DIR__, "fixtures", "selected_runs.toml")
    runs = TOML.parsefile(fixture_path)
    run_list = runs["runs"]

    off_run = filter(r -> r["condition"] == "baseline", run_list)
    on_run = filter(r -> r["condition"] == "treatment", run_list)

    @test length(off_run) == 1
    @test length(on_run) == 1
    @test off_run[1]["id"] == "test_off_001"
end

@testset "SaaqBundleLoader — successful synthetic bundle" begin
    fixture = joinpath(@__DIR__, "fixtures", "bundles", "successful_synthetic")
    @test isdir(fixture)

    bundle = load_saaq_bundle(fixture)
    @test bundle.manifest.run_id == "test_synthetic_20260528T120000"
    @test bundle.manifest.run_status == synthetic
    @test bundle.manifest.model_family == "Llama3.2"
    @test bundle.manifest.saaq_rule == "SaaqV1_5SqrtRate"
    @test bundle.manifest.telemetry_source == "csv_re4_path_tracing_telemetry"
    @test bundle.metrics.ticks_completed == 512
    @test bundle.metrics.latent_rows == 512
    @test !ismissing(bundle.metrics.mean_tick_elapsed_us)
    @test bundle.metrics.repeat_determinism == "matched"
end

@testset "SaaqBundleLoader — skipped run bundle" begin
    fixture = joinpath(@__DIR__, "fixtures", "bundles", "skipped_run")
    bundle = load_saaq_bundle(fixture)
    @test bundle.manifest.run_id == "test_skipped_20260528T120001"
    @test bundle.manifest.run_status == skipped
    @test bundle.manifest.validation_status == "skipped"
    @test bundle.metrics.ticks_completed == 0
    @test bundle.metrics.latent_rows == 0
end

@testset "SaaqBundleLoader — failed run bundle" begin
    fixture = joinpath(@__DIR__, "fixtures", "bundles", "failed_run")
    bundle = load_saaq_bundle(fixture)
    @test bundle.manifest.run_id == "test_failed_20260528T120002"
    @test bundle.manifest.run_status == failed
    @test bundle.manifest.validation_status == "failed"
    @test bundle.manifest.error !== nothing
    @test !isempty(bundle.manifest.error)
    @test bundle.metrics.ticks_completed == 0
end

@testset "SaaqBundleLoader — missing optional fields" begin
    fixture = joinpath(@__DIR__, "fixtures", "bundles", "missing_optional")
    bundle = load_saaq_bundle(fixture)
    @test bundle.manifest.run_id == "test_missing_optional_20260528T120003"
    @test bundle.manifest.model_family == "Llama3.2"
    @test bundle.manifest.saaq_rule == "SaaqV1_5SqrtRate"
    @test bundle.metrics.ticks_completed == 512
    @test ismissing(bundle.metrics.latent_rows)
    @test ismissing(bundle.metrics.mean_tick_elapsed_us)
end

@testset "SaaqBundleLoader — unknown extra fields preserved" begin
    fixture = joinpath(@__DIR__, "fixtures", "bundles", "unknown_extras")
    bundle = load_saaq_bundle(fixture)
    @test bundle.manifest.run_id == "test_unknown_extras_20260528T120004"
    @test haskey(bundle.manifest.extra, "experimental_custom_field")
    @test bundle.manifest.extra["experimental_custom_field"] == 42
    @test haskey(bundle.manifest.extra, "research_alpha")
    @test bundle.manifest.extra["research_alpha"] == 3.14159
    @test haskey(bundle.manifest.extra, "future_extension")
    @test bundle.metrics.extra isa Dict
    @test haskey(bundle.metrics.extra, "custom_metric_qos_score")
    @test bundle.metrics.extra["custom_metric_qos_score"] == 0.987
end

@testset "SaaqBundleLoader — synthetic smokescreen bundle" begin
    fixture = joinpath(@__DIR__, "fixtures", "bundles", "synthetic_smokescreen")
    @test isdir(fixture)

    bundle = load_saaq_bundle(fixture)
    @test bundle.manifest.run_id == "test_smokescreen_20260528T130000"
    @test bundle.manifest.run_status == synthetic
    @test bundle.manifest.model_slug == "olmoe-1b-7b"
    @test bundle.manifest.model_family == "olmoe"
    @test isnothing(bundle.manifest.model_descriptor) || !startswith(bundle.manifest.model_descriptor, "[synthetic]")
    @test bundle.manifest.repeat_idx == 1
    @test bundle.manifest.repeat_count == 3
    @test bundle.manifest.saaq_rule == "SaaqV1_5SqrtRate"
    @test bundle.metrics.ticks_completed == 1000
    @test bundle.metrics.latent_rows == 1000
    @test bundle.metrics.mean_tick_elapsed_us ≈ 207.3
    @test bundle.metrics.repeat_determinism == "matched"
end

@testset "SaaqBundleLoader — validate_saaq_bundle" begin
    valid_fixture = joinpath(@__DIR__, "fixtures", "bundles", "successful_synthetic")
    is_valid, errors = validate_saaq_bundle(valid_fixture)
    @test is_valid
    @test isempty(errors)

    invalid_fixture = joinpath(@__DIR__, "fixtures", "bundles", "missing_optional")
    is_valid2, errors2 = validate_saaq_bundle(invalid_fixture)
    @test is_valid2
    @test isempty(errors2)

    nonexistent = joinpath(@__DIR__, "fixtures", "bundles", "nonexistent_bundle")
    is_valid3, errors3 = validate_saaq_bundle(nonexistent)
    @test !is_valid3
    @test length(errors3) > 0
end

@testset "SaaqNormalizer — normalize_bundle_to_tables" begin
    fixture = joinpath(@__DIR__, "fixtures", "bundles", "successful_synthetic")
    bundle = load_saaq_bundle(fixture)
    runs_df, metrics_df, warnings_df = normalize_bundle_to_tables(bundle)

    @test nrow(runs_df) == 1
    @test runs_df[1, :run_id] == "test_synthetic_20260528T120000"
    @test runs_df[1, :run_status] == "synthetic"
    @test runs_df[1, :model_family] == "Llama3.2"
    @test runs_df[1, :saaq_formula_version] == "SaaqV1_5SqrtRate"

    @test nrow(metrics_df) >= 4
    metric_names = metrics_df.metric_name
    @test "ticks_completed" in metric_names
    @test "latent_rows" in metric_names
    @test "mean_tick_elapsed_us" in metric_names

    @test nrow(warnings_df) == 0
end

@testset "SaaqNormalizer — normalize_bundles_dir smoke" begin
    fixture_root = joinpath(@__DIR__, "fixtures", "bundles")
    runs_df, metrics_df, warnings_df = normalize_bundles_dir(fixture_root)

    @test nrow(runs_df) == 7
    status_vals = Set(runs_df.run_status)
    @test "real" in status_vals
    @test "synthetic" in status_vals
    @test "skipped" in status_vals
    @test "failed" in status_vals

    run_ids = Set(runs_df.run_id)
    @test "test_synthetic_20260528T120000" in run_ids
    @test "test_skipped_20260528T120001" in run_ids
    @test "test_failed_20260528T120002" in run_ids
    @test "test_missing_optional_20260528T120003" in run_ids
    @test "test_unknown_extras_20260528T120004" in run_ids
    @test "test_smokescreen_20260528T130000" in run_ids
    # Completed run whose telemetry was synthesised upstream — the case that
    # run_status alone cannot express. See telemetry_provenance_test.jl.
    @test "synthetic_fallback_run" in run_ids

    @test nrow(metrics_df) > 0

    @test nrow(warnings_df) == 1
end

include("saaq_ingest_test.jl")

@testset "ComputeBackend types" begin
    @test Surrogate_Viz.CPUBackend() isa Surrogate_Viz.ComputeBackend
    @test Surrogate_Viz.CUDABackend() isa Surrogate_Viz.ComputeBackend
    @test Surrogate_Viz.CPUBackend() !== Surrogate_Viz.CUDABackend()
    @test Surrogate_Viz.has_cuda() isa Bool
end

@testset "compute_delta_per_tick — CPUBackend" begin
    features = Float32[1 2 3 4;
                        5 6 7 8;
                        9 10 11 12]
    result = compute_delta_per_tick(features, CPUBackend())
    @test size(result) == (2, 4)
    @test result[1, 1] == 4.0f0
    @test result[2, 4] == 4.0f0
    @test result == diff(features, dims=1)
end

@testset "compute_delta_per_tick — with timestamps" begin
    ts = [0, 100, 200, 300]
    features = Float32[1 2 3 4;
                        5 6 7 8;
                        9 10 11 12;
                        13 14 15 16]
    t_out, deltas = compute_delta_per_tick(ts, features, CPUBackend())
    @test t_out == [100, 200, 300]
    @test size(deltas) == (3, 4)
    @test deltas[1, 1] == 4.0f0
end

@testset "compute_delta_per_tick — a single tick has no feature differences" begin
    features = [1.0 2.0]
    @test size(compute_delta_per_tick(features, CPUBackend())) == (0, 2)
    timestamps, deltas = compute_delta_per_tick([100], features, CPUBackend())
    @test isempty(timestamps)
    @test size(deltas) == (0, 2)
end

@testset "pairwise_summary — CPUBackend no-regression" begin
    off_df = DataFrame(
        timestamp_ms = [0, 100, 200],
        saaq_delta_q_v15_target = [0.5, 0.6, 0.7],
        routing_entropy = [0.1, 0.2, 0.3],
    )
    on_df = DataFrame(
        timestamp_ms = [0, 100, 200],
        saaq_delta_q_v15_target = [1.5, 1.6, 1.7],
        routing_entropy = [0.4, 0.5, 0.6],
    )
    delta_col = :saaq_delta_q_v15_target
    entropy_col = :routing_entropy

    joined, summary = pairwise_summary(off_df, on_df, delta_col, entropy_col; backend=CPUBackend())

    @test nrow(joined) == 3
    @test summary["paired_rows"] == 3
    @test summary["mean_delta_on_minus_off"] ≈ 1.0
    @test summary["max_abs_delta_on_minus_off"] ≈ 1.0
    @test summary["final_delta_on_minus_off"] == 1.0
    @test summary["mean_entropy_on_minus_off"] ≈ 0.3
    @test summary["final_entropy_on_minus_off"] == 0.3
end

@testset "summarise_run — CPUBackend no-regression" begin
    df = DataFrame(
        timestamp_ms = [0, 100, 200, 300],
        saaq_delta_q_v15_target = [0.5, 0.6, 0.7, 0.8],
        routing_entropy = [0.1, 0.2, 0.3, 0.4],
    )
    run = Dict{String,Any}("id" => "run_001", "condition" => "baseline")

    row = summarise_run(df, run, :saaq_delta_q_v15_target, :routing_entropy; backend=CPUBackend())

    @test row["run_id"] == "run_001"
    @test row["rows"] == 4
    @test row["mean_delta"] ≈ 0.65
    @test row["max_delta"] == 0.8
    @test row["final_delta"] == 0.8
    @test row["mean_entropy"] ≈ 0.25
    @test row["final_entropy"] == 0.4
end

@testset "Integer pair differences survive Float64 rounding" begin
    off = DataFrame(timestamp_ms=[1], delta=[Int64(2)^53], entropy=[typemax(UInt64)])
    on = DataFrame(timestamp_ms=[1], delta=[Int64(2)^53 + 1], entropy=[typemax(UInt64) - UInt64(1)])
    for backend in (CPUBackend(), CUDABackend())
        backend isa CUDABackend && !has_cuda() && continue
        joined, pair = pairwise_summary(off, on, :delta, :entropy; backend)
        @test only(joined.delta_on_minus_off) == 1.0
        @test pair["mean_delta_on_minus_off"] == pair["max_abs_delta_on_minus_off"] == pair["final_delta_on_minus_off"] == 1.0
        @test only(joined.entropy_on_minus_off) == pair["final_entropy_on_minus_off"] == -1.0
    end
end

@testset "Float64 summary precision" begin
    # These differences are exact in Float64 and all vanish under Float32 rounding.
    unit = 2.0^-30
    off = DataFrame(timestamp_ms = [0, 1, 2], delta = fill(1.0 + unit, 3))
    on = DataFrame(timestamp_ms = [0, 1, 2], delta = 1.0 .+ unit .* [4, 0, 2],
                   entropy = 0.5 .+ unit .* [3, 1, 2])
    @test Float32.(on.delta) == Float32.(off.delta)
    run = Dict("id" => "precision", "condition" => "treatment")
    row = summarise_run(on, run, :delta, :entropy)
    joined, pair = pairwise_summary(off, on, :delta, nothing)
    @test row["mean_delta"] == 1.0 + 2unit
    @test row["max_delta"] == 1.0 + 4unit
    @test row["mean_entropy"] == 0.5 + 2unit
    @test joined.delta_on_minus_off == unit .* [3, -1, 1]
    @test pair["mean_delta_on_minus_off"] == unit
    @test pair["max_abs_delta_on_minus_off"] == 3unit
    @test pair["final_delta_on_minus_off"] == unit

    if has_cuda()
        @test Base.get_extension(Surrogate_Viz, :CUDABackendExt) !== nothing
        gpu_row = summarise_run(on, run, :delta, :entropy; backend=CUDABackend())
        _, gpu_pair = pairwise_summary(off, on, :delta, nothing; backend=CUDABackend())
        for key in ("mean_delta", "max_delta", "final_delta", "mean_entropy", "final_entropy")
            @test isapprox(gpu_row[key], row[key]; rtol=1e-12)
        end
        for key in ("mean_delta_on_minus_off", "max_abs_delta_on_minus_off", "final_delta_on_minus_off")
            @test isapprox(gpu_pair[key], pair[key]; rtol=1e-12)
        end
    end
end

@testset "CUDA path (if available)" begin
    if has_cuda()
        off_df = DataFrame(
            timestamp_ms = [0, 100, 200],
            saaq_delta_q_v15_target = Float32[0.5, 0.6, 0.7],
        )
        on_df = DataFrame(
            timestamp_ms = [0, 100, 200],
            saaq_delta_q_v15_target = Float32[1.5, 1.6, 1.7],
        )

        joined_cpu, summary_cpu = pairwise_summary(off_df, on_df, :saaq_delta_q_v15_target, nothing; backend=CPUBackend())
        joined_gpu, summary_gpu = pairwise_summary(off_df, on_df, :saaq_delta_q_v15_target, nothing; backend=CUDABackend())

        @test summary_cpu["paired_rows"] == summary_gpu["paired_rows"]
        @test isapprox(summary_cpu["mean_delta_on_minus_off"], summary_gpu["mean_delta_on_minus_off"]; rtol=1e-12)
        @test summary_cpu["max_abs_delta_on_minus_off"] == summary_gpu["max_abs_delta_on_minus_off"]
        @test summary_cpu["final_delta_on_minus_off"] == summary_gpu["final_delta_on_minus_off"]

        features = Float32[1 2 3 4;
                          5 6 7 8;
                          9 10 11 12]
        cpu_result = compute_delta_per_tick(features, CPUBackend())
        gpu_result = compute_delta_per_tick(features, CUDABackend())
        @test cpu_result ≈ gpu_result
    else
        @test has_cuda() == false
        @info "CUDA not functional on this runner — skipping CUDA-specific tests"
    end
end

@testset "CUDABackend falls back to CPU when CUDA is absent" begin
    if !has_cuda()
        @test_logs (
            :warn,
            "CUDABackend requested but CUDA unavailable; using CPUBackend",
        ) (
            :warn,
            "CUDABackend requested but CUDA unavailable; using CPUBackend",
        ) (
            :warn,
            "CUDABackend requested but CUDA unavailable; using CPUBackend",
        ) begin
            off_df = DataFrame(
                timestamp_ms = [0, 100, 200],
                saaq_delta_q_v15_target = [0.5, 0.6, 0.7],
                routing_entropy = [0.1, 0.2, 0.3],
            )
            on_df = DataFrame(
                timestamp_ms = [0, 100, 200],
                saaq_delta_q_v15_target = [1.5, 1.6, 1.7],
                routing_entropy = [0.4, 0.5, 0.6],
            )

            joined_cpu, summary_cpu = pairwise_summary(
                off_df, on_df, :saaq_delta_q_v15_target, :routing_entropy; backend=CPUBackend()
            )
            joined_gpu, summary_gpu = pairwise_summary(
                off_df, on_df, :saaq_delta_q_v15_target, :routing_entropy; backend=CUDABackend()
            )
            @test summary_cpu == summary_gpu

            df = DataFrame(
                timestamp_ms = [0, 100, 200, 300],
                saaq_delta_q_v15_target = [0.5, 0.6, 0.7, 0.8],
                routing_entropy = [0.1, 0.2, 0.3, 0.4],
            )
            run = Dict{String,Any}("id" => "run_001", "condition" => "baseline")
            row_cpu = summarise_run(
                df, run, :saaq_delta_q_v15_target, :routing_entropy; backend=CPUBackend()
            )
            row_gpu = summarise_run(
                df, run, :saaq_delta_q_v15_target, :routing_entropy; backend=CUDABackend()
            )
            @test row_cpu == row_gpu

            features = Float32[1 2 3 4;
                              5 6 7 8;
                              9 10 11 12]
            cpu_result = compute_delta_per_tick(features, CPUBackend())
            gpu_result = compute_delta_per_tick(features, CUDABackend())
            @test cpu_result == gpu_result
        end
    else
        @test has_cuda() == true
    end
end

@testset "walker density histogram — CPU kernel correctness" begin
    # This feature shipped with no Test.jl assertions at all: its only exercise
    # anywhere was `@assert length(counts) == 32` inside
    # .github/scripts/run_cuda_visuals.sh, a shell script that runs solely on
    # the self-hosted runner and is skipped for fork PRs.
    plain = Surrogate_Viz._plain_walker_histogram

    # bin_size = (max_walker + 1) / n_bins = 8/4 = 2, so bins cover
    # [0,2) [2,4) [4,6) [6,8).
    @test plain([0, 1, 2, 3, 4, 5, 6, 7], 4, 7) == [2, 2, 2, 2]
    @test plain([0, 0, 0], 4, 7) == [3, 0, 0, 0]
    @test plain(Int[], 4, 7) == [0, 0, 0, 0]

    # Boundary: max_walker itself must land in the last bin, not past it.
    @test plain([7], 4, 7) == [0, 0, 0, 1]

    @test_throws ArgumentError plain([-1], 4, 7)
    @test_throws ArgumentError plain([8], 4, 7)

    # Counts must always account for every valid input.
    for input in ([0, 3, 7], [1, 1, 1, 1], Int[])
        @test sum(plain(input, 4, 7)) == length(input)
    end
end

@testset "walker_density_bins_and_counts — edges and dispatch" begin
    walkers = [0, 63, 64, 1983, 1984, 2047]
    edges, counts = walker_density_bins_and_counts(walkers)
    @test edges == 0:64:2048
    @test counts == [2; 1; zeros(Int, 28); 1; 2]

    # The middle edge is exactly 8 or 50 in the fractional-width cases.
    # Dividing by a rounded Float32 or Float64 width can put it one bin early.
    cuda_ready = has_cuda() && Base.get_extension(Surrogate_Viz, :CUDABackendExt) !== nothing
    for (input, n_bins, max_walker) in (
        (walkers, 32, 2047), (Int[], 4, 7), ([0], 1, 0),
        ([7, 8, 9], 14, 15), ([49, 50, 51], 22, 99),
    )
        expected_edges = (0:n_bins) .* ((max_walker + 1) / n_bins)
        expected_counts = [
            count(w -> expected_edges[i] <= w < expected_edges[i + 1], input)
            for i in 1:n_bins
        ]
        cpu_edges, cpu_counts = @test_logs walker_density_bins_and_counts(
            input, CPUBackend(); n_bins, max_walker)
        @test cpu_edges == expected_edges
        @test cpu_counts == expected_counts
        if cuda_ready
            gpu_edges, gpu_counts = @test_logs walker_density_bins_and_counts(
                input, CUDABackend(); n_bins, max_walker)
            @test gpu_edges == cpu_edges
            @test gpu_counts == cpu_counts
        end
    end

    for histogram in (walker_density_bins_and_counts, Surrogate_Viz.cuda_best_walker_density_histogram)
        @test_throws ArgumentError histogram([0, -1])
        @test_throws ArgumentError histogram([2047, 2048])
        @test_throws ArgumentError histogram(Int[]; n_bins=0)
        @test_throws ArgumentError histogram(Int[]; n_bins=-1)
        @test_throws ArgumentError histogram(Int[]; max_walker=-1)
    end

    # Both public entry points must route through the same dispatch and agree.
    _, via_public = walker_density_bins_and_counts([0, 3, 7]; n_bins = 4, max_walker = 7)
    via_cuda_named = Surrogate_Viz.cuda_best_walker_density_histogram(
        [0, 3, 7]; n_bins = 4, max_walker = 7)
    @test via_public == via_cuda_named
end

@testset "walker density — GPU fallback is announced, not silent" begin
    # walker_density_bins_and_counts used to fall back to the CPU with no log
    # line at all, while every sibling dispatcher in kernels.jl warned. A caller
    # asking for the GPU path got the CPU one with no way to notice.
    if !has_cuda()
        @test_logs (:warn, r"CUDA is not functional") match_mode = :any begin
            walker_density_bins_and_counts([0, 1]; n_bins = 4, max_walker = 7)
        end
        # The named entry point warns on the same condition rather than
        # carrying its own divergent message.
        @test_logs (:warn, r"CUDA is not functional") match_mode = :any begin
            Surrogate_Viz.cuda_best_walker_density_histogram([0, 1]; n_bins = 4, max_walker = 7)
        end
    else
        # With CUDA functional the GPU path is taken and must not warn about
        # being unavailable.
        @test walker_density_bins_and_counts([0, 1]; n_bins = 4, max_walker = 7)[2] isa Vector
    end

    # The branch above is environment-dependent: under Pkg.test() CUDA is absent
    # so the fallback is exercised, but on the self-hosted runner `Pkg.add("CUDA")`
    # runs first and the fallback cannot be reached at all. Assert on the source
    # so both distinct messages are guarded in either environment — collapsing
    # them back into one (which is how the wrong "CUDA not available" text
    # survived in a branch where CUDA *was* functional) fails here.
    kernels_src = read(joinpath(@__DIR__, "..", "src", "kernels.jl"), String)
    @test occursin("CUDA is not functional", kernels_src)
    @test occursin("CUDABackendExt extension is not loaded", kernels_src)
    # Exactly one dispatch helper — the two public entry points must not grow
    # their own copies of the selection logic again.
    @test count(_ -> true, eachmatch(r"function _walker_histogram_dispatch", kernels_src)) == 1
    @test occursin("function prepare_path_raster", kernels_src)
    @test occursin("function prepare_spike_overlay", kernels_src)
end

@testset "is_finite_visual — quiet ticks vs NaN" begin
    @test is_finite_visual(0.0)
    @test is_finite_visual(1.0)
    @test is_finite_visual(32)
    @test !is_finite_visual(NaN)
    @test !is_finite_visual(Inf)
    @test !is_finite_visual(-Inf)
    @test !is_finite_visual(missing)
    @test !is_finite_visual("NaN")
end

@testset "prepare_path_raster — occupancy, NaN skip, CPUBackend" begin
    ticks = [1, 2, 3, 4]
    walkers = [0, 1, 6, 7]
    raster = prepare_path_raster(ticks, walkers, CPUBackend(); n_tick_bins=4, n_walker_bins=4, max_walker=7)

    @test length(raster.tick_edges) == 5
    @test length(raster.walker_edges) == 5
    @test size(raster.counts) == (4, 4)
    @test sum(raster.counts) == 4
    @test all(>=(0), raster.counts)
    @test raster.walker_edges[1] == 0
    @test raster.walker_edges[end] == 7

    # Non-finite tick/walker pairs are dropped, not rasterized as artifacts.
    dirty = prepare_path_raster(
        [1.0, NaN, 3.0, Inf],
        [0.0, 1.0, 6.0, 7.0],
        CPUBackend();
        n_tick_bins=4, n_walker_bins=4, max_walker=7,
    )
    @test sum(dirty.counts) == 2
    @test all(isfinite, dirty.counts)

    empty_raster = prepare_path_raster(Int[], Int[], CPUBackend(); n_tick_bins=4, n_walker_bins=4, max_walker=7)
    @test sum(empty_raster.counts) == 0
    @test size(empty_raster.counts) == (4, 4)

    @test_throws ErrorException prepare_path_raster([1, 2], [0], CPUBackend())
end

@testset "prepare_spike_overlay — NaN-robust mean, quiet zeros" begin
    ticks = [1, 2, 3, 4]
    walkers = [0, 0, 7, 7]
    # Two visits in the first walker bin: 10 Hz and a quiet 0 Hz tick.
    # Last bin: a real spike and a literal NaN (corinth-style hole).
    weights = [10.0, 0.0, 5.0, NaN]
    overlay = prepare_spike_overlay(
        ticks, walkers, weights, CPUBackend();
        n_tick_bins=4, n_walker_bins=4, max_walker=7,
    )

    @test size(overlay.intensity) == (4, 4)
    @test all(isfinite, overlay.intensity)
    @test count(isnan, overlay.intensity) == 0
    @test all(>=(0), overlay.intensity)

    # A NaN sibling in the same bin must not poison the finite sample.
    same_bin = prepare_spike_overlay(
        [1, 1], [0, 0], [5.0, NaN], CPUBackend();
        n_tick_bins=1, n_walker_bins=1, max_walker=7,
    )
    @test same_bin.intensity[1, 1] == 5.0

    # Occupancy fallback (walker-as-spike) when no firing series is supplied.
    visits = prepare_spike_overlay(ticks, walkers, CPUBackend(); n_tick_bins=4, n_walker_bins=4, max_walker=7)
    @test sum(visits.intensity) > 0
    @test all(isfinite, visits.intensity)

    # All-NaN weights → a zero grid, never NaN cells.
    nan_only = prepare_spike_overlay(
        [1, 2], [0, 7], [NaN, Inf], CPUBackend();
        n_tick_bins=2, n_walker_bins=2, max_walker=7,
    )
    @test all(==(0.0), nan_only.intensity)
    @test all(isfinite, nan_only.intensity)

    @test_throws ErrorException prepare_spike_overlay([1, 2], [0, 1], [1.0], CPUBackend())
end

@testset "path raster / spike overlay — GPU fallback is announced" begin
    ticks = [1, 2, 3]
    walkers = [0, 3, 7]
    if !has_cuda()
        @test_logs (:warn, r"CUDA is not functional") match_mode = :any begin
            prepare_path_raster(ticks, walkers; n_tick_bins=4, n_walker_bins=4, max_walker=7)
        end
        @test_logs (:warn, r"CUDA is not functional") match_mode = :any begin
            prepare_spike_overlay(ticks, walkers, [1.0, 0.0, 2.0]; n_tick_bins=4, n_walker_bins=4, max_walker=7)
        end
        cpu_forced = prepare_path_raster(ticks, walkers, CPUBackend(); n_tick_bins=4, n_walker_bins=4, max_walker=7)
        @test sum(cpu_forced.counts) == 3
    else
        cpu = prepare_path_raster(ticks, walkers, CPUBackend(); n_tick_bins=4, n_walker_bins=4, max_walker=7)
        gpu = prepare_path_raster(ticks, walkers, CUDABackend(); n_tick_bins=4, n_walker_bins=4, max_walker=7)
        @test cpu.counts == gpu.counts
        cpu_s = prepare_spike_overlay(ticks, walkers, [1.0, 0.0, 4.0], CPUBackend(); n_tick_bins=4, n_walker_bins=4, max_walker=7)
        gpu_s = prepare_spike_overlay(ticks, walkers, [1.0, 0.0, 4.0], CUDABackend(); n_tick_bins=4, n_walker_bins=4, max_walker=7)
        @test cpu_s.intensity ≈ gpu_s.intensity
        @test all(isfinite, gpu_s.intensity)
    end
end

@testset "first OLMoE math_logic tick raster — no NaN in grids" begin
    path = joinpath(@__DIR__, "..", "data", "math_logic_tick_telemetry.txt")
    @test isfile(path)
    ticks = Int[]
    walkers = Int[]
    for line in eachline(path)
        m = match(r"^tick=(\d+)\s+best_walker=(\d+)", line)
        m === nothing && continue
        push!(ticks, parse(Int, m.captures[1]))
        push!(walkers, parse(Int, m.captures[2]))
    end
    @test length(ticks) == 10000
    @testset "math_logic walker occupancy" begin
        @test count(==(746), walkers) == 8793  # 87.93% of the committed ticks
        groups = classify_walkers(DataFrame(best_walker = walkers))
        @test length(groups) == 17
        @test [g.id for g in groups if g.role == :attractor] == [746]
    end
    raster = prepare_path_raster(ticks, walkers, CPUBackend(); n_tick_bins=64, n_walker_bins=32, max_walker=2047)
    @test sum(raster.counts) == 10000
    overlay = prepare_spike_overlay(ticks, walkers, CPUBackend(); n_tick_bins=64, n_walker_bins=32, max_walker=2047)
    @test all(isfinite, overlay.intensity)
    @test count(isnan, overlay.intensity) == 0
end

using Surrogate_Viz: GrokOzempicFailure, GrokOzempicWarning, GrokOzempicReport, GrokOzempicBundle
using Surrogate_Viz: load_grok_ozempic_bundle, validate_grok_ozempic_bundle
using Surrogate_Viz: normalize_grok_ozempic_to_tables, normalize_grok_ozempic_dir, normalize_grok_ozempic_bundle_to_tables

@testset "GrokOzempic — passing bundle" begin
    fixture = joinpath(@__DIR__, "fixtures", "grok_ozempic", "pass")
    bundle = load_grok_ozempic_bundle(fixture)
    @test bundle.report.status == "PASS"
    @test bundle.report.source_tensor_count == 770
    @test bundle.report.artifact_tensor_count == 770
    @test bundle.report.router_count == 64
    @test bundle.report.protected_router_violations == 0
    @test bundle.report.byte_accounting_result == "match"
    @test isempty(bundle.report.failures)
    @test isempty(bundle.report.warnings)
end

@testset "GrokOzempic — failing bundle with failures and warnings" begin
    fixture = joinpath(@__DIR__, "fixtures", "grok_ozempic", "fail")
    bundle = load_grok_ozempic_bundle(fixture)
    @test bundle.report.status == "FAIL"
    @test bundle.report.source_tensor_count == 770
    @test bundle.report.artifact_tensor_count == 768
    @test bundle.report.protected_router_violations == 2
    @test bundle.report.byte_accounting_result == "mismatch"
    @test length(bundle.report.failures) == 3
    @test bundle.report.failures[1].category == "missing_tensor"
    @test bundle.report.failures[1].tensor == "blk.0.ffn_gate_inp.weight"
    @test bundle.report.failures[2].category == "router_policy_violation"
    @test bundle.report.failures[3].category == "shape_mismatch"
    @test length(bundle.report.warnings) == 2
    @test bundle.report.warnings[1].category == "unresolved_expert_projection"
end

@testset "GrokOzempic — warnings-only bundle" begin
    fixture = joinpath(@__DIR__, "fixtures", "grok_ozempic", "warnings_only")
    bundle = load_grok_ozempic_bundle(fixture)
    @test bundle.report.status == "PASS"
    @test isempty(bundle.report.failures)
    @test length(bundle.report.warnings) == 2
    @test bundle.report.unknown_unresolved_warning_count == 2
end

@testset "GrokOzempic — missing optional fields" begin
    fixture = joinpath(@__DIR__, "fixtures", "grok_ozempic", "missing_optional")
    bundle = load_grok_ozempic_bundle(fixture)
    @test bundle.report.status == "PASS"
    @test bundle.report.source_tensor_count == 0
    @test bundle.report.source_total_bytes == 0
    @test isempty(bundle.report.failures)
    @test isempty(bundle.report.warnings)
    @test haskey(bundle.report.extra, "artifact_tensor_count") == false
end

@testset "GrokOzempic — validate_grok_ozempic_bundle" begin
    valid_fixture = joinpath(@__DIR__, "fixtures", "grok_ozempic", "pass")
    is_valid, errors = validate_grok_ozempic_bundle(valid_fixture)
    @test is_valid
    @test isempty(errors)

    nonexistent = joinpath(@__DIR__, "fixtures", "grok_ozempic", "nonexistent")
    is_valid2, errors2 = validate_grok_ozempic_bundle(nonexistent)
    @test !is_valid2
    @test length(errors2) > 0
end

@testset "GrokOzempicNormalizer — normalize_grok_ozempic_bundle_to_tables" begin
    fixture = joinpath(@__DIR__, "fixtures", "grok_ozempic", "fail")
    runs_df, metrics_df, issues_df = normalize_grok_ozempic_bundle_to_tables(fixture)

    @test nrow(runs_df) == 1
    @test runs_df[1, :status] == "FAIL"
    @test runs_df[1, :source_tensor_count] == 770
    @test runs_df[1, :protected_router_violations] == 2

    @test nrow(metrics_df) == 6
    metric_names = metrics_df.metric_name
    @test "source_tensor_count" in metric_names
    @test "router_count" in metric_names
    @test "artifact_total_bytes" in metric_names

    @test nrow(issues_df) == 5
    @test sum(issues_df.severity .== "failure") == 3
    @test sum(issues_df.severity .== "warning") == 2
    @test "issue_category" in names(issues_df)
end

@testset "GrokOzempicNormalizer — normalize_grok_ozempic_dir smoke" begin
    fixture_root = joinpath(@__DIR__, "fixtures", "grok_ozempic")
    runs_df, metrics_df, issues_df = normalize_grok_ozempic_dir(fixture_root)

    @test nrow(runs_df) == 4
    status_vals = Set(runs_df.status)
    @test "PASS" in status_vals
    @test "FAIL" in status_vals
    @test nrow(metrics_df) > 0
    @test nrow(issues_df) > 0
end

@testset "GrokOzempicNormalizer — load failures are reported, not swallowed" begin
    # A bundle that fails to load is skipped. The returned tables look
    # identical whether that happened or not, so the caller has no way to
    # distinguish a partial ingest from a complete one unless it is announced.
    #
    # Built in a tempdir rather than adding a broken fixture to
    # test/fixtures/grok_ozempic/, which the smoke test above counts.
    mktempdir() do dir
        good = joinpath(dir, "good")
        mkpath(good)
        cp(joinpath(@__DIR__, "fixtures", "grok_ozempic", "pass", "validation.report.json"),
           joinpath(good, "validation.report.json"))

        broken = joinpath(dir, "broken")
        mkpath(broken)
        write(joinpath(broken, "validation.report.json"), "{ this is not valid json")

        # Non-strict: the good bundle still loads, and the skip is announced
        # with a count naming how many of how many failed.
        local runs_df
        @test_logs (:warn,) match_mode = :any begin
            runs_df, _, _ = normalize_grok_ozempic_dir(dir)
        end
        @test nrow(runs_df) == 1          # the good bundle survived
        @test !isempty(runs_df.bundle_path)

        # strict=true refuses to return a short table at all.
        @test_throws ErrorException normalize_grok_ozempic_dir(dir; strict = true)

        # The error names the failing path, so it is actionable.
        err = try
            normalize_grok_ozempic_dir(dir; strict = true)
            nothing
        catch e
            sprint(showerror, e)
        end
        @test err !== nothing
        @test occursin("broken", err)
        @test occursin("1 of 2", err)
    end

    # A directory with no failures must not warn about failures at all.
    mktempdir() do dir
        good = joinpath(dir, "good")
        mkpath(good)
        cp(joinpath(@__DIR__, "fixtures", "grok_ozempic", "pass", "validation.report.json"),
           joinpath(good, "validation.report.json"))
        runs_df, _, _ = normalize_grok_ozempic_dir(dir; strict = true)
        @test nrow(runs_df) == 1
    end
end

include("smoke_scripts_test.jl")
include("telemetry_provenance_test.jl")
include("telemetry_inventory.jl")
