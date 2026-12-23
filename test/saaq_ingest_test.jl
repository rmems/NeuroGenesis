module SaaqIngestTests

using Test
using DataFrames
import Surrogate_Viz as SV

const BUNDLES = joinpath(@__DIR__, "fixtures", "bundles")
const PROJECT_BEFORE = Base.active_project()

module Ingest
include("../scripts/ingest_saaq_bundles.jl")
end

module Dashboard
include("../scripts/build_saaq_dashboard.jl")
end

module Baseline
include("../compare_saaq1_5_baseline_pair.jl")
end

module Lineup
include("../compare_full_lineup_saaq1_5.jl")
end

@testset "SAAQ warning sidecar reaches both reports" begin
    runs, metrics, warnings = SV.normalize_bundles_dir(BUNDLES; strict=true)
    @test nrow(warnings) == 1
    warning = only(eachrow(warnings))
    @test warning.run_id == "synthetic_fallback_run"
    @test warning.warning_category == "telemetry"
    @test warning.severity == "warning"
    @test ismissing(warning.tensor_name)
    @test occursin("synthetic fallback", warning.warning_message)

    html = Dashboard.build_dashboard_html(runs, metrics, warnings; date_label="fixture")
    md = Dashboard.build_summary_md(runs, metrics, warnings; date_label="fixture")
    @test occursin(r"synthetic_fallback_run.*class='col-warn'>1</td>", html)
    @test occursin(warning.warning_message, html)
    @test occursin(warning.warning_message, md)
end

@testset "Warning counts survive the CSV round trip" begin
    mktempdir() do dir
        input = mkpath(joinpath(dir, "input"))
        tables = joinpath(dir, "normalized")
        reports = joinpath(dir, "reports")
        write(joinpath(input, "run_manifest.json"), """
            {"run_id":"001","run_dir":"fixture","model_family":"example",
             "condition":"sviz_english_snn","telemetry_source":"synthetic_fallback"}
            """)
        write(joinpath(input, "warnings.jsonl"), """
            {"message":"0123"}
            {"message":"first\\rsecond","tensor_name":"layer.2"}
            """)
        redirect_stdout(devnull) do
            Ingest.main(["--strict", input, tables])
            Dashboard.main([tables, reports])
        end
        report = only(readdir(reports; join=true))
        html = read(joinpath(report, "dashboard.html"), String)
        md = read(joinpath(report, "summary.md"), String)
        @test occursin(r"<code>001</code>.*class='col-warn'>2</td>", html)
        @test occursin("<td>—</td><td>0123</td>", html)
        @test occursin("<td>first\rsecond</td><td>info</td><td>layer.2</td>", html)
        @test occursin("| `first second` | `info` | `layer.2` |", md)
        @test occursin("<td>example</td><td>synthetic_fallback</td>", html)
        @test occursin("| `001` | `—` | `0123` | `info` |", md)
    end
end

@testset "An existing warning path must be a file" begin
    mktempdir() do dir
        cp(joinpath(BUNDLES, "missing_optional", "run_manifest.json"), joinpath(dir, "run_manifest.json"))
        sidecar = mkdir(joinpath(dir, "warnings.jsonl"))
        valid, errors = SV.validate_saaq_bundle(dir)
        @test !valid && occursin(sidecar, only(errors))
        @test_throws sidecar SV.load_saaq_bundle(dir)
        @test_logs (:warn,) match_mode=:any begin
            @test_throws ["1 of 1", "strict=true"] SV.normalize_bundles_dir(dir; strict=true)
        end
    end
end

@testset "SAAQ partial ingest and strict mode" begin
    mktempdir() do dir
        good = mkpath(joinpath(dir, "good"))
        cp(joinpath(BUNDLES, "missing_optional", "run_manifest.json"), joinpath(good, "run_manifest.json"))
        write(joinpath(good, "warnings.jsonl"),
              """{"category":"routing","message":"a|b < c","tensor_name":"blk.0"}

                 {"category":"routing","message":"`a``b`","tensor_name":null}
                 """)
        bad_manifest = mkpath(joinpath(dir, "bad_manifest"))
        write(joinpath(bad_manifest, "run_manifest.json"), "{")
        bad_warning = joinpath(dir, "bad_warning")
        cp(good, bad_warning)
        write(joinpath(bad_warning, "warnings.jsonl"), "\ninvalid json\n")
        @test_throws "warnings.jsonl:2" SV.load_saaq_bundle(bad_warning)
        @test SV.validate_saaq_bundle(good) == (true, String[])
        valid, errors = SV.validate_saaq_bundle(bad_warning)
        @test !valid
        @test occursin(joinpath(bad_warning, "warnings.jsonl") * ":2", only(errors))

        summary = r"(?s)normalize_bundles_dir: 2 of 3 .*bad_manifest.*bad_warning"
        runs, metrics, warnings = @test_logs (:warn, summary) match_mode=:any SV.normalize_bundles_dir(dir)
        @test nrow(runs) == 1
        @test isequal(warnings.tensor_name, ["blk.0", missing])
        @test warnings.severity == ["info", "info"]
        html = Dashboard.build_dashboard_html(runs, metrics, warnings; date_label="fixture")
        md = Dashboard.build_summary_md(runs, metrics, warnings; date_label="fixture")
        @test occursin("<td>blk.0</td>", html)
        @test occursin("`blk.0`", md)
        @test occursin("a|b &lt; c", html)
        @test occursin("a\\|b < c", md)
        @test occursin("<td>`a``b`</td>", html)
        @test occursin("| ``` `a``b` ``` |", md)
        @test Dashboard.md_code_cell("a`b\r\nc|d") == "``a`b c\\|d``"

        @test_logs (:warn,) match_mode=:any begin
            @test_throws ["2 of 3", bad_manifest, bad_warning, "strict=true"] SV.normalize_bundles_dir(dir; strict=true)
        end
    end
end

@testset "Reject incomplete manifests before run ID deduplication" begin
    mktempdir() do dir
        input = mkpath(joinpath(dir, "input"))
        output = joinpath(dir, "reports")
        cp(joinpath(BUNDLES, "missing_optional"), joinpath(input, "good"))
        for (name, manifest, key) in (
            ("no_id", """{"run_dir":"a"}""", "run_id"),
            ("blank_id", """{"run_id":"  ","run_dir":"b"}""", "run_id"),
            ("no_dir", """{"run_id":"c"}""", "run_dir"),
        )
            path = mkpath(joinpath(input, name))
            write(joinpath(path, "run_manifest.json"), manifest)
            valid, errors = SV.validate_saaq_bundle(path)
            @test !valid && occursin(key, only(errors))
            @test_throws key SV.load_saaq_bundle(path)
        end

        runs, _, _ = @test_logs (:warn, r"normalize_bundles_dir: 3 of 4") match_mode=:any SV.normalize_bundles_dir(input)
        @test only(runs.run_id) == "test_missing_optional_20260528T120003"
        @test_logs (:warn,) match_mode=:any begin
            @test_throws ["3 of 4", "no_id", "blank_id", "no_dir", "strict=true"] Ingest.main(["--strict", input, output])
        end
        @test !ispath(output)
    end
end

@testset "Profile heatmap keeps provenance separate" begin
    model = first(SV.KNOWN_MODEL_SLUGS)
    runs = DataFrame(
        model_slug=fill(model, 5),
        condition=["sviz_math_logic", "sviz_math_logic", missing, missing, "baseline"],
        extra_condition=[missing, missing, "sviz_rust_syntax", missing, missing],
        prompt_profile=["rust_syntax", "math_logic", "math_logic", "english_snn", "math_logic"],
        telemetry_source=["csv_a", "synthetic_fallback", "csv_b", missing, "csv_c"],
        telemetry_provenance=fill("measured", 5),
    )
    cells = Dashboard.compute_heatmap_data(vcat(runs, runs[1:1, :]))
    @test cells == Dict(
        (model, "measured") => Dict("sviz_math_logic" => 2, "sviz_rust_syntax" => 1),
        (model, "synthetic_fallback") => Dict("sviz_math_logic" => 1),
        (model, "unknown") => Dict("sviz_english_snn" => 1),
    )
    panel = Dashboard.build_heatmap_panel(cells)
    @test occursin("Math &amp; Logic", panel)
    @test occursin("Rust Syntax", panel)
    @test occursin("English SNN", panel)
    @test occursin("synthetic_fallback", panel)
    @test isempty(Dashboard.build_heatmap_panel(Dashboard.compute_heatmap_data(DataFrame(run_id=["old"]))))
end

@testset "Historical comparisons refuse the current profile template" begin
    @test Base.active_project() == PROJECT_BEFORE
    path = Baseline.TEMPLATE_PATH
    @test path == Lineup.TEMPLATE_PATH
    runs = Baseline.load_selected_runs(path)
    @test all(r -> r["model"] in SV.KNOWN_MODEL_SLUGS, runs)
    @test Set(r["condition"] for r in runs) == Set(Dashboard.SVIZ_CONDITIONS)
    @test isempty(Lineup.full_lineup_runs(runs))

    mktempdir() do dir
        local_path = joinpath(dir, "selected_runs.toml")
        @test Baseline.comparison_manifest(local_path) == path
        cp(joinpath(@__DIR__, "fixtures", "selected_runs.toml"), local_path)
        @test Lineup.comparison_manifest(local_path) == local_path
    end
    report = ["no blessed runs matched", path, "Blocking criteria", "sviz_math_logic"]
    @test_throws [Baseline.SCRIPT_NAME; report] Baseline.main(; manifest_path=path, repeat_idx=0)
    @test_throws [Lineup.SCRIPT_NAME; report] Lineup.main(; manifest_path=path)
end

@testset "Historical pair selection and repeat diagnostics" begin
    legacy = [Dict("id" => c, "condition" => c, "blessed" => true, "campaign" => "baseline_csv",
                   "model" => "olmoe_baseline", "family" => "Olmoe", "repeat_idx" => 0,
                   "telemetry_source" => "csv_re4_path_tracing_telemetry", "rule" => "SaaqV1_5SqrtRate")
              for c in ("baseline", "treatment")]
    @test Baseline.blessed_pair(legacy, 0) == Tuple(legacy)
    @test_throws "Only repeat_idx blocked" Baseline.blessed_pair(legacy, 1)
    for run in legacy
        run["campaign"] = "full_lineup"
        run["model"] = first(SV.KNOWN_MODEL_SLUGS)
    end
    selected = Lineup.full_lineup_runs(legacy)
    @test Lineup.validate_pairs(selected, Lineup.MODEL_ORDER) == [first(SV.KNOWN_MODEL_SLUGS)]
end

end # module SaaqIngestTests
