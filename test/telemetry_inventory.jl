module TelemetryInventoryTests

using Test
using SHA: sha256
using CodecZlib: GzipCompressor
using TOML

include("../src/telemetry_inventory.jl")
using .TelemetryInventory: ROOT, INVENTORY_PATH, quarantine_index, discovery_input, historical_source

@testset "Historical data inventory and renamed copies" begin
    files = TOML.parsefile(INVENTORY_PATH)["files"]
    index = quarantine_index()
    mktempdir() do dir
        copy_path = joinpath(dir, "unrelated.csv")
        for file in files
            path = joinpath(ROOT, file["path"])
            @testset "$(file["path"])" begin
                @test file["status"] == "quarantined"
                @test_throws "quarantined" discovery_input(path)
                raw = read(path)
                @test bytes2hex(sha256(raw)) in (file["sha256"], file["sha256_alt_eol"])
                lf = replace(String(raw), "\r\n" => "\n")
                crlf = replace(lf, "\n" => "\r\n")
                @test file["git_eol"] in ("LF", "CRLF")
                original, alternate = file["git_eol"] == "LF" ? (lf, crlf) : (crlf, lf)
                @test sizeof(original) == file["bytes"]
                @test countlines(IOBuffer(original)) - endswith(path, ".csv") == file["rows"]
                for (key, text) in (("sha256", original), ("sha256_alt_eol", alternate))
                    write(copy_path, text)
                    digest = bytes2hex(sha256(read(copy_path)))
                    @test file[key] == digest
                    @test index[digest] == file["path"]
                    @test_throws "quarantined" discovery_input(copy_path)
                end
            end
        end
    end
end

module Importer
include("../import_corinth_runs.jl")
end

@testset "Imports leave the tracked historical index intact" begin
    original = "data/corinth_runs/imported_runs_index.csv"
    @test Importer.INDEX_PATH == joinpath(ROOT, "data", "corinth_runs", "imported_runs_index.local.csv")
    @test historical_source(joinpath(ROOT, original), codeunits("id,source_run_dir\n")) == original
end

@testset "Check gzip payloads before CSV decoding" begin
    mktempdir() do dir
        path = joinpath(dir, "renamed.csv")
        snapshot = read(joinpath(ROOT, "data", "snn_latent_telemetry.csv"))
        write(path, transcode(GzipCompressor, snapshot))
        @test_throws "quarantined" discovery_input(path)
        independent = Vector{UInt8}(codeunits("value\n1\n"))
        compressed = transcode(GzipCompressor, independent)
        write(path, compressed)
        @test discovery_input(path) == independent
        write(path, transcode(GzipCompressor, compressed))
        @test_throws "Nested gzip" discovery_input(path)
    end
end

@testset "Telemetry snapshots and missing input paths" begin
    mktempdir() do dir
        path = joinpath(dir, "capture.csv")
        @test_throws "Telemetry file not found: $path" discovery_input(path)
        data = Vector{UInt8}(codeunits(repeat("1,2,3\n", 50_000)))
        for source in (data, transcode(GzipCompressor, data))
            write(path, source)
            snapshot = withenv("TMPDIR"=>dir, "TMP"=>dir, "TEMP"=>dir) do
                discovery_input(path)
            end
            @test readdir(dir) == ["capture.csv"]
            write(path, "changed\n")
            @test snapshot == data
            rm(path)
            @test_throws "Telemetry file not found: $path" historical_source(path, snapshot)
        end
    end
end

@testset "Invalid quarantine inventories fail closed" begin
    mktempdir() do dir
        path = joinpath(dir, "inventory.toml")
        @test_throws "inventory.toml" quarantine_index(path)
        inventory = TOML.parsefile(INVENTORY_PATH)
        for edit in (
            files -> pop!(files),
            files -> files[1]["status"] = "admitted",
            files -> files[1]["sha256"] = "unknown",
            files -> files[1]["sha256_alt_eol"] = files[2]["sha256"],
        )
            invalid = deepcopy(inventory)
            edit(invalid["files"])
            open(io -> TOML.print(io, invalid), path, "w")
            @test_throws ErrorException quarantine_index(path)
        end
    end
end

module Hardware
include("../SAAQ_discovery.jl")
end
module Latent
include("../SAAQ_latent_discovery.jl")
end
module Quality
include("../SAAQ_quality_discovery.jl")
end

module LatentSpace
include("../plot_latent_space.jl")
end

@testset "Latent-space plots flag either historical input" begin
    function plot_title(ticks, firing=nothing)
        df, weights = LatentSpace.load_dashboard_inputs(ticks, firing)
        fig = LatentSpace.build_dashboard(df; firing=weights, use_cuda=false)
        return fig[1][:title]
    end
    label = "Quarantined historical diagnostic"
    @test occursin(label, plot_title(joinpath(ROOT, "data", "math_logic_tick_telemetry.txt")))
    mktempdir() do dir
        ticks = joinpath(dir, "synthetic.txt")
        open(ticks, "w") do io
            for i in 1:2_000
                println(io, "tick=$i best_walker=$(i % 64) elapsed_us=10")
            end
        end
        @test !occursin(label, plot_title(ticks))
        firing = joinpath(dir, "renamed.csv")
        cp(joinpath(ROOT, "data", "snn_latent_telemetry.csv"), firing)
        @test occursin(label, plot_title(ticks, firing))
    end
end

@testset "Quality output locations" begin
    outputs = joinpath(ROOT, "outputs")
    withenv("OUT_DIR"=>nothing) do
        @test Quality.out_dir_for("input.csv") == joinpath(outputs, "quality_discovery", "input")
    end
    withenv("OUT_DIR"=>joinpath("outputs", "custom", "run")) do
        @test Quality.out_dir_for("input.csv") == joinpath(outputs, "custom", "run")
    end
    for invalid in ("", outputs, joinpath(ROOT, "data"))
        withenv("OUT_DIR"=>invalid) do
            @test_throws ArgumentError Quality.out_dir_for("input.csv")
        end
    end
end

@testset "Discovery rejects historical inputs before fitting or writing" begin
    mktempdir(joinpath(ROOT, "outputs")) do dir
        path = joinpath(dir, "external.csv")
        out = joinpath(dir, "results")
        withenv("TELEMETRY_PATH" => path, "QUALITY_CSV" => path, "OUT_DIR" => out,
                "ROW_LIMIT" => "1", "SR_ITERATIONS" => "0",
                "FEATURE_COLS" => "gpu_temp_c", "TARGET_COL" => "gpu_power_w") do
            cp(joinpath(ROOT, "data", "hardware_telemetry.csv"), path)
            @test_throws "quarantined" Hardware.main()
            @test_throws "quarantined" Quality.main()
            @test !ispath(out)
            withenv("TELEMETRY_PATH" => nothing) do
                @test_throws "TELEMETRY_PATH is required" Hardware.main()
            end
            cp(joinpath(ROOT, "data", "snn_latent_telemetry.csv"), path; force = true)
            @test_throws "quarantined" Latent.load_latent_features(path)

            # Independent synthetic inputs can still exercise each pipeline.
            write(path, join(Latent.REQUIRED_COLS, ",") * "\n1,2,3,4,5\n")
            X, y = Latent.load_latent_features(path)
            @test size(X) == (4, 1)
            @test y == [5.0]

            write(path, "gpu_temp_c,gpu_power_w,cpu_package_power_w\n40,10,20\n")
            @test Hardware.main() === nothing
            Quality.main()
            @test isfile(joinpath(out, "sr_manifest.json"))
        end
    end
end

end
