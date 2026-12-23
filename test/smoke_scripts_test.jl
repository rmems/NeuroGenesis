# Smoke tests for the root-level entry-point scripts.
#
# These scripts are not part of the package and were, until recently, executed
# by nothing at all — no test and no CI job loaded them. That gap let a script
# ship with a load-time error that made it impossible to run (a TOML stdlib
# resolved by a UUID registered to no package, fixed in #51). The point of
# these tests is narrow but specific: prove each script still *loads*, and that
# loading it does not run its `main()`.
#
# Each script is included into a throwaway module so its constants and
# functions do not leak into the test session, and the active project is
# restored afterwards in case a script activates one at load time.

using Test
using Pkg

const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))

# Scripts that load Surrogate_Viz and alias it as SV. Listing them
# explicitly means dropping the binding is a failure, not a silently skipped
# assertion. import_corinth_runs.jl is deliberately absent — it has no SV.
const SCRIPTS_BINDING_SV = Set(["SAAQ_latent_discovery.jl", "plot_saaq1_5_validation.jl"])

"""
    smoke_include(relpath) -> (Module, before, after)

Load `relpath` (relative to the repo root) into a fresh anonymous module.

Returns the sandbox module, the active project before the include, and the
active project observed *immediately after* it. The caller compares those two
to detect a load-time `Pkg.activate`; the `finally` block below repairs the
damage, so checking after cleanup would always pass and prove nothing.
"""
function smoke_include(relpath::AbstractString)
    path = joinpath(REPO_ROOT, relpath)
    isfile(path) || error("smoke_include: no such script $(path)")
    before = Base.active_project()
    after = nothing
    sandbox = Module(Symbol("SmokeSandbox_", replace(relpath, r"[^A-Za-z0-9]" => "_")))
    # A module built at runtime has no `include` of its own — that is normally
    # created by the lowering of a `module ... end` block. Scripts that pull in
    # `src/Surrogate_Viz.jl` need it, so define one bound to this sandbox.
    Core.eval(sandbox, :(include(p) = Base.include(@__MODULE__, p)))
    try
        Base.include(sandbox, path)
        after = Base.active_project()
    finally
        # A script that calls Pkg.activate at load time would otherwise leave
        # the rest of the suite pointed at the wrong project. active_project()
        # resolves through LOAD_PATH and always yields a path, so there is no
        # `nothing` case to guard.
        if Base.active_project() != before
            Pkg.activate(before; io = devnull)
        end
    end
    return sandbox, before, after
end

function check_validation_dashboard(m)
    data = joinpath(REPO_ROOT, "data")
    path = joinpath(data, "math_logic_tick_telemetry.txt")
    ticks = m.load_tick_data(path)
    @test length(ticks.tick) == count(!isempty, eachline(path)) == 10_000
    @test ticks.tick == 1:10_000
    @test all(col -> all(ismissing, ticks[!, col]), m.HARDWARE_CHANNELS)

    latent = m.load_latent_data(joinpath(data, "snn_latent_telemetry.csv"))
    @test !hasproperty(latent, :tick)
    fig = m.build_dashboard(latent, ticks)
    @test length(fig.subplots) == 4
    @test fig[1][1][:y] == latent.saaq_delta_q_target
    @test fig[1][:yaxis][:guide] == m.SV.pretty_column(:saaq_delta_q_target)
    @test !occursin("1.5", fig[1][:title])
    @test occursin("Quarantined", fig[1][:title])
    @test !occursin("Validation", fig[1][:title])
    for i in 1:3
        @test fig[i][1][:x] == latent.timestamp_ms
        @test fig[i][:xaxis][:guide] == m.SV.pretty_column(:timestamp_ms)
    end
    @test fig[4][1][:x] == ticks.tick
    @test fig[4][:xaxis][:guide] == m.SV.pretty_column(:tick)

    mktempdir() do dir
        tick_path = joinpath(dir, "ticks.txt")
        write(tick_path, """
            tick=5 best_walker=42 elapsed_us=123
            tick=6 best_walker=7 elapsed_us=456 gpu_temp_c=60 gpu_power_w=2.5e2 cpu_tctl_c=77.5 cpu_package_power_w=0
            """)
        mixed = m.load_tick_data(tick_path)
        @test mixed.best_walker == [42, 7]
        @test mixed.elapsed_us == [123, 456]
        @test isequal(mixed.gpu_temp_c, [missing, 60.0])
        @test isequal(mixed.gpu_power_w, [missing, 250.0])
        @test isequal(mixed.cpu_tctl_c, [missing, 77.5])
        @test isequal(mixed.cpu_package_power_w, [missing, 0.0])

        write(tick_path, """
            cpu_package_power_w=24 elapsed_us=100 tick=8 extra=1 gpu_temp_c=NA best_walker=42 gpu_power_w=60
            invalid
            """)
        reordered = @test_logs (:warn, r"Invalid hardware") (:warn, r"Skipped malformed") m.load_tick_data(tick_path)
        @test only(reordered.tick) == 8
        @test only(reordered.elapsed_us) == 100
        @test only(reordered.best_walker) == 42
        @test only(reordered.cpu_package_power_w) == 24
        @test only(reordered.gpu_power_w) == 60
        @test ismissing(only(reordered.gpu_temp_c))

        too_large = big(typemax(Int)) + 1
        write(tick_path, """
            tick=10 best_walker=1 elapsed_us=20 gpu_temp_c=55
            elapsed_us=10 best_walker=2
            tick=11 elapsed_us=20 best_walker=-1
            tick=12 elapsed_us=30 tick=14 best_walker=3
            tick=$too_large best_walker=1 elapsed_us=20
            tick=11 best_walker=$too_large elapsed_us=20
            tick=12 best_walker=1 elapsed_us=$too_large
            tick=13 best_walker=2 elapsed_us=30
            """)
        bounded = @test_logs (:warn, r"Skipped malformed") m.load_tick_data(tick_path)
        @test bounded.tick == [10, 13]
        @test bounded.best_walker == [1, 2]
        @test bounded.elapsed_us == [20, 30]
        @test isequal(bounded.gpu_temp_c, [55.0, missing])

        latent_path = joinpath(dir, "latent.csv")
        for bad_time in ("NA", "", "Inf", "NaN")
            write(latent_path, """
                timestamp_ms,avg_pop_firing_rate_hz,routing_entropy,saaq_delta_q_target
                2,10,0.8,0.2
                10,12,0.7,0.1
                $bad_time,11,0.9,0.3
                """)
            @test_throws ["finite numeric timestamp_ms", latent_path] m.load_latent_data(latent_path)
        end
        write(latent_path, """
            timestamp_ms,avg_pop_firing_rate_hz,routing_entropy,saaq_delta_q_target,saaq_delta_q_v15_target,gpu_temp_c
            100.5,10,0.8,9,0.2,55
            100.1,12,0.7,8,0.1,54
            """)
        dual = m.load_latent_data(latent_path)
        fig = m.build_dashboard(dual, mixed)
        @test fig[1][:yaxis][:guide] == m.SV.pretty_column(:saaq_delta_q_v15_target)
        @test occursin("1.5", fig[1][:title])
        @test occursin("provenance unverified", fig[1][:title])
        mixed_sources = m.build_dashboard(dual, ticks)
        @test occursin("provenance unverified", mixed_sources[1][:title])
        @test occursin("Quarantined tick log", mixed_sources[1][:title])
        @test occursin("Quarantined tick log", mixed_sources[4][:title])
        @test fig[1][1][:x] == [100.1, 100.5]
        @test fig[1][1][:y] == [0.1, 0.2]
        @test fig[5][1][:x] == dual.timestamp_ms
        @test fig[6][1][:x] == mixed.tick
        @test isequal(fig[6][1][:y], [NaN, 60.0])

        # A single target between gaps has no line segment to draw.
        write(latent_path, """
            timestamp_ms,avg_pop_firing_rate_hz,routing_entropy,saaq_delta_q_target,gpu_temp_c
            1,10,0.7,,55.0
            3,12,0.8,0.2,NA
            8,13,0.9,,56.0
            """)
        sparse = @test_logs (:warn, r"Invalid hardware") m.load_latent_data(latent_path)
        @test isequal(sparse.gpu_temp_c, [55.0, missing, 56.0])
        sparse_fig = m.build_dashboard(sparse, mixed)
        @test isequal(sparse_fig[5][1][:y], [55.0, NaN, 56.0])
        target = sparse_fig[1][1]
        @test target[:x] == [1, 3, 8]
        @test isequal(target[:y], [NaN, 0.2, NaN])
        @test target[:markershape] == :circle

        # A malformed v1.5 sample leaves a gap without switching to the older target.
        write(latent_path, """
            timestamp_ms,avg_pop_firing_rate_hz,routing_entropy,saaq_delta_q_target,saaq_delta_q_v15_target
            1,10,0.7,0.7,0.2
            3,NA,NA,0.8,NA
            8,13,0.9,0.9,0.3
            """)
        latent_warning = (:warn, r"Invalid latent")
        partial = @test_logs (:warn, r"Invalid target") latent_warning latent_warning begin
            m.load_latent_data(latent_path)
        end
        partial_fig = m.build_dashboard(partial, mixed)
        @test partial_fig[1][1][:x] == [1, 3, 8]
        @test isequal(partial_fig[1][1][:y], [0.2, NaN, 0.3])
        @test isequal(partial_fig[2][1][:y], [10.0, NaN, 13.0])
        @test isequal(partial_fig[3][1][:y], [0.7, NaN, 0.9])
        @test all(i -> partial_fig[i][1][:markershape] == :circle, 1:3)
        partial.routing_entropy .= missing
        @test_throws "No finite values in routing_entropy" m.build_dashboard(partial, mixed)

        # A present but empty v1.5 target must not silently display the older target.
        dual.saaq_delta_q_v15_target = [missing, missing]
        @test_throws ErrorException m.build_dashboard(dual, mixed)
        @test_throws ErrorException m.build_dashboard(dual[:, 1:3], mixed)
    end
end

@testset "root scripts load without executing main()" begin
    # `PROGRAM_FILE` is the test runner, never the script under test, so the
    # `abspath(PROGRAM_FILE) == @__FILE__` guard in each script must be false
    # here. If a guard were missing, including the script would run its main()
    # and fail on missing data rather than returning a module.
    for script in (
        "import_corinth_runs.jl",
        "SAAQ_latent_discovery.jl",
        "SAAQ_quality_discovery.jl",
        "plot_saaq1_5_validation.jl",
    )
        @testset "$script" begin
            # Assign outside @test so a load failure surfaces as one error on
            # this line, not as a cascade of `m not defined` on every assertion
            # below it.
            m, before, after = smoke_include(script)
            @test m isa Module

            # main() must be *defined* but not to have run. If it had run, the
            # include would have thrown before reaching here.
            @test isdefined(m, :main)
            @test getfield(m, :main) isa Function

            # Loading must not have switched the active project. Compared at
            # the moment of the include, before cleanup could mask it.
            @test after == before

            # Any Surrogate_Viz binding the script sets up must resolve inside
            # the sandbox, not via Main. Reading it from Main appears to work
            # only because runtests.jl has already done `using Surrogate_Viz`.
            #
            # Scripts that are *expected* to bind SV assert its presence, so a
            # regression that drops the binding fails rather than skipping the
            # identity check below.
            if script in SCRIPTS_BINDING_SV
                @test isdefined(m, :SV)
            end
            if isdefined(m, :SV)
                @test isdefined(m, :Surrogate_Viz)
                @test getfield(m, :SV) === getfield(m, :Surrogate_Viz)
            end
            if script == "plot_saaq1_5_validation.jl"
                # The sandbox's methods were defined during this testset.
                Base.invokelatest(check_validation_dashboard, m)
            end
        end
    end
end

@testset "entry-point guards are present" begin
    # A guard that gets dropped in a refactor would silently re-arm the
    # execute-on-include behaviour, so assert on the source text too — the
    # load test above cannot distinguish "guard present" from "main() happened
    # to succeed with no arguments".
    for script in (
        "import_corinth_runs.jl",
        "SAAQ_latent_discovery.jl",
        "SAAQ_quality_discovery.jl",
        "plot_saaq1_5_validation.jl",
        "plot_latent_space.jl",
    )
        src = read(joinpath(REPO_ROOT, script), String)
        # Line-anchored: a bare substring match would also be satisfied by the
        # guard appearing only in a comment or string literal, so a half-removed
        # guard would still pass. This cannot prove the guard wraps main() —
        # the load test above covers that direction.
        @test occursin(r"(?m)^\s*if abspath\(PROGRAM_FILE\) == @__FILE__", src)
    end
end

@testset "scripts declare their own imports" begin
    # The compare scripts previously resolved stdlibs via
    # Base.require(Base.PkgId(Base.UUID(...))) with a hand-typed UUID; one of
    # them was wrong and the script could not load at all. Keep that idiom out
    # of the scripts these tests cover.
    for script in (
        "import_corinth_runs.jl",
        "SAAQ_latent_discovery.jl",
        "SAAQ_quality_discovery.jl",
        "plot_saaq1_5_validation.jl",
    )
        src = read(joinpath(REPO_ROOT, script), String)
        @test !occursin("Base.PkgId", src)
    end
end
