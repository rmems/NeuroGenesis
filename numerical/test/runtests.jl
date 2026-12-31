using Test
using NeuroGenesis

@testset "trial identity and seed domain" begin
    plan = trial_plan(20260823)
    @test length(unique(t.id for t in plan)) == 20
    @test first(plan).id == "spike-encoder-equivalence-pairs-r01-0000"
    @test [t.seed for t in plan[1:4:end]] == UInt64[
        5704869768249026116, 3058983152473165854, 16117305821998293135,
        17734914579180124208, 10553095172456013022,
    ]
    @test trial_plan(0; count=1)[1].seed == ~trial_plan(typemax(UInt64); count=1)[1].seed
    second = trial_plan(20260823; round=2)
    @test first(second).seed == first(plan).seed
    @test first(second).id != first(plan).id
    for bad in (true, -1, big(2)^64)
        @test_throws ArgumentError trial_plan(bad)
    end
    for bad in (false, 0, -1, 101)
        @test_throws ArgumentError trial_plan(1; count=bad)
    end
    @test_throws ArgumentError trial_plan(1; round=0)
    @test_throws ArgumentError trial_plan(1; round=true)
end

@testset "fixture authentication" begin
    mktempdir() do root
        dir = mkpath(joinpath(root, "tests", "fixtures", "oracle-grounded", "golden-r01"))
        write(joinpath(dir, "manifest.json"), "{}")
        @test_throws "fixture digest mismatch" golden_records(root)
    end
    @test !isdefined(Main, :Surrogate_Viz)
    @test !any(id -> id.name in ("SymbolicRegression", "Plots", "CUDA"), keys(Base.loaded_modules))
end

if haskey(ENV, "SYNTHETIC_FACTORY")
    @testset "external pinned fixture" begin
        rows = golden_records(ENV["SYNTHETIC_FACTORY"])
        @test length(rows) == 20
        @test count(r -> r["validation"]["status"] == "rejected", rows) == 2
        @test all(r -> !r["validation"]["publishable"], rows)
    end
end

include("replay.jl")
include("corpus.jl")
include("leaky_integrator.jl")
include("training_data.jl")
