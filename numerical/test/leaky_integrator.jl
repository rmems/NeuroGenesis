include("fixtures/leaky_integrator.jl")

@testset "offline leaky integrator fixture" begin
    fixture = leaky_integrator_fixture(UInt64(47))
    @test fixture == leaky_integrator_fixture(UInt64(47))
    @test fixture.trajectories != leaky_integrator_fixture(UInt64(48)).trajectories
    @test fixture.metadata.evidence == "known-law-recovery"
    @test length(fixture.metadata.source_sha256) == 64

    fit = filter(t -> t.split == :fit, fixture.trajectories)
    holdout = filter(t -> t.split == :holdout, fixture.trajectories)
    @test (length(fit), length(holdout)) == (8, 4)
    @test Set(t.group for t in fit) == Set(2:5)
    @test Set(t.group for t in holdout) == Set((1, 6))
    @test isempty(intersect(Set(t.drive for t in fit), Set(t.drive for t in holdout)))
    for population in (fit, holdout)
        drives = Set(t.drive for t in population)
        @test length(drives) == length(population) ÷ 2
        for drive in drives
            starts = [first(t.voltage) for t in population if t.drive == drive]
            @test length(starts) == length(unique(starts)) == 2
        end
    end

    # Estimate the one-step law from fit transitions alone. Evaluate it
    # recursively on each held-out drive using only its initial observation.
    inputs = [v - t.drive for t in fit for v in t.voltage[1:end-1]]
    targets = [v - t.drive for t in fit for v in t.voltage[2:end]]
    decay = sum(inputs .* targets) / sum(abs2, inputs)
    @test -fixture.metadata.dt / log(decay) ≈ fixture.metadata.tau

    for t in holdout
        rollout = accumulate((v, _) -> t.drive + decay * (v - t.drive),
                             t.time[2:end]; init=first(t.voltage))
        @test maximum(abs, rollout .- t.voltage[2:end]) < 1e-12
    end
end
