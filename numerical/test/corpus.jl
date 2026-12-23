@testset "paired observations and rejected evidence" begin
    oracle = Dict("id" => "lif-ref", "seed" => typemax(UInt64), "commit" => repeat("a", 40))
    measured = Dict("before" => Dict("spike_times_ms" => [2.5]),
                    "after" => Dict("spike_times_ms" => Float64[]))
    good = Dict{String,Any}("id" => "trial-a", "family" => "neuron-dynamics-counterfactuals",
                            "oracle" => oracle, "result" => Dict("measured" => measured),
                            "proposal_hash" => "proposal", "result_hash" => "result",
                            "candidate_prediction" => "never include this guess",
                            "validation" => Dict{String,Any}("status" => "accepted", "publishable" => false))
    bad = deepcopy(good)
    bad["id"] = "trial-b"
    bad["validation"] = Dict("status" => "rejected", "reasons" => ["invalid"])
    delete!(bad, "result")
    view = NeuroGenesis.numerical_view([good, bad], 17, 2, 1, oracle["commit"])
    @test_throws "empty reference" NeuroGenesis.numerical_view([], 17, 2, 1, oracle["commit"])
    @test_throws "source revision changed" NeuroGenesis.numerical_view([good, bad], 17, 2, 1, repeat("b", 40))
    @test !view.training_allowed && !view.publishable
    @test only(view.samples).seed == "18446744073709551615"
    @test only(view.samples).pair.before_ms == [2.5]
    @test isempty(only(view.samples).pair.after_ms)
    @test only(view.rejected).id == "trial-b"
    @test !occursin("guess", JSON.json(view))
    bad["validation"]["status"] = "unknown"
    @test_throws "unexpected disposition" NeuroGenesis.numerical_view([good, bad], 17, 2, 1, oracle["commit"])
    @test_throws ArgumentError generate_corpus("unused", true)
    @test_throws ArgumentError NeuroGenesis.measurements("unknown", measured)
end

if haskey(ENV, "SYNTHETIC_FACTORY")
    @testset "end-to-end numerical consumer" begin
        factory = ENV["SYNTHETIC_FACTORY"]
        rows = golden_records(factory)
        corpus = generate_corpus(factory, 20260823)
        @test length(corpus.samples) == 18
        @test length(corpus.rejected) == 2
        @test Set(r.family for r in corpus.samples) == Set(NeuroGenesis.FAMILIES)
        @test Set(r.id for r in corpus.rejected) ==
            Set(r["id"] for r in rows if r["validation"]["status"] == "rejected")
        for sample in corpus.samples
            row = only(filter(r -> r["id"] == sample.id, rows))
            @test sample.result_hash == row["result_hash"]
            @test sample.proposal_hash == row["proposal_hash"]
        end
        neuron = first(s for s in corpus.samples if s.family == "neuron-dynamics-counterfactuals")
        @test length(neuron.pair.before_ms) == 9
        @test length(neuron.pair.after_ms) == 4
    end

    @testset "repeatable fresh corpus" begin
        factory = ENV["SYNTHETIC_FACTORY"]
        seed, count, round = 47, 2, 3
        plan = trial_plan(seed; count, round)
        corpus = generate_corpus(factory, seed; count, round)
        @test JSON.json(corpus) == JSON.json(generate_corpus(factory, seed; count, round))
        @test (corpus.seed, corpus.count_per_family, corpus.round) == (string(seed), count, round)
        trials = vcat(corpus.samples, corpus.rejected)
        @test length(trials) == length(plan)
        @test Set((t.id, t.family, t.seed) for t in trials) ==
              Set((t.id, t.family, string(t.seed)) for t in plan)
    end
end
