using JSON

@testset "receiver refuses missing, misattributed or reordered measurements" begin
    plan = trial_plan(2; count=1)
    lines = map(plan) do t
        JSON.json((schema="oracle-grounded/v1", family=t.family, id=t.id,
                   generator=(seed=t.seed,), provenance=(kind="simulated",),
                   oracle=(seed=t.seed, id="stub", repo="rmems/synthetic-factory",
                           implementation="reference", runtime_bound=false,
                           module_digest=NeuroGenesis.REFERENCE_MODULE,
                           authority="reference-simulator", commit=repeat("a", 40)),
                   result=(produced_by="stub",), validation=(status="accepted", publishable=false)))
    end
    rows = NeuroGenesis.receive(lines, plan)
    @test length(rows) == 5
    @test_throws "incomplete" NeuroGenesis.receive(lines[1:end-1], plan)
    @test_throws "trial identity" NeuroGenesis.receive(reverse(lines), plan)
    for (block, key, bad) in (("oracle", "seed", 0), ("oracle", "runtime_bound", true),
                              ("result", "produced_by", "wrong"), ("validation", "publishable", true))
        changed = deepcopy(rows)
        changed[1][block][key] = bad
        @test_throws ErrorException NeuroGenesis.receive(JSON.json.(changed), plan)
    end
    changed = deepcopy(rows)
    changed[1]["oracle"]["commit"] = repeat("b", 40)
    @test isnothing(NeuroGenesis.compare_reference(rows, changed))
    changed[1]["validation"]["status"] = "rejected"
    @test_throws "reference drift" NeuroGenesis.compare_reference(rows, changed)
    @test rows[1]["oracle"]["commit"] == repeat("a", 40)
end

if haskey(ENV, "SYNTHETIC_FACTORY")
    @testset "live five-family reference replay" begin
        factory = ENV["SYNTHETIC_FACTORY"]
        original = golden_records(factory)
        @test_throws "revision changed during replay" NeuroGenesis.check_revision(factory, repeat("0", 40))
        mktempdir() do dir
            withenv("GIT_DIR"=>dir, "GIT_WORK_TREE"=>dir) do
                @test replay_reference(factory) == original
            end
        end
    end
end
