# Keep numerical observations separate from questions, model guesses and
# family-specific labels. Each pair is one indivisible trial, not two samples.
function measurements(family, m)
    if family == "spike-encoder-equivalence-pairs"
        a, b = m["encoding_a"], m["encoding_b"]
        return (encoding_a=a["encoding"], encoding_b=b["encoding"],
                reconstruction_a=a["reconstruction"], reconstruction_b=b["reconstruction"])
    elseif family == "neuron-dynamics-counterfactuals"
        return (before_ms=m["before"]["spike_times_ms"], after_ms=m["after"]["spike_times_ms"])
    elseif family == "synaptic-delay-causal-trajectories"
        return (before_ms=m["before"]["first_arrival_ms"], after_ms=m["after"]["first_arrival_ms"])
    elseif family == "neuromodulator-credit-assignment"
        p = m["plasticity"]
        return (weights_before=p["weights_before"], weights_after=p["weights_after"])
    elseif family == "temporal-memory-spike-challenges"
        return (delay_ms=m["delay_ms"], baseline=m["baseline"]["output_spike_counts"],
                cue_ablation=m["probes"]["cue_ablation"]["output_spike_counts"])
    end
    throw(ArgumentError("unsupported family: $family"))
end

function numerical_view(rows, seed, count, round, commit)
    isempty(rows) && error("empty reference run")
    samples, rejected = NamedTuple[], NamedTuple[]
    for row in rows
        oracle = row["oracle"]
        oracle["commit"] == commit || error("source revision changed since reference replay")
        # Decimal strings preserve all 64 bits in consumers using binary64 JSON numbers.
        identity = (id=row["id"], family=row["family"], seed=string(oracle["seed"]),
                    oracle_id=oracle["id"], proposal_hash=row["proposal_hash"],
                    result_hash=row["result_hash"])
        verdict = row["validation"]
        if verdict["status"] == "rejected"
            push!(rejected, (; identity..., reasons=verdict["reasons"]))
        elseif verdict["status"] == "accepted" && verdict["publishable"] === false
            pair = measurements(row["family"], row["result"]["measured"])
            push!(samples, (; identity..., pair))
        else
            error("unexpected disposition for " * row["id"])
        end
    end
    source = (repo="rmems/synthetic-factory", commit, dirty=nothing,
              module_digest=REFERENCE_MODULE, fixture_sha256=GOLDEN_MANIFEST,
              authority="reference-simulator", runtime_bound=false)
    return (schema="neurogenesis/pairs-v1", seed=string(seed), count_per_family=count, round,
            source, intended_use="research_only", training_allowed=false, publishable=false,
            samples, rejected)
end

"""
    generate_corpus(factory, seed; count=4, round=1)

Check the reference migration before running a new bounded trial plan.
Keep rejected identities and reasons out of the paired measurements.
"""
function generate_corpus(factory, seed::Integer; count::Integer=4, round::Integer=1)
    trial_plan(seed; count, round)  # refuse invalid requests before starting the adapter
    _, revision = verified_round(factory)
    rows = reference_run(factory, seed; count, round)
    numerical_view(rows, seed, count, round, revision)
end
