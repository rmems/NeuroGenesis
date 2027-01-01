module NeuroGenesis

using JSON
using SHA

export trial_plan, golden_records, replay_reference, generate_corpus

const FAMILIES = (
    "spike-encoder-equivalence-pairs",
    "neuron-dynamics-counterfactuals",
    "synaptic-delay-causal-trajectories",
    "neuromodulator-credit-assignment",
    "temporal-memory-spike-challenges",
)

# Identity grammar from synthetic-factory's oracle-grounded/v1. The round
# namespaces record IDs, but intentionally does not change the scenario.
struct Trial
    family::String
    index::Int
    id::String
    seed::UInt64
end

function trial(family, index, seed, round)
    # FNV-1a over the UTF-8 label, then XOR the run seed (rng.seed_from_label).
    h = 0xcbf29ce484222325
    for byte in codeunits("$family:$index")
        h = (h ⊻ byte) * 0x00000100000001b3
    end
    id = string(family, "-r", lpad(round, 2, '0'), "-", lpad(index, 4, '0'))
    Trial(family, index, id, h ⊻ seed)
end

"""Plan a bounded run across all five families, with zero-based source indices."""
function trial_plan(seed::Integer; count::Integer=4, round::Integer=1)
    !(seed isa Bool) && 0 <= seed <= typemax(UInt64) || throw(ArgumentError("expected UInt64 seed"))
    !(count isa Bool) && 1 <= count <= 100 || throw(ArgumentError("expected 1:100 trials per family"))
    !(round isa Bool) && 1 <= round <= 99_999_999 || throw(ArgumentError("invalid round"))
    [trial(f, i, UInt64(seed), Int(round)) for f in FAMILIES for i in 0:Int(count)-1]
end

include("golden.jl")
include("replay.jl")
include("corpus.jl")
include("training_data.jl")

end
