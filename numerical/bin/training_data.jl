using NeuroGenesis: TrainingData
using JSON

function main(args)
    if args == ["generate"] || args == ["generate", "--restricted"]
        println(TrainingData.canonical(TrainingData.fixture(; restricted=length(args) == 2)))
        return 0
    end
    if length(args) != 2 || first(args) != "validate"
        println(stderr, "usage: training_data.jl generate [--restricted] | validate FILE")
        return 2
    end
    verdict = try
        raw = strip(read(args[2], String))
        doc = JSON.parse(raw; dicttype=Dict{String,Any})
        result = TrainingData.validate(doc)
        # Reject ambiguous encodings (including repeated JSON keys).
        result.eligible && raw != TrainingData.canonical(doc) ?
            TrainingData.reject("noncanonical") : result
    catch err
        err isa InterruptException && rethrow()
        TrainingData.reject("unreadable")
    end
    println(JSON.json(verdict))
    return verdict.eligible ? 0 : 1
end

exit(main(ARGS))
