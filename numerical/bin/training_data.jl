using NeuroGenesis: TrainingData
using JSON

const MAX_DOCUMENT_BYTES = 8192

function validate_file(path)
    isfile(path) || return TrainingData.reject("unsupported_file")
    return validate_after_preflight(path)
end

function validate_after_preflight(path)
    # A path can change after the preflight. Check the opened file before reading.
    flags = Base.Filesystem.JL_O_RDONLY | Base.Filesystem.JL_O_NONBLOCK
    io = Base.Filesystem.open(path, flags)
    bytes = try
        isfile(stat(io)) || return TrainingData.reject("unsupported_file")
        read(io, MAX_DOCUMENT_BYTES + 1)
    finally
        close(io)
    end
    length(bytes) <= MAX_DOCUMENT_BYTES || return TrainingData.reject("too_large")
    raw = strip(String(bytes), (' ', '\t', '\r', '\n'))
    doc = JSON.parse(raw; dicttype=Dict{String,Any})
    result = TrainingData.validate(doc)
    # Reject ambiguous encodings (including repeated JSON keys).
    result.eligible && raw != TrainingData.canonical(doc) ?
        TrainingData.reject("noncanonical") : result
end

function main(args, output=stdout)
    if args == ["generate"] || args == ["generate", "--restricted"]
        println(output, TrainingData.canonical(TrainingData.fixture(; restricted=length(args) == 2)))
        return 0
    end
    if length(args) != 2 || first(args) != "validate"
        println(stderr, "usage: training_data.jl generate [--restricted] | validate FILE")
        return 2
    end
    verdict = try
        validate_file(args[2])
    catch err
        err isa InterruptException && rethrow()
        TrainingData.reject("unreadable")
    end
    println(output, JSON.json(verdict))
    return verdict.eligible ? 0 : 1
end

abspath(PROGRAM_FILE) == (@__FILE__) && exit(main(ARGS))
