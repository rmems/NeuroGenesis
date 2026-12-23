using NeuroGenesis
using JSON

function main(args)
    length(args) in 2:3 || error("usage: corpus.jl FACTORY_ROOT SEED [COUNT_PER_FAMILY]")
    seed = parse(UInt64, args[2])
    count = length(args) == 3 ? parse(Int, args[3]) : 4
    corpus = generate_corpus(args[1], seed; count)
    println(JSON.json(corpus))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
