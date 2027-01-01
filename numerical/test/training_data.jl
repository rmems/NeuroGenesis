using NeuroGenesis: TrainingData

function rehash!(doc)
    doc["manifest"]["rows_sha256"] = TrainingData.digest(doc["rows"])
    doc["manifest_sha256"] = TrainingData.digest(doc["manifest"])
    return doc
end

@testset "training-v1 synthetic reader pins" begin
    root = joinpath(@__DIR__, "fixtures", "training-v1")
    pins = ("a5cdad261862831827115abcac65450aa17fde4723acaf89b7615431942b78ba",
            "9878a07234f45ca9b6db96707f2bef56dee71162b8ef5b8e9d9e83769b22239f")
    for (i, file) in enumerate(("eligible.json", "restricted.json"))
        raw = strip(read(joinpath(root, file), String))
        doc = JSON.parse(raw; dicttype=Dict{String,Any})
        @test doc["manifest_sha256"] == TrainingData.digest(doc["manifest"]) == pins[i]
        @test TrainingData.digest(doc["rows"]) == doc["manifest"]["rows_sha256"] ==
              "1466076cacb993825f50c747eecb971a85a434b26cea5e3932757418c0bde2b8"
        for _ in 1:2
            @test raw == TrainingData.canonical(TrainingData.fixture(; restricted=i == 2))
        end
        result = TrainingData.validate(doc)
        @test result.eligible == (i == 1)
        @test result.reason == ("accepted", "rights")[i]
        rows = doc["rows"]
        @test length(unique(r["input"] for r in rows)) == 12
        @test [r["split"] for r in rows] == repeat(["train", "validation", "test"]; inner=4)
        for r in rows
            @test r["target"][1][2:4] == r["input"][1][1:3]
            @test r["reset"] == [true, false, false, false]
            @test r["target_mask"] == [[false, true, true, true]]
        end
    end
end

@testset "training-v1 integrity does not grant approval" begin
    doc = TrainingData.fixture()
    doc["manifest"]["generator"] = "rmems/NeuroGenesis/bit-recall@2"
    @test TrainingData.validate(doc).reason == "manifest_hash"
    rehash!(doc)
    @test doc["manifest_sha256"] != TrainingData.APPROVED_MANIFEST
    @test TrainingData.validate(doc) == (eligible=false, reason="unapproved_manifest")

    doc = TrainingData.fixture()
    doc["oracle"] = 42
    @test TrainingData.validate(doc) == (eligible=false, reason="invalid_contract")
end

@testset "training-v1 fail closed even after rehashing" begin
    check(doc) = TrainingData.validate(doc).reason
    @test check(Dict("schema" => "neurogenesis/pairs-v1", "eligible" => true)) == "research_only"
    doc = TrainingData.fixture()
    doc["rows"][1]["input"][1][1] = 2
    @test check(doc) == "rows_hash"
    @test check(rehash!(doc)) == "invalid_examples"
    doc = TrainingData.fixture()
    doc["manifest"]["dt_ms"] = 0
    @test check(doc) == "manifest_hash"
    @test check(rehash!(doc)) == "unapproved_manifest"
    delete!(doc["manifest"], "permitted_use")
    @test check(rehash!(doc)) == "rights"
    for (key, value, reason) in (("eligible", 1, "ineligible"), ("schema", "v9", "unknown_schema"),
                                 ("provenance", "unverified", "unapproved_manifest"),
                                 ("layout", "time_channels", "unapproved_manifest"))
        doc = TrainingData.fixture()
        doc["manifest"][key] = value
        @test check(rehash!(doc)) == reason
    end
    for key in ("id", "source", "parent_seed", "pair")
        doc = TrainingData.fixture()
        rows = doc["rows"]
        rows[7][key] = rows[1][key]
        @test check(rehash!(doc)) == (key == "id" ? "duplicate_identity" : "split_overlap")
    end
    for (key, value) in (("input", [Any[true, 0, 0, 0]]), ("target_mask", [[true]]),
                         ("reset", fill(false, 4)), ("oracle", 42), ("input", [[nothing]]))
        doc = TrainingData.fixture()
        doc["rows"][1][key] = value
        @test check(rehash!(doc)) == "invalid_examples"
    end
end

include(joinpath(@__DIR__, "..", "bin", "training_data.jl"))

@testset "training-v1 CLI file boundaries" begin
    function verdict(path)
        out = IOBuffer()
        code = main(["validate", path], out)
        result = JSON.parse(String(take!(out)))
        @test result["eligible"] === (code == 0)
        return code, result["reason"]
    end
    mktempdir() do dir
        @test verdict(dir) == (1, "unsupported_file")
        if Sys.isunix()
            fifo = joinpath(dir, "fifo")
            run(`mkfifo $fifo`)
            @test verdict(fifo) == (1, "unsupported_file")

            # Simulate a FIFO substituted after the pathname check. A blocking
            # open would stall Julia itself, so enforce the deadline externally.
            script = joinpath(@__DIR__, "..", "bin", "training_data.jl")
            project = dirname(Base.active_project())
            probe = """
                include(ARGS[1])
                @assert validate_after_preflight(ARGS[2]) == (eligible=false, reason="unsupported_file")
                """
            cmd = `$(Base.julia_cmd()) --startup-file=no --project=$project -e $probe $script $fifo`
            child = run(cmd; wait=false)
            try
                @test timedwait(() -> process_exited(child), 30) == :ok
            finally
                process_running(child) && kill(child, Base.SIGKILL)
                wait(child)
            end
            @test success(child)
        end
        path = joinpath(dir, "fixture.json")
        restricted = TrainingData.fixture(; restricted=true)
        restricted["extra"] = true
        write(path, TrainingData.canonical(restricted))
        @test verdict(path) == (1, "rights")
        raw = TrainingData.canonical(TrainingData.fixture())
        padded = " \t\r\n" * raw * repeat(" ", 8192 - 4 - sizeof(raw))
        @test write(path, padded) == 8192
        @test verdict(path) == (0, "accepted")
        write(path, padded * " ")
        @test verdict(path) == (1, "too_large")
        for text in ("\u00a0" * raw, raw * "\u00a0")
            write(path, text)
            @test first(verdict(path)) == 1
        end
    end
end
