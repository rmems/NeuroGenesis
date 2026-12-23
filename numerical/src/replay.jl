import LibGit2

const ADAPTER = joinpath(@__DIR__, "..", "adapter", "factory.py")

# Only fresh output from our adapter reaches this function. Validate again on
# the receiving side without recomputing Python's canonical JSON in Julia.
function receive(lines, plan)
    length(lines) == length(plan) || error("incomplete or extra reference output")
    map(lines, plan) do line, t
        row = JSON.parse(line; duplicate_keys=:error)
        check_identity(row, t)
        verdict = row["validation"]
        verdict["status"] in ("accepted", "rejected") && verdict["publishable"] === false ||
            error("unexpected disposition for $(t.id)")
        row
    end
end

function factory_revision(root)
    LibGit2.with(LibGit2.GitRepo(root)) do repo
        string(LibGit2.head_oid(repo))
    end
end

function check_revision(root, expected)
    factory_revision(root) == expected || error("Factory revision changed during replay")
end

function reference_run(factory, seed; count=4, round=1)
    plan = trial_plan(seed; count, round)
    root = realpath(factory)
    commit = factory_revision(root)
    request = JSON.json((; seed, round, commit, module_digest=REFERENCE_MODULE,
                         trials=[(t.family, t.index) for t in plan]))
    # Factory's own revision checks must also use the selected checkout.
    cmd = addenv(`python3 -I -B $ADAPTER $root`, "GIT_DIR"=>nothing,
                 "GIT_WORK_TREE"=>nothing, "GIT_COMMON_DIR"=>nothing,
                 "GIT_INDEX_FILE"=>nothing, "GIT_OBJECT_DIRECTORY"=>nothing,
                 "GIT_ALTERNATE_OBJECT_DIRECTORIES"=>nothing)
    # Wait for a successful subprocess exit before making any results visible.
    lines = readlines(pipeline(cmd; stdin=IOBuffer(request), stderr=stderr))
    check_revision(root, commit)
    rows = receive(lines, plan)
    all(row -> row["oracle"]["commit"] == commit, rows) || error("Factory revision mismatch")
    return rows
end

function compare_reference(original, regenerated)
    length(original) == length(regenerated) || error("run length changed")
    for (old, fresh) in zip(original, regenerated)
        # The live oracle identifies today's checkout. Check every other field,
        # including the original rejection reasons, hashes, units and stages.
        expected = deepcopy(old)
        expected["oracle"]["commit"] = fresh["oracle"]["commit"]
        isequal(expected, fresh) || error("reference drift for " * old["id"])
    end
    nothing
end

function verified_round(factory)
    original = golden_records(factory)
    regenerated = reference_run(factory, 20260823)
    compare_reference(original, regenerated)
    revision = only(unique(row["oracle"]["commit"] for row in regenerated))
    return original, revision
end

"""
    replay_reference(factory)

Regenerate the pinned 20-record plan with the existing Python measurement
engine and check receiver parity. Returns the original envelopes, preserving
their historical provenance. Requires a trusted POSIX Factory checkout.
"""
replay_reference(factory) = first(verified_round(factory))
