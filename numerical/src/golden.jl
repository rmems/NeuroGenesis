# Pinned reference fixture at rmems/synthetic-factory d91a019d5cfbd005873c978df619322ac0f34a1d.
# This receipt authenticates only these fixture bytes. It grants no use rights.
const GOLDEN_MANIFEST = "767d9d2593efeb8ca4f6241531d041d8730f44b08d39f81a19ba5f196edc78e8"
const REFERENCE_MODULE = "sha256:8a9a6ca7f12b8593c90e3b8cddff6462194c660fff3ffe4442553bb4d8b9dcf7"

function pinned_text(path, expected; manifest=false)
    # Only the manifest can be checked out with CRLF. Payloads are LF by contract.
    bytes = open(io -> read(io, 1_048_577), path)
    length(bytes) <= 1_048_576 || error("oversized fixture: $path")
    body = String(bytes)
    manifest && (body = replace(body, "\r\n" => "\n"))
    bytes2hex(sha256(body)) == expected || error("fixture digest mismatch: $path")
    body
end

function check_identity(row, t::Trial)
    oracle = row["oracle"]
    row["schema"] == "oracle-grounded/v1" && row["family"] == t.family &&
        row["id"] == t.id || error("unexpected trial identity for $(t.id)")
    for side in (row["generator"], oracle)
        seed = side["seed"]
        seed isa Integer && !(seed isa Bool) && seed == t.seed || error("seed mismatch for $(t.id)")
    end
    oracle["repo"] == "rmems/synthetic-factory" &&
        oracle["implementation"] == "reference" && oracle["runtime_bound"] === false &&
        oracle["authority"] == "reference-simulator" && oracle["module_digest"] == REFERENCE_MODULE &&
        row["provenance"]["kind"] == "simulated" &&
        row["result"]["produced_by"] == oracle["id"] || error("unexpected authority for $(t.id)")
end

"""
    golden_records(factory)

Read the pinned round-one fixture from a local Synthetic Factory checkout.
Return all envelopes in trial order, including rejections. No oracle is run
and no training, publication or measurement claim is inferred.
"""
function golden_records(factory)
    root = joinpath(factory, "tests", "fixtures", "oracle-grounded", "golden-r01")
    manifest = JSON.parse(pinned_text(joinpath(root, "manifest.json"), GOLDEN_MANIFEST; manifest=true))
    plan = trial_plan(manifest["seed"]; count=manifest["count_per_family"], round=manifest["round"])
    by_id = Dict{String,Any}()
    for family in FAMILIES, status in ("accepted", "rejected")
        name = "$family/$status-r01.jsonl"
        info = manifest["files"][name]
        body = pinned_text(joinpath(root, name), info["sha256"])
        lines = collect(eachline(IOBuffer(body)))
        length(lines) == info["records"] || error("wrong fixture count in $name")
        for line in lines
            row = JSON.parse(line)
            row["validation"]["status"] == status || error("misfiled record in $name")
            haskey(by_id, row["id"]) && error("duplicate record in $name")
            by_id[row["id"]] = row
        end
    end
    length(by_id) == length(plan) || error("incomplete reference run")
    map(plan) do t
        row = by_id[t.id]
        check_identity(row, t)
        row
    end
end
