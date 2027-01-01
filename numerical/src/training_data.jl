module TrainingData

using JSON
using SHA

const SCHEMA = "neurogenesis/training-v1"
const SCOPE = "synaptic-forger/offline-synthetic-smoke"
const SEED = 33
const APPROVED_MANIFEST = "a5cdad261862831827115abcac65450aa17fde4723acaf89b7615431942b78ba"

canonical(x) = JSON.json(x; sort_keys=true)
digest(x) = bytes2hex(sha256(canonical(x)))

# Assign whole trajectories before deriving windows or paired interventions.
function examples()
    rows = Dict{String,Any}[]
    for (i, split) in enumerate(("train", "validation", "test"))
        parent = SEED + 34 * (i - 1)
        source = "pulse-$parent"
        for start in (0, 4), variant in ("base", "invert")
            pair = "$source-$start"
            input = [Int(xor(isodd(parent >> t), variant == "invert")) for t in start:start+3]
            # One-step recall, reset before each window. The first target is padding.
            push!(rows, Dict("id" => "$pair-$variant", "source" => source,
                             "parent_seed" => string(parent), "pair" => pair,
                             "variant" => variant, "start_tick" => start, "split" => split,
                             "reset" => [true, false, false, false],
                             "input" => [input], "target" => [[0; input[1:3]]],
                             "input_mask" => [fill(true, 4)],
                             "target_mask" => [[false, true, true, true]]))
        end
    end
    return rows
end

function fixture(; restricted=false)
    rows = examples()
    manifest = Dict{String,Any}(
        "schema" => SCHEMA, "generator" => "rmems/NeuroGenesis/bit-recall@1",
        "seed" => string(SEED), "provenance" => "project-authored synthetic pulses",
        "evidence" => "synthetic_fixture", "permitted_use" => restricted ? "research_only" : SCOPE,
        "eligible" => !restricted, "publishable" => false,
        "layout" => "channels_time", "dt_ms" => 1,
        "input" => Dict("channels" => ["pulse"], "units" => ["bit"], "shape" => [1, 4]),
        "target" => Dict("channels" => ["previous_pulse"], "units" => ["bit"], "shape" => [1, 4]),
        "rows_sha256" => digest(rows))
    return Dict{String,Any}("manifest" => manifest, "manifest_sha256" => digest(manifest), "rows" => rows)
end

function check_groups(rows)
    seen = Set{String}()
    owners = Dict{Tuple{String,String},String}()
    for row in rows
        row isa AbstractDict || return "invalid_row"
        fields = ("id", "split", "source", "parent_seed", "pair")
        all(k -> get(row, k, nothing) isa String && !isempty(row[k]), fields) || return "invalid_identity"
        row["id"] in seen && return "duplicate_identity"
        push!(seen, row["id"])
        split = row["split"]
        split in ("train", "validation", "test") || return "invalid_split"
        for key in ("source", "parent_seed", "pair")
            get!(owners, (key, row[key]), split) == split || return "split_overlap"
        end
    end
    return nothing
end

reject(reason) = (eligible=false, reason=reason)

function validate(doc)
    doc isa AbstractDict || return reject("invalid_document")
    get(doc, "schema", nothing) == "neurogenesis/pairs-v1" && return reject("research_only")
    m = get(doc, "manifest", nothing)
    m isa AbstractDict || return reject("invalid_manifest")
    get(m, "schema", nothing) == SCHEMA || return reject("unknown_schema")
    get(m, "permitted_use", nothing) == SCOPE || return reject("rights")
    get(m, "eligible", nothing) === true || return reject("ineligible")
    get(doc, "manifest_sha256", nothing) == digest(m) || return reject("manifest_hash")
    rows = get(doc, "rows", nothing)
    rows isa AbstractVector || return reject("invalid_rows")
    get(m, "rows_sha256", nothing) == digest(rows) || return reject("rows_hash")
    reason = check_groups(rows)
    isnothing(reason) || return reject(reason)

    # Independently replay the only approved generator. Comparing JSON also
    # distinguishes booleans from integers and excludes undeclared features.
    expected = fixture()
    canonical(rows) == canonical(expected["rows"]) || return reject("invalid_examples")
    doc["manifest_sha256"] == APPROVED_MANIFEST || return reject("unapproved_manifest")
    canonical(doc) == canonical(expected) || return reject("invalid_contract")
    return (eligible=true, reason="accepted", scope=SCOPE, manifest_sha256=APPROVED_MANIFEST)
end

end
