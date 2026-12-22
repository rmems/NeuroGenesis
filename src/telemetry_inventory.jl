# Standalone so discovery scripts and corpus tools can share the quarantine
# without loading the plotting or regression packages.
module TelemetryInventory

using CodecZlib: GzipDecompressor
using SHA: sha256
using TOML: parsefile

const ROOT = normpath(joinpath(@__DIR__, ".."))
const INVENTORY_PATH = joinpath(ROOT, "data", "telemetry_inventory.toml")

"""Map both checkout SHA-256 digests of each historical file to its repository path."""
function quarantine_index(path::AbstractString = INVENTORY_PATH)
    inventory = parsefile(path)
    inventory["schema_version"] == 1 || error("Unsupported telemetry inventory version")
    files = inventory["files"]
    # Version 1 covers four traces and the import index. Never silently drop a record.
    length(files) == 5 && allunique(f["path"] for f in files) ||
        error("Incomplete telemetry inventory")

    index = Dict{String,String}()
    for file in files
        file["status"] == "quarantined" || error("Unexpected telemetry admission status")
        for key in ("sha256", "sha256_alt_eol")
            digest = file[key]
            occursin(r"^[0-9a-f]{64}\z", digest) && !haskey(index, digest) ||
                error("Invalid or duplicate telemetry digest for $(file["path"])")
            index[digest] = file["path"]
        end
    end
    return index
end

# CSV.jl also recognizes gzip by magic bytes. Match the decoded data, and
# prevent a second layer of automatic decoding after the digest check.
is_gzip(bytes) = length(bytes) >= 2 && bytes[1] == 0x1f && bytes[2] == 0x8b

function telemetry_bytes(path::AbstractString)
    bytes = read(path)
    is_gzip(bytes) || return bytes
    payload = transcode(GzipDecompressor, bytes)
    is_gzip(payload) && throw(ArgumentError("Nested gzip input is unsupported: $path"))
    return payload
end

"""Identify a historical snapshot by digest or reserved location, including renamed copies."""
function historical_source(path::AbstractString, bytes=telemetry_bytes(path))
    index = quarantine_index()
    matched = get(index, bytes2hex(sha256(bytes)), nothing)
    matched === nothing || return matched
    for original in unique(values(index))
        samefile(path, joinpath(ROOT, original)) && return original
    end
    return nothing
end

"""
Return the exact bytes checked for discovery. A non-match says nothing about
the input's provenance, rights or eligibility for training.
"""
function discovery_input(path::AbstractString)
    bytes = telemetry_bytes(path)
    original = historical_source(path, bytes)
    original === nothing ||
        throw(ArgumentError("$path is quarantined historical data ($original). See data/README.md."))
    return bytes
end

end
