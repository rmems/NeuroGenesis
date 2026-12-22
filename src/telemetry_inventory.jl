# Standalone so discovery scripts and corpus tools can share the quarantine
# without loading the plotting or regression packages.
module TelemetryInventory

using CodecZlib: GzipDecompressorStream
using Mmap: mmap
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

# Keep the checked bytes independent of later edits to the source. Large
# captures spill to a private file instead of growing a second heap buffer.
function snapshot_bytes(input::IO)
    buffer = Vector{UInt8}(undef, 64 * 1024)
    n = readbytes!(input, buffer)
    eof(input) && return resize!(buffer, n)

    path, snapshot = mktemp()
    try
        while n > 0
            write(snapshot, view(buffer, 1:n))
            n = readbytes!(input, buffer)
        end
        seekstart(snapshot)
        return mmap(snapshot)
    finally
        close(snapshot)
        if Sys.iswindows()
            # Windows refuses unlink on an active mapping. Request deletion
            # on close so storage is released with the last mapped view.
            fs = Base.Filesystem
            close(fs.open(path, fs.JL_O_RDONLY | fs.JL_O_TEMPORARY))
        else
            rm(path; force=true)
        end
    end
end

function telemetry_bytes(path::AbstractString)
    isfile(path) || throw(ArgumentError("Telemetry file not found: $path"))
    payload = open(path) do io
        compressed = is_gzip(read(io, 2))
        seekstart(io)
        compressed || return snapshot_bytes(io)
        stream = GzipDecompressorStream(io)
        try
            return snapshot_bytes(stream)
        finally
            close(stream)
        end
    end
    is_gzip(payload) && throw(ArgumentError("Nested gzip input is unsupported: $path"))
    return payload
end

"""Identify a historical snapshot by digest or reserved location, including renamed copies."""
function historical_source(path::AbstractString, bytes=telemetry_bytes(path))
    index = quarantine_index()
    matched = get(index, bytes2hex(sha256(bytes)), nothing)
    matched === nothing || return matched
    isfile(path) || throw(ArgumentError("Telemetry file not found: $path"))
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
