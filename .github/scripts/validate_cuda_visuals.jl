using CUDA
using Random
using Surrogate_Viz

CUDA.versioninfo()
@assert CUDA.functional() "CUDA.jl could not initialize a usable GPU"
@assert Base.get_extension(Surrogate_Viz, :CUDABackendExt) !== nothing "CUDA extension did not load"

ticks = 1:100
walkers = rand(MersenneTwister(2844), 1:2047, length(ticks))
backend = Surrogate_Viz.CUDABackend()

_, counts = walker_density_bins_and_counts(walkers, backend; n_bins=32, max_walker=2047)
@assert length(counts) == 32
@assert sum(counts) == length(ticks)

raster = prepare_path_raster(ticks, walkers, backend; n_tick_bins=32, n_walker_bins=16, max_walker=2047)
@assert sum(raster.counts) == length(ticks)
@assert all(isfinite, raster.counts)

overlay = prepare_spike_overlay(
    ticks, walkers, Float64.(walkers), backend; n_tick_bins=32, n_walker_bins=16, max_walker=2047,
)
@assert all(isfinite, overlay.intensity)
println("CUDA visual kernel checks passed on ", CUDA.name(CUDA.device()))
