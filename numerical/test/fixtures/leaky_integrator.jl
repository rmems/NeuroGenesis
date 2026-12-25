using Random: Xoshiro, rand
using SHA: sha256

# Dimensionless subthreshold dynamics with a constant drive u.
# Solve tau * dv/dt = u - v analytically, without the Factory simulator
# or a discovery library. The time constant is fixed across both splits.
function leaky_integrator_fixture(seed::UInt64)
    rng = Xoshiro(seed)
    tau = 2.0
    dt = 0.1
    time = range(0.0; step=dt, length=41)
    trajectories = map(1:6) do group
        # Each drive defines a parameter group. Give each group two initial
        # conditions and reserve both outer drive regimes for holdout.
        drive = group - 3.5
        split = group in (1, 6) ? :holdout : :fit
        map((-1.0, 1.0)) do side
            initial = drive + side * (0.5 + rand(rng))
            voltage = [drive + (initial - drive) * exp(-t / tau) for t in time]
            (; group, split, drive, time, voltage)
        end
    end
    metadata = (
        fixture="leaky-integrator-v1",
        evidence="known-law-recovery",
        source_sha256=bytes2hex(open(sha256, @__FILE__)),
        seed=string(seed),
        julia_version=string(VERSION),
        dt,
        tau,
    )
    return (; metadata, trajectories=collect(Iterators.flatten(trajectories)))
end
