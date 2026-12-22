# NeuroGenesis container

Build from the repository root. Docker uses Julia 1.12.0 on the CUDA 13.2.0
development image by default. The build and smoke check need no GPU.

```sh
docker build -t surrogate-viz:gpu .
```

The build installs system tools as root, then switches to `julia` (UID and
GID 10001) for dependency installation and runtime. Julia reads the root,
`dev`, and `scripts` projects and populates `/home/julia/.julia`. It resolves
dependencies during the build if the optional root `Manifest.toml` is absent.

## Non-root smoke check

Override the default test suite to check permissions and validate a synthetic
bundle offline. This uses the files in the image and skips precompilation.

```sh
docker run --rm --network none surrogate-viz:gpu sh -ec '
  id
  test "$(id -u)" -eq 10001
  test "$(id -g)" -eq 10001
  touch outputs/.smoke "$HOME/.julia/.smoke"
  exec julia --project=. --compiled-modules=no --compile=min \
    scripts/validate_saaq_bundle.jl test/fixtures/bundles/successful_synthetic/
'
```

Expect `Bundle validation passed` and exit code 0. A bind mount over `/app`
hides the image's workspace and its manifest. To persist results, mount only
`/app/outputs` and grant UID 10001 write access to the host directory.

## Sourcery finding (LIM-1441)

The 2026-12-17 `Manifest.toml` secret alert is a **false positive**. Julia
records dependency source trees with `git-tree-sha1` in the tracked
[`dev/Manifest.toml`](../dev/Manifest.toml). The flagged hash identifies
package contents and grants no access. No credential rotation is needed.
