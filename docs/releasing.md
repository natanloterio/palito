# Releasing

One version for everything: `Cargo.toml` `[package] version`. The bindings follow it.

1. Bump `version` in `Cargo.toml`, then align the bindings:

   ```sh
   python3 scripts/sync_versions.py          # rewrites pyproject.toml, package.json, Palito.csproj, pom.xml, the Java README
   python3 scripts/sync_versions.py --check  # exit 1 if any is stale
   ```

   Also update the `PALITO_VERSION=X.Y.Z` example in the README's install section.

2. Commit (`chore: release X.Y.Z`). On a machine with an NVIDIA GPU, from a clean checkout of the commit to be tagged, build the CUDA bundle and test it:

   ```sh
   git config core.hooksPath .githooks       # once per clone
   NVRTC_LIB_DIR=/usr/local/cuda-13/lib64 python3 scripts/smoke_release.py --build
   ```

   It installs the bundle with `install.sh` in an empty home and checks the replies of `chat` and `serve` (one and two slots) on small Llama-like and Qwen3 models. Hosted runners have no NVIDIA GPU, so nothing in CI covers this. The `pre-push` hook refuses a `v*` tag whose tree has not passed; it does not see tags created on GitHub, so do not create the tag there.

   Then tag `vX.Y.Z` and push the tag. `.github/workflows/release.yml` then publishes:

   | Registry | Package | Credential |
   |---|---|---|
   | crates.io | `palito` | `CARGO_REGISTRY_TOKEN` |
   | PyPI | `palito` | trusted publisher (workflow `release.yml`, environment `pypi`) |
   | npm | `palito` (maintained by the `gaiahub` org) | trusted publishing (workflow `release.yml`), with provenance |
   | NuGet | `Palito` | trusted publishing (policy `palito-release`: workflow `release.yml`, environment `nuget`) |
   | Maven Central | `io.github.natanloterio:palito` | `MAVEN_CENTRAL_USERNAME`, `MAVEN_CENTRAL_PASSWORD`, `GPG_PRIVATE_KEY`, `GPG_PASSPHRASE` |
   | Go | `github.com/natanloterio/palito/bindings/go` | none: the workflow pushes the tag `bindings/go/vX.Y.Z` |

   The workflow stops before uploading anything if a binding or the tag does not match `Cargo.toml`. The Go step runs after crates.io, and only while the repository is public (proxy.golang.org cannot fetch private modules).

   Packages wait only for the platforms they contain. crates.io and Go need no build, and PyPI gets the macOS wheel from its own job, so a missing Mac delays only that wheel, npm, NuGet and Maven Central. Those three hold the Linux, macOS and Windows libraries in one package that cannot change once published.

   A version that is already published is skipped, so a run can be repeated. To redo part of a release, run a workflow by hand:

   ```sh
   gh workflow run release.yml --ref vX.Y.Z -f dry_run=false -f only=pypi-macos   # or crates, pypi, npm, nuget, maven, go
   gh workflow run cli-bundles.yml -f tag=vX.Y.Z -f platform=macos-arm64          # rebuild the macOS bundle on the GitHub release
   ```

   `only` works on tags from the first release that has it. A published package cannot be replaced: a fix in the macOS library inside PyPI, npm, NuGet or Maven needs a new version.

3. Once every registry job of the release run has succeeded, create the GitHub release with the bundle tested in step 2 (do not rebuild it); the installer downloads this asset:

   ```sh
   gh release create vX.Y.Z target/dist/palito-X.Y.Z-linux-x86_64.tar.gz --title "Palito X.Y.Z"
   ```

   Publishing the release starts the `cli-bundles` workflow, which builds the macOS (Apple Silicon, Metal) and Windows (x86_64, Vulkan) bundles with the same `scripts/package.sh`, smoke-tests them (pull a small GGUF from Hugging Face, generate on the CPU) and attaches them to the release. To add them to an older release: Actions > cli-bundles > Run workflow with its tag. The README installs with `install.sh` / `install.ps1`, which always take the latest release, so it needs no version change.

   Hosted macOS runners are sometimes cancelled for capacity; rerun the failed jobs on the same tag (`gh run rerun <run> --failed`). Maven Central can take 20 minutes or more to validate a deployment.

**macOS runner.** The macOS jobs (`native-macos` in `release.yml`, `bundle` in `cli-bundles.yml`) run on a self-hosted Apple Silicon runner with the labels `self-hosted`, `macOS`, `ARM64`, because hosted macOS arm64 runners are often stuck in the queue. That Mac has to be on and online when a tag is pushed or a release is published; otherwise the job waits for it. It needs full Xcode (for `xcrun metal`), `git`, `python3` and `gh`; the workflow installs Rust itself. Pull requests always use the hosted `macos-latest`, so code from forks never runs on the Mac. To use the hosted runner for a manual run instead, pick `macos_runner: github` when you start the workflow; for tag pushes and published releases, set the repository variable first (`gh variable set MACOS_RUNNER --body github`). To register the Mac: Settings > Actions > Runners > New self-hosted runner (macOS, ARM64), then run it as a service with `./svc.sh install && ./svc.sh start`.

**Dry run:** Actions > release > Run workflow, with "dry_run" ticked (the default). Every package is built and checked (`cargo publish --dry-run`, `twine check`, `npm pack --dry-run`, `dotnet pack`, `mvn -P release verify`), and nothing is uploaded.

The crates.io package holds only the library, the CLI, the C header and the CUDA kernels (`include` in `Cargo.toml`). The bindings load `libpalito` at run time from `$PALITO_LIBRARY` or the installed bundle, so their packages do not include it.
