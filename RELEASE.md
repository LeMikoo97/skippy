# Releasing Skippy

Releases are published on GitHub in `Mesh-LLM/skippy` by
the **Release** workflow from `main`. The workflow writes the version commit
itself, so no version PR or hand-made tag is needed.

A release runs every day at 17:00 UTC with the next patch version: the patch
after the newest `vX.Y.*` tag for the workspace's `X.Y`. A day on which `main`
has no commits since its last release publishes nothing. To start a new `X.Y`
series, for example when the native ABI or another compatibility contract
changes, merge a PR that sets the workspace version to `X.Y.0`; the next release
uses that version unchanged.

Dispatch by hand with `just release vX.Y.Z` for a chosen version, or
`just release vX.Y.Z true` for a canary that publishes nothing. A prerelease
version such as `v1.2.3-rc.1` creates a prerelease. Keep the version tag
namespace protected from movement and deletion.

The workspace version is also the native runtime release identity and cache
directory. Every release therefore makes hosts download its runtime, and changed
runtime contents can never ship under an earlier release's identity.

`release.yml` stages the version commit, then calls the same `ci.yml` used by PRs and main in release CUDA
architecture mode. It requires thirteen complete bundles across four hosts.

| Platform | Bundles |
| --- | --- |
| macOS arm64 | CPU, Metal |
| Linux x86_64 | CPU, CUDA 12, CUDA 13, ROCm 7.2.4 |
| Linux arm64 | CPU, CUDA 12, CUDA 13 |
| Windows x86_64 | CPU, CUDA 12, CUDA 13, ROCm 7.2.0 |

The Windows bundles and Linux ROCm bundle require archive validation. Release
notes mark them as awaiting inference qualification.

Each `skippy-<tag>-<variant>.tar.gz` contains the backend-neutral CLI, its verified
native runtime under `native-runtimes/`, licenses and provenance. SHA-256 sidecars
and `release.json` bind the complete roster and source. Native manifests include
ABI and llama recipe identities. CUDA release products compile and advertise the
complete architecture lists from `ci/targets.json`; release preparation rejects
native-only CUDA products.

The release also publishes `native-runtimes.json`, the catalog a host reads to
download a runtime (`skippy runtime install`, and products that embed Skippy).
Each entry names one of the release archives and its SHA-256, and `release.json`
binds the catalog. The GitHub release contains the `skippy-*` archives, the
catalog, `release.json` and their checksums.

The publisher uploads to a source-bound draft, downloads every asset, checks all
hashes and the exact roster, then publishes. A partial draft may be resumed only
when existing assets have matching GitHub SHA-256 identities. Reruns upload only
missing assets; they cannot overwrite a published release or move a tag. A
conflicting draft is an error requiring investigation. Preserve diagnostics.

### Release notes

The draft carries GitHub-generated release notes against the newest stable tag
before the release (`release_notes_base`, selected in admission), so the body
contains one flat `## What's Changed` list plus the `Skippy source:` line. After
publication, the **release_notes** job regroups that list into
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/) sections with the
focused scripts under `scripts/` and `.agents/skills/release-notes/SKILL.md`:

- the link pass pairs commits with their pull requests and recovers entries
  GitHub credited only to a roll-up (it can only add entries);
- the deterministic pass classifies by the pull request title's Conventional
  Commits type (`feat` → Added, `fix` → Fixed, `ci` → Internal, …), with a
  `Release-Notes: <Section>` trailer as the override;
- an optional agent review pass (`SKIPPY_RELEASE_NOTES_AGENT_MODEL`
  repository variable) reclassifies what commit metadata cannot place;
  every failure keeps the deterministic notes.

Every gate preserves the set of referenced pull requests and the
` by @<author>` credit verbatim; evidence lands in the `release-notes-<tag>`
artifact. Stable releases only: prerelease notes are regenerated for the final
release from the same stable base. Write pull request titles in Conventional
Commits so the classifier can place them -- the `Check commit convention` CI
job enforces the title. Reformat an older release by hand with
`scripts/release-notes-generate.sh` (see the release-notes skill):
`DRY_RUN=true` only renders the candidate into the work directory and never
edits the release; applying it requires a second run without `DRY_RUN` and
with `RELEASE_NOTES_APPROVED=true` after setting that run's variables.

Stable releases and stable canaries compile the crates.io packages against the
verified Linux x64 CPU runtime without publication credentials. Run
`just release-crates plan` to see the packages declared for crates.io and their
dependency order. Each package uses the stable release's workspace version.
The **publish_crates** job runs after the GitHub release and uploads from its
verified tag. If publication stops partway through, rerun the failed job for the
same release. It skips indexed packages from the same commit and rejects
conflicting or yanked versions.

To enable crates.io publishing, configure the existing crate names for
[Trusted Publishing](https://crates.io/docs/trusted-publishing) with owner
`Mesh-LLM`, repository `skippy`, workflow `release.yml` and environment
`release`. For the first publication of any new crate names, set
`SKIPPY_CRATES_BOOTSTRAP_TOKEN` in the `release` environment to a crates.io token
with permission to publish new names and update the existing packages in that
release. Then set the repository variable `SKIPPY_PUBLISH_CRATES` to `true`.
The bootstrap job observes the [crates.io publishing rate limits](https://crates.io/docs/rate-limits)
and resumes after the registry's retry time for up to three hours.
After the first release, configure Trusted Publishing for the new names and
remove the bootstrap secret to use temporary credentials for subsequent releases.

After the GitHub release is published, the documentation job downloads the
exact `release-docs-site` artifact built by the shared validation workflow and
deploys it to `skippy.sh`. It does not rebuild the site. Configure the
`SKIPPY_DOCS_CLOUDFLARE_API_TOKEN` repository secret as described in
[CI prerequisites](ci/README.md) before creating a version tag.

No Apple Developer ID/notarization or Windows Authenticode identity is configured
by this extraction. If platform signing is added, it must precede final hashes
and require fresh verification; never reuse obsolete checksums after signing.

Download a release with the GitHub CLI. Sign in to access private releases.

```sh
gh release download v1.2.3 --repo Mesh-LLM/skippy \
  --pattern 'skippy-v1.2.3-linux-x86_64-cpu.tar.gz*'
sha256sum --check skippy-v1.2.3-linux-x86_64-cpu.tar.gz.sha256
tar -xzf skippy-v1.2.3-linux-x86_64-cpu.tar.gz
./skippy --version
```

Use `shasum -a 256 --check` on macOS or `Get-FileHash -Algorithm SHA256` on
Windows to compare against the sidecar before extracting. Keep `native-runtimes`
adjacent to the executable. Serving then works without a GitHub credential.
Automatic unauthenticated download from a private repository is not supported.

[CI prerequisites and bring-up gates](ci/README.md) cover runner/toolchain and
hardware qualification. Workflow syntax or a successful local CLI check does not
prove that the full release matrix has executed.
