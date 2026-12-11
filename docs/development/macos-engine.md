# macOS engine package

A standalone `nemo-speech` for Apple Silicon that a desktop app can download,
unpack into any folder, and run: the CLI and the local HTTP server with ASR,
diarization, and TitaNet speaker embeddings on Metal. The package contains no
models; the program downloads and manages them itself (`model list --json`,
`model pull NAME --progress-json`, `model rm NAME`, see the
[command-line guide](../cli.md#models-and-cache)).

## Build locally

```bash
scripts/package-macos.sh                 # version from VERSION
scripts/package-macos.sh --version 0.3.0-tiro1 --output-dir dist
```

The script needs macOS on arm64, Xcode command-line tools, CMake, Ninja, and
python3. It builds the static SentencePiece archive in `build/macos-package/deps/`
when missing, configures `build/macos-package` (Release, `GGML_METAL=ON` with
the Metal library embedded, `GGML_NATIVE=OFF`, macOS 13.3 deployment target; TTS, NMT,
speech-LLM, gRPC, microphone capture, tests, and examples off), and writes:

```text
dist/nemo-speech-VERSION-macos-arm64.tar.gz
dist/nemo-speech-VERSION-macos-arm64.tar.gz.sha256    # "<hex>  <file>", shasum -a 256 -c
```

Archive layout:

```text
nemo-speech-VERSION-macos-arm64/
  bin/nemo-speech                       rpath @executable_path/../lib
  lib/libnemo_speech_asr.dylib, lib/libggml*.0.dylib   rpath @loader_path
  share/nemo-speech/model-index.json    the model index the CLI reads
  share/licenses/nemo-speech/third_party/...
  LICENSE  NOTICE  THIRD_PARTY_NOTICES.md  README.md
```

Before packing, the script checks that every Mach-O file is arm64 only, built
for the deployment target, links only system libraries or `lib/`, has no rpath
outside the package, and does not contain the source tree path (sources are
compiled with `-ffile-prefix-map`). It then strips local symbols, signs every
file ad hoc, and runs `bin/nemo-speech --version` and `model list --json` from
a fresh extraction. `NOTICE` lists the attribution of converted models from the
index (`notice` fields).

## Release workflow

[`.github/workflows/macos-package.yml`](../../.github/workflows/macos-package.yml)
runs the script on a `macos-15` (arm64) runner:

| Trigger | Result |
|---|---|
| push of a tag `macos-vVERSION`, e.g. `macos-v0.3.0-tiro1` | archive and `.sha256` for `VERSION` attached to the release of that tag (created as a prerelease if missing; existing assets are replaced) |
| `workflow_dispatch` | archive for the `VERSION` file, kept as a workflow artifact for 7 days |

Hosted runners cannot run Metal inference, so the workflow only runs the
script's start-up checks. Test transcription on an Apple Silicon Mac before
pointing users at a release.

## Model files that are not on Hugging Face

An index entry can download a file from a direct HTTPS URL instead of a
Hugging Face repository: the artifact gets a `url` whose last path segment is
its `filename` (only `type: "file"`). The entry still names the source
repository and revision it was converted from, which also determine the cache
directory. `titanet-large` uses this for the converted TitaNet GGUF, published
as the asset `titanet-large.f32.gguf` of the release `models-titanet-large-1`.
`NEMO_SPEECH_MODEL_URL_PREFIX` redirects these downloads (HTTPS, loopback HTTP,
or `file://`) for tests and mirrors; the pinned size and SHA-256 still apply.
