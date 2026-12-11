#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Build and package the standalone macOS arm64 Metal engine: the nemo-speech CLI and HTTP
# server with ASR, diarization and speaker embeddings. Models are not included; the
# program downloads them itself (nemo-speech model pull).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="$ROOT/build/macos-package"
output_dir="$ROOT/dist"
version=
min_macos=13.3
jobs="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"

usage() {
    cat <<'EOF'
Usage: scripts/package-macos.sh [OPTION ...]

Builds a Release Metal build for arm64 and writes
  DIST/nemo-speech-VERSION-macos-arm64.tar.gz
  DIST/nemo-speech-VERSION-macos-arm64.tar.gz.sha256   ("<hex>  <file>")

Options:
  --build-dir DIR      CMake build directory (default: build/macos-package)
  --output-dir DIR     Destination for the archive and checksum (default: dist)
  --version VERSION    Archive version (default: NEMO_SPEECH_VERSION from VERSION)
  --min-macos VERSION  Deployment target (default: 13.3)
  --jobs N             Parallel build jobs
  -h, --help

Archive layout: nemo-speech-VERSION-macos-arm64/{bin/nemo-speech, lib/*.dylib,
share/nemo-speech/model-index.json, share/licenses/ (third-party), LICENSE, NOTICE,
THIRD_PARTY_NOTICES.md, README.md}. The Metal shaders are embedded in libggml-metal; every Mach-O file
is ad-hoc signed and links only system libraries or lib/ (rpath
@executable_path/../lib).
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-dir|--output-dir|--version|--min-macos|--jobs)
            [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }
            case "$1" in
                --build-dir) build_dir=$2 ;;
                --output-dir) output_dir=$2 ;;
                --version) version=$2 ;;
                --min-macos) min_macos=$2 ;;
                --jobs) jobs=$2 ;;
            esac
            shift 2
            ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ "$(uname -s)" == Darwin ]] || { echo "error: macOS packages are built on macOS" >&2; exit 1; }
if [[ -z "$version" ]]; then
    version="$(sed -n 's/^NEMO_SPEECH_VERSION:[[:space:]]*//p' "$ROOT/VERSION")"
fi
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+([-.][0-9A-Za-z.-]+)?$ ]] || {
    echo "error: invalid package version '$version'" >&2
    exit 2
}
for command_name in cmake ninja otool lipo install_name_tool codesign strip tar gzip shasum python3; do
    command -v "$command_name" >/dev/null 2>&1 || {
        echo "error: required command not found: $command_name" >&2
        exit 1
    }
done
mkdir -p "$output_dir"
build_dir="$(cd "$(dirname "$build_dir")" && pwd)/$(basename "$build_dir")"
output_dir="$(cd "$output_dir" && pwd)"

# SentencePiece must be the project-built static archive: Homebrew's links a shared abseil
# that the package cannot carry. It is built for the package's deployment target, inside
# the build directory so that other build directories keep their own SentencePiece.
export MACOSX_DEPLOYMENT_TARGET="$min_macos"
dependency_prefix="$build_dir/deps"
spm_prefix="$dependency_prefix/sentencepiece"
spm_minos="$(otool -l "$spm_prefix/lib/libsentencepiece.a" 2>/dev/null |
    awk '$1 == "minos" { print $2; exit }' || true)"
if [[ "$spm_minos" != "$min_macos" ]] || grep -q "$ROOT" "$spm_prefix/lib/libsentencepiece.a"; then
    spm_work="$dependency_prefix/sentencepiece-build"
    rm -rf "$spm_work/build"
    CFLAGS="-ffile-prefix-map=$spm_work/source/=sentencepiece/" \
        CXXFLAGS="-ffile-prefix-map=$spm_work/source/=sentencepiece/" \
        JOBS="$jobs" PREFIX="$spm_prefix" "$ROOT/scripts/build_sentencepiece_static.sh" "$spm_work"
fi

# Only what serve needs: ASR, diarization (with TitaNet speaker embeddings) and HTTP.
# GGML_NATIVE=OFF keeps the CPU code runnable on every Apple Silicon generation.
cmake -S "$ROOT" -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_ARCHITECTURES=arm64 \
    -DCMAKE_OSX_DEPLOYMENT_TARGET="$min_macos" \
    -DCMAKE_C_FLAGS="-ffile-prefix-map=$ROOT/=" \
    -DCMAKE_CXX_FLAGS="-ffile-prefix-map=$ROOT/=" \
    -DCMAKE_OBJC_FLAGS="-ffile-prefix-map=$ROOT/=" \
    -DGGML_METAL=ON \
    -DGGML_METAL_EMBED_LIBRARY=ON \
    -DGGML_NATIVE=OFF \
    -DGGML_LLAMAFILE=ON \
    -DNEMO_SPEECH_GGML_PATCHED=OFF \
    -DNEMO_SPEECH_BUILD_ASR=ON \
    -DNEMO_SPEECH_BUILD_DIAR=ON \
    -DNEMO_SPEECH_BUILD_HTTP=ON \
    -DNEMO_SPEECH_BUILD_TTS=OFF \
    -DNEMO_SPEECH_BUILD_NMT=OFF \
    -DNEMO_SPEECH_BUILD_SPEECHLM=OFF \
    -DNEMO_SPEECH_BUILD_S2S=OFF \
    -DNEMO_SPEECH_BUILD_GRPC=OFF \
    -DNEMO_SPEECH_BUILD_MIC_CAPTURE=OFF \
    -DNEMO_SPEECH_WITH_NORM=OFF \
    -DNEMO_SPEECH_DEPENDENCY_PREFIX="$dependency_prefix" \
    -DSENTENCEPIECE_STATIC_LIB="$spm_prefix/lib/libsentencepiece.a" \
    -DSENTENCEPIECE_INCLUDE_DIR="$spm_prefix/include" \
    -DNEMO_SPEECH_BUILD_TESTS=OFF \
    -DNEMO_SPEECH_BUILD_EXAMPLES=OFF \
    -DNEMO_SPEECH_BUILD_TOOLS=OFF
cmake --build "$build_dir" --parallel "$jobs"

package_name="nemo-speech-${version}-macos-arm64"
archive="$output_dir/${package_name}.tar.gz"
work_dir="$(mktemp -d "${TMPDIR:-/tmp}/nemo-speech-macos-package.XXXXXX")"
trap 'rm -rf "$work_dir"' EXIT HUP INT TERM
stage="$work_dir/install"
package_root="$work_dir/$package_name"
cmake --install "$build_dir" --prefix "$stage" >/dev/null
mkdir -p "$package_root/bin" "$package_root/lib" "$package_root/share/nemo-speech"

cp "$stage/bin/nemo-speech" "$package_root/bin/"
cp "$stage/share/nemo-speech/model-index.json" "$package_root/share/nemo-speech/"
cp "$ROOT/LICENSE" "$ROOT/THIRD_PARTY_NOTICES.md" "$package_root/"
if [[ -d "$stage/share/licenses/nemo-speech/third_party" ]]; then
    mkdir -p "$package_root/share/licenses/nemo-speech"
    cp -R "$stage/share/licenses/nemo-speech/third_party" "$package_root/share/licenses/nemo-speech/"
fi

# Copy the @rpath libraries the CLI loads, transitively, under the names it links.
pending=("$package_root/bin/nemo-speech")
while [[ ${#pending[@]} -gt 0 ]]; do
    file="${pending[0]}"
    pending=("${pending[@]:1}")
    while IFS= read -r dependency; do
        name="${dependency#@rpath/}"
        [[ -e "$package_root/lib/$name" ]] && continue
        [[ -f "$stage/lib/$name" ]] || { echo "error: $file needs $dependency, not installed" >&2; exit 1; }
        cp -L "$stage/lib/$name" "$package_root/lib/$name"
        chmod u+w "$package_root/lib/$name"
        pending+=("$package_root/lib/$name")
    done < <(otool -L "$file" | tail -n +2 | awk '{ print $1 }' | grep '^@rpath/' || true)
done

# The CLI finds lib/ through @executable_path; each library through @loader_path.
binary="$package_root/bin/nemo-speech"
while IFS= read -r rpath; do
    install_name_tool -delete_rpath "$rpath" "$binary"
done < <(otool -l "$binary" | awk '$1 == "cmd" { cmd = $2 } cmd == "LC_RPATH" && $1 == "path" { print $2 }')
install_name_tool -add_rpath "@executable_path/../lib" "$binary"
for library in "$package_root"/lib/*.dylib; do
    while IFS= read -r rpath; do
        install_name_tool -delete_rpath "$rpath" "$library"
    done < <(otool -l "$library" | awk '$1 == "cmd" { cmd = $2 } cmd == "LC_RPATH" && $1 == "path" { print $2 }')
    install_name_tool -add_rpath "@loader_path" "$library"
done

python3 -I - "$ROOT/NOTICE" "$ROOT/models/index.json" "$package_root/NOTICE" <<'PY'
import json, sys, textwrap
notice, index, output = sys.argv[1:]
text = open(notice, encoding="utf-8").read().rstrip() + "\n"
models = [m for m in json.load(open(index, encoding="utf-8"))["models"] if m.get("notice")]
if models:
    text += (
        "\nModels\n\nThis package contains no model weights. Models are downloaded on demand\n"
        "('nemo-speech model pull') under their own licenses, listed by\n"
        "'nemo-speech model list --json'. Notices for converted models:\n"
    )
    for model in models:
        text += "\n" + textwrap.fill(model["notice"], 78, break_on_hyphens=False, break_long_words=False) + "\n"
        text += f"License: {model['license']} ({model['license_url']})\n"
        for artifact in model["artifacts"]:
            if artifact.get("url"):
                text += f"Download: {artifact['url']}\n"
open(output, "w", encoding="utf-8").write(text)
PY

cat > "$package_root/README.md" <<EOF
# nemo-speech ${version} for macOS (Apple Silicon, Metal)

Speech recognition, speaker diarization and speaker embeddings as a local
command and HTTP server, built from NeMo-Speech.cpp. Requires macOS ${min_macos}
or newer on Apple Silicon. Runs from any folder.

    bin/nemo-speech --version
    bin/nemo-speech model list --json          # models, roles, download state
    bin/nemo-speech model pull nemotron-3.5 --progress-json
    bin/nemo-speech model rm nemotron-3.5
    bin/nemo-speech serve --asr-model nemotron-3.5 \\
        --diar-model nemotron-3-diarization --spk-model titanet-large --port 8080

Models are cached in ~/Library/Caches/NeMoSpeech/models; set
NEMO_SPEECH_MODEL_DIR to use another directory. Downloads use /usr/bin/curl.
Documentation: https://github.com/muthmann/NeMo-Speech.cpp/blob/main/docs/cli.md
EOF

# Every Mach-O file: arm64 only, deployment target, and dependencies inside the package.
failures="$work_dir/failures"
: > "$failures"
macho_files=("$binary" "$package_root"/lib/*.dylib)
for file in "${macho_files[@]}"; do
    archs="$(lipo -archs "$file")"
    [[ "$archs" == arm64 ]] || echo "$file: built for '$archs', expected arm64" >> "$failures"
    minos="$(otool -l "$file" | awk '$1 == "minos" { print $2; exit }')"
    [[ "$minos" == "$min_macos" || -z "$minos" ]] ||
        echo "$file: requires macOS $minos, expected $min_macos" >> "$failures"
    while IFS= read -r dependency; do
        case "$dependency" in
            /usr/lib/*|/System/Library/*) ;;
            @rpath/*)
                [[ -e "$package_root/lib/${dependency#@rpath/}" ]] ||
                    echo "$file: $dependency is not in the package" >> "$failures"
                ;;
            *) echo "$file: links $dependency, outside the package" >> "$failures" ;;
        esac
    done < <(otool -L "$file" | tail -n +2 | awk '{ print $1 }' | grep -v "^@rpath/$(basename "$file")\$" || true)
    while IFS= read -r rpath; do
        case "$rpath" in
            @executable_path/*|@loader_path|@loader_path/*) ;;
            *) echo "$file: rpath $rpath points outside the package" >> "$failures" ;;
        esac
    done < <(otool -l "$file" | awk '$1 == "cmd" { cmd = $2 } cmd == "LC_RPATH" && $1 == "path" { print $2 }')
done
# Source paths are mapped away (-ffile-prefix-map) so binaries do not name the build host.
if grep -q "$ROOT" "$binary" "$package_root"/lib/*.dylib 2>/dev/null; then
    grep -l "$ROOT" "$binary" "$package_root"/lib/*.dylib |
        sed 's/$/: contains the source tree path/' >> "$failures"
fi
if [[ -s "$failures" ]]; then
    echo "error: the package is not self-contained:" >&2
    sed 's/^/  /' "$failures" >&2
    exit 1
fi

# Strip local symbols, then ad-hoc sign: install_name_tool invalidates the linker's
# signature, and arm64 macOS refuses to run unsigned code.
for file in "$package_root"/lib/*.dylib "$binary"; do
    strip -x "$file"
    codesign --force --sign - "$file"
done

source_date_epoch="${SOURCE_DATE_EPOCH:-$(git -C "$ROOT" log -1 --format=%ct 2>/dev/null || echo 0)}"
stamp="$(date -u -r "$source_date_epoch" +%Y%m%d%H%M.%S)"
find "$package_root" -exec touch -h -t "$stamp" {} +
(cd "$work_dir" && find "$package_name" -print | LC_ALL=C sort > "$work_dir/files")
COPYFILE_DISABLE=1 tar --no-mac-metadata --no-xattrs --uid 0 --gid 0 --uname root --gname wheel \
    -C "$work_dir" -n -T "$work_dir/files" -cf - | gzip -n -9 > "$archive"
(cd "$output_dir" && shasum -a 256 "$(basename "$archive")" > "$(basename "$archive").sha256")

# Smoke test from a fresh folder: the binary starts, finds its libraries and its index.
smoke="$work_dir/smoke"
mkdir -p "$smoke/models"
tar -xzf "$archive" -C "$smoke"
"$smoke/$package_name/bin/nemo-speech" --version
NEMO_SPEECH_MODEL_DIR="$smoke/models" "$smoke/$package_name/bin/nemo-speech" model list --json |
    python3 -I -c 'import json, sys; d = json.load(sys.stdin); assert d["models"], d'
codesign --verify --strict "$smoke/$package_name/bin/nemo-speech"

echo "Created: $archive"
echo "SHA-256: $archive.sha256 ($(cut -d' ' -f1 "$archive.sha256"))"
echo "Requires: macOS $min_macos or newer (arm64)"
