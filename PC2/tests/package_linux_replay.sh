#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    echo "Usage: bash $0 OUTPUT.tar.gz" >&2
    exit 2
fi
destination=$(realpath -m -- "$1")
if [[ -e "$destination" ]]; then
    echo "Output already exists: $destination" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
release=../release/PC2-ubuntu
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
bundle="$work/pc2-linux-replay"
mkdir -p "$bundle/model"

test_binary=$(cargo test --release --no-run --message-format=json | python3 -c '
import json
import sys
paths = [
    item["executable"]
    for item in map(json.loads, sys.stdin)
    if item.get("executable")
    and item["target"]["name"] == "pc2_controller"
    and item["profile"]["test"]
]
if len(paths) != 1:
    sys.exit(f"Expected one PC2 test binary, found {len(paths)}")
print(paths[0])
')
install -m 755 -- "$test_binary" "$bundle/pc2_replay"
install -m 755 -- tests/run_linux_replay.sh "$bundle/run-replay.sh"
install -m 644 -- "$release"/{libonnxruntime.so,libabcurves.so.1,pc2.toml} "$bundle/"
cp -a -- "$release/abcurves_models" "$bundle/"
cp -- model/detector_{448,512,640}*.onnx "$bundle/model/"
{
    rustc --version
    getconf GNU_LIBC_VERSION
    sha256sum Cargo.toml Cargo.lock build.rs src/*.rs
} > "$bundle/build-info.txt"

(
    cd -- "$bundle"
    find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
)
tar -czf "$destination" -C "$work" pc2-linux-replay
sha256sum -- "$destination"
