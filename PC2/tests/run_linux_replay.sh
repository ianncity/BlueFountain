#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 1 ]]; then
    echo "Usage: $0 [REPORT.log]" >&2
    exit 2
fi
if [[ $# == 1 ]]; then
    report=$(realpath -m -- "$1")
else
    report=$(mktemp --suffix=.log "$PWD/pc2-replay.XXXXXX")
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PC2_REPLAY_ASSET_DIR="$root"
export ORT_DYLIB_PATH
ORT_DYLIB_PATH=$(realpath -e -- "${ORT_DYLIB_PATH:-$root/libonnxruntime.so}")
export LD_LIBRARY_PATH="$root:$(dirname -- "$ORT_DYLIB_PATH")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset PC2_REPLAY_ENFORCE_BUDGET PC2_REPLAY_MODEL_SIDE PC2_REPLAY_COMMITMENT_MS PC2_REPLAY_TRAJECTORIES
cd -- "$root"

run_report() {
    local failed=0
    run_test() {
        local label=$1
        shift
        local test_name="${@: -1}"
        printf '\n=== %s ===\n' "$label"
        if [[ $(./pc2_replay --list --exact --format terse "$test_name") != "$test_name: test" ]]; then
            printf 'FAIL %s (test missing from binary)\n' "$label"
            failed=$((failed + 1))
        elif "$@"; then
            printf 'PASS %s\n' "$label"
        else
            printf 'FAIL %s\n' "$label"
            failed=$((failed + 1))
        fi
    }

    sha256sum --quiet --check SHA256SUMS
    echo "Build"
    cat build-info.txt
    echo "Benchmark host"
    uname -srmo
    getconf GNU_LIBC_VERSION
    lscpu
    echo "ONNX Runtime: $ORT_DYLIB_PATH"
    sha256sum -- "$ORT_DYLIB_PATH"

    local -a replay=(./pc2_replay --exact --include-ignored --nocapture --test-threads=1)
    run_test "CPU precision and thread counts" "${replay[@]}" classify::tests::recorded_cpu_inference_profiles
    local side
    for side in 640 512 448; do
        run_test "$side px recorded accuracy" env PC2_REPLAY_MODEL_SIDE="$side" \
            "${replay[@]}" net::tests::recorded_frames_reach_abcurves_only_for_living_targets
        run_test "$side px 30 Hz latency" env PC2_REPLAY_MODEL_SIDE="$side" PC2_REPLAY_ENFORCE_BUDGET=1 \
            "${replay[@]}" net::tests::realtime_30hz_replay_measures_vision_and_first_motion
    done
    run_test "Delayed pursuit" "${replay[@]}" curve::tests::closed_loop_tracking_replay
    run_test "Tracking between detector results" "${replay[@]}" net::tests::interframe_updates_reduce_error_with_12fps_inference
    run_test "Stationary aim endpoint" "${replay[@]}" curve::tests::aim_trajectory_reference_replay
    printf '\n%s failed check(s). Report saved to %s\n' "$failed" "$report"
    ((failed == 0))
}

run_report 2>&1 | tee -- "$report"
