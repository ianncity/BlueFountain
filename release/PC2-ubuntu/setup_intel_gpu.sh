#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

account=${SUDO_USER:-$USER}
echo "[1/3] Installing Intel OpenCL runtime and adding $account to render,video groups..."
sudo apt-get update
sudo apt-get install -y ocl-icd-libopencl1 clinfo
sudo usermod -aG render,video "$account"

gemini_lake=false
for device in /sys/class/drm/card*/device; do
    [[ -r "$device/vendor" && -r "$device/device" ]] || continue
    if [[ $(< "$device/vendor") == 0x8086 ]]; then
        case "$(< "$device/device")" in
            0x3184|0x3185) gemini_lake=true ;;
        esac
    fi
done

if $gemini_lake; then
    if ! sudo clinfo -l 2>&1 | grep -Ei 'Device.*(UHD Graphics 60[05]|0x318[45]|Gemini)' >/dev/null; then
        python3 - << 'PY'
import hashlib
import pathlib
import subprocess
import tempfile
import urllib.request

intel = "https://github.com/intel"
compute = f"{intel}/compute-runtime/releases/download/24.35.30872.36"
compiler = f"{intel}/intel-graphics-compiler/releases/download/igc-1.0.17537.24"
packages = [
    (compute, "libigdgmm12_22.5.0_amd64.deb", "cc29d14df83cff1b3c6a66baa39257f0211b168ab43a99c2dc62a3734431bc23"),
    (compiler, "intel-igc-core_1.0.17537.24_amd64.deb", "c1e1ecdfe2064c047c552651cfdcdafc504f2033afafba65654338b880048b67"),
    (compiler, "intel-igc-opencl_1.0.17537.24_amd64.deb", "dd016400f87fa2b6a9fa9fbcca7eb4a2629174a29de679709f9bec5cede88b0e"),
    (compute, "intel-opencl-icd-legacy1_24.35.30872.36_amd64.deb", "bbe71e4f414259e06a10cde72c29a2bd78d41b2bb2f6f8463b1806797fe66e85"),
]
with tempfile.TemporaryDirectory(prefix="bluefountain-opencl-") as directory:
    paths = []
    gmm = subprocess.run(
        ["dpkg-query", "-W", "-f=${Version}", "libigdgmm12"],
        capture_output=True, text=True,
    )
    have_gmm = gmm.returncode == 0 and subprocess.run(
        ["dpkg", "--compare-versions", gmm.stdout.strip(), "ge", "22.5.0"],
    ).returncode == 0
    for base, name, expected in packages:
        if name.startswith("libigdgmm12_") and have_gmm:
            continue
        print(f"Downloading {name}", flush=True)
        with urllib.request.urlopen(f"{base}/{name}", timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise SystemExit(f"Checksum mismatch for {name}")
        path = pathlib.Path(directory) / name
        path.write_bytes(data)
        paths.append(str(path))
    subprocess.run(["sudo", "apt-get", "install", "-y", *paths], check=True)
PY
    fi
    sudo clinfo -l | grep -Ei 'Device.*(UHD Graphics 60[05]|0x318[45]|Gemini)' || {
        echo "OpenCL cannot enumerate the Gemini Lake GPU. Check i915 and /dev/dri." >&2
        exit 1
    }
else
    sudo apt-get install -y intel-opencl-icd
fi

echo "[2/3] Downloading ONNX Runtime + OpenVINO (GPU FP16) runtime into ./openvino/..."
mkdir -p openvino ov_cache
python3 - << 'PY'
import urllib.request, hashlib, json, zipfile, io, os

req = urllib.request.Request("https://pypi.org/pypi/onnxruntime-openvino/1.24.1/json", headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=30) as r:
    meta = json.load(r)

whl_url = None
for u in meta["urls"]:
    if "manylinux" in u["filename"] and "x86_64" in u["filename"]:
        whl_url = u["url"]
        expected_hash = u["digests"]["sha256"]
        print("Downloading", u["filename"])
        break
if not whl_url:
    raise SystemExit("No manylinux x86_64 wheel found for onnxruntime-openvino")

with urllib.request.urlopen(urllib.request.Request(whl_url, headers={"User-Agent": "Mozilla/5.0"}), timeout=180) as r:
    data = r.read()
if hashlib.sha256(data).hexdigest() != expected_hash:
    raise SystemExit("ONNX Runtime OpenVINO wheel checksum mismatch")

zf = zipfile.ZipFile(io.BytesIO(data))
entries = []
for info in zf.infolist():
    member = info.filename
    if not member.startswith("onnxruntime/capi/"):
        continue
    name = os.path.basename(member)
    if not name or ".py" in name or name.endswith(".pyc") or "pybind" in name or "npu_plugin" in name:
        continue
    if ".so" in name:
        entries.append((name, info.CRC, info.file_size, member))

# Extract canonical longest-named file for identical soname siblings and symlink aliases to avoid duplicate 50+ MB blobs.
by_crc_size = {}
for name, crc, size, member in sorted(entries, key=lambda e: (-len(e[0]), e[0])):
    dst = os.path.join("openvino", name)
    key = (crc, size)
    if key in by_crc_size:
        target = by_crc_size[key]
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(target, dst)
    else:
        temporary = dst + ".tmp"
        with open(temporary, "wb") as f:
            f.write(zf.read(member))
        os.chmod(temporary, 0o755)
        os.replace(temporary, dst)
        by_crc_size[key] = name

for extra in ["onnxruntime/LICENSE", "onnxruntime/ThirdPartyNotices.txt"]:
    if extra in zf.namelist():
        with open(os.path.join("openvino", os.path.basename(extra)), "wb") as f:
            f.write(zf.read(extra))

for f in sorted(os.listdir("openvino")):
    if f.startswith("libonnxruntime.so.") and not os.path.exists("openvino/libonnxruntime.so"):
        os.symlink(f, "openvino/libonnxruntime.so")
        break
PY

echo "[3/3] Verifying OpenCL GPU detection & /dev/dri permissions:"
sudo clinfo -l | grep -Ei 'Device.*Intel.*(Graphics|Arc)' || {
    echo "No Intel GPU was found by OpenCL." >&2
    exit 1
}
ls -l /dev/dri/renderD* 2>/dev/null || true
if ls /dev/dri/renderD* >/dev/null 2>&1 && ! id -nG | grep -qw render; then
  echo "IMPORTANT: GPU render group not active in this shell yet. Run 'newgrp render' (or log out and back in), then run ./pc2_controller"
else
  echo "Done. Run ./pc2_controller"
fi
