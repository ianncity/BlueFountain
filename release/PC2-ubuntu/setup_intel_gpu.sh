#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "[1/3] Installing Intel OpenCL runtime and adding $USER to render,video groups..."
sudo apt-get update
sudo apt-get install -y intel-opencl-icd ocl-icd-libopencl1 clinfo
sudo usermod -aG render,video "$USER"

echo "[2/3] Downloading ONNX Runtime + OpenVINO (GPU FP16) runtime into ./openvino/..."
rm -rf openvino
mkdir -p openvino ov_cache
python3 - << 'PY'
import urllib.request, json, zipfile, io, os

req = urllib.request.Request("https://pypi.org/pypi/onnxruntime-openvino/json", headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=30) as r:
    meta = json.load(r)

whl_url = None
for u in meta["urls"]:
    if "manylinux" in u["filename"] and "x86_64" in u["filename"]:
        whl_url = u["url"]
        print("Downloading", u["filename"])
        break
if not whl_url:
    raise SystemExit("No manylinux x86_64 wheel found for onnxruntime-openvino")

with urllib.request.urlopen(urllib.request.Request(whl_url, headers={"User-Agent": "Mozilla/5.0"}), timeout=180) as r:
    data = r.read()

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
        with open(dst, "wb") as f:
            f.write(zf.read(member))
        os.chmod(dst, 0o755)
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
clinfo -l || true
ls -l /dev/dri/renderD* 2>/dev/null || true
if ls /dev/dri/renderD* >/dev/null 2>&1 && ! id -nG "$USER" | grep -qw render; then
  echo "IMPORTANT: GPU render group not active in this shell yet. Run 'newgrp render' (or log out and back in), then run ./pc2_controller"
else
  echo "Done. Run ./pc2_controller"
fi
