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
for member in zf.namelist():
    if not member.startswith("onnxruntime/capi/"):
        continue
    name = os.path.basename(member)
    if not name or ".py" in name or name.endswith(".pyc") or "pybind" in name:
        continue
    if ".so" in name:
        dst = os.path.join("openvino", name)
        with open(dst, "wb") as f:
            f.write(zf.read(member))
        os.chmod(dst, 0o755)

for extra in ["onnxruntime/LICENSE", "onnxruntime/ThirdPartyNotices.txt"]:
    if extra in zf.namelist():
        with open(os.path.join("openvino", os.path.basename(extra)), "wb") as f:
            f.write(zf.read(extra))

for f in os.listdir("openvino"):
    if f.startswith("libonnxruntime.so.") and not os.path.exists("openvino/libonnxruntime.so"):
        os.symlink(f, "openvino/libonnxruntime.so")
        break
PY

echo "[3/3] Verifying OpenCL GPU detection:"
clinfo -l || true
echo "Done. Log out and back in once if render/video group was newly added, then run ./pc2_controller"
