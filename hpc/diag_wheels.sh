#!/bin/bash
# Narrow down Errno 14 on /scratch: is it the data, the write size, or writing straight from a zip stream?
# Uses libtorch_cuda.so (fails reliably when pip extracts it). Login node, a few minutes.
W="/tmp/${USER}_wheels"; T="/scratch/$USER/wheel_test"
py="/scratch/$USER/miniforge3/envs/atlas/bin/python"
mkdir -p "$W" "$T"
"$py" -m pip download -q --no-cache-dir --no-deps -d "$W" torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
"$py" - "$W" "$T" <<'EOF'
import glob, os, shutil, sys, zipfile
W, T = sys.argv[1], sys.argv[2]
member = "torch/lib/libtorch_cuda.so"
z = zipfile.ZipFile(glob.glob(W + "/torch-*.whl")[0])
local = os.path.join(W, "libtorch_cuda.so")
with z.open(member) as s, open(local, "wb") as f:
    shutil.copyfileobj(s, f, 1 << 20)
print(f"extracted to local /tmp OK ({os.path.getsize(local) >> 20} MB)")

def attempt(name, fn):
    dst = os.path.join(T, name)
    try:
        fn(dst); print(f"OK   {name}")
    except OSError as e:
        print(f"FAIL {name} at {os.path.getsize(dst) >> 20} MB: {e}")
    if os.path.exists(dst): os.remove(dst)

attempt("cp-from-local-file", lambda d: os.system(f"cp {local} {d}") == 0 or (_ for _ in ()).throw(OSError("cp failed")))
attempt("copyfileobj-local-file-1MB", lambda d: shutil.copyfileobj(open(local, "rb"), open(d, "wb"), 1 << 20))
for bs in (64 << 10, 1 << 20, 4 << 20):
    def from_zip(d, bs=bs):
        with z.open(member) as s, open(d, "wb") as f:
            shutil.copyfileobj(s, f, bs)
    attempt(f"zip-stream-{bs >> 10}KB-blocks", from_zip)
EOF
rm -rf "$T" "$W"
