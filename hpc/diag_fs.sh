#!/bin/bash
# Diagnose "OSError: [Errno 14] Bad address" on /scratch (Lustre 2.17).
# Finding so far: random (incompressible) data writes fine at any size; real .so files from wheels fail.
# Hypothesis: compressible data triggers it (Lustre 2.17 client-side compression). Test both, plus layout info.
d="/scratch/$USER/fs_test"; mkdir -p "$d"
py=/scratch/$USER/miniforge3/envs/atlas/bin/python
echo "host $(hostname)  lustre $(cat /sys/fs/lustre/version 2>/dev/null)"
echo "== default layout of /scratch/\$USER and of a new file:"
lfs getstripe -d "/scratch/$USER" 2>&1 | head -20
touch "$d/probe"; lfs getstripe -v "$d/probe" 2>&1 | head -20
"$py" - "$d" <<'EOF'
import os, shutil, io, sys
d = sys.argv[1]
mb = 400
cases = {
    "random":       lambda: os.urandom(1 << 20) * mb,
    "zeros":        lambda: bytes(mb << 20),
    "text-like":    lambda: (b"lorem ipsum dolor sit amet 0123456789 " * 28000)[: 1 << 20] * mb,
}
for name, make in cases.items():
    dst = os.path.join(d, name)
    try:
        with open(dst, "wb") as f:
            shutil.copyfileobj(io.BytesIO(make()), f, 1 << 20)
        print(f"OK   {name:10s} {mb} MB")
    except OSError as e:
        print(f"FAIL {name:10s} at {os.path.getsize(dst) / 2**20:.0f} MB: {e}")
EOF
rm -rf "$d"
