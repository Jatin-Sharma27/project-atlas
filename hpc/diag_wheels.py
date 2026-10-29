"""Find which file inside the torch wheels fails to write to /scratch with Errno 14.
Extracts every member of every wheel in WHEEL_DIR to a scratch test dir the same way pip does
(shutil.copyfileobj from the zip stream), and reports failures with size and compression type.
Usage: python hpc/diag_wheels.py <wheel_dir> <scratch_test_dir>"""
import os
import shutil
import sys
import zipfile

wheel_dir, out = sys.argv[1], sys.argv[2]
fails = 0
for whl in sorted(os.listdir(wheel_dir)):
    if not whl.endswith(".whl"):
        continue
    with zipfile.ZipFile(os.path.join(wheel_dir, whl)) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            dst = os.path.join(out, whl[:20], info.filename)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            try:
                with z.open(info) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f, 1 << 20)
            except OSError as e:
                fails += 1
                print(f"FAIL {whl} :: {info.filename}  size={info.file_size / 2**20:.0f}MB "
                      f"compress_type={info.compress_type}  written={os.path.getsize(dst) / 2**20:.0f}MB  {e}")
            finally:
                if os.path.exists(dst):
                    os.remove(dst)
    print(f"done {whl}", flush=True)
print(f"TOTAL FAILURES: {fails}")
