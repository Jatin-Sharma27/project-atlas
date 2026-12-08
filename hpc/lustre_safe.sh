#!/bin/bash
# Workarounds for writing big files to Lustre on the HPC cluster (sourced by setup/build scripts).
#
# Problem (docs/engineering_log.md, A19): /home and /scratch run Lustre 2.17 with hybrid_io=1
# (buffered writes >= 2 MiB may be switched to direct I/O) and unaligned_dio=1. Large writes from
# Python (pip, conda, huggingface_hub) intermittently fail with "OSError: [Errno 14] Bad address",
# while `cp`/`dd` (page-aligned buffers) never do. So: write to node-local disk first, then `cp`.

LOCAL_STAGE="/tmp/${USER}_stage_$$"

# pip_local <pip args...>: install into a local staging prefix, then copy into the active env.
pip_local() {
    local site="lib/python$(python -c 'import sys; print("%d.%d" % sys.version_info[:2])')/site-packages"
    rm -rf "$LOCAL_STAGE"
    pip install --no-cache-dir --prefix "$LOCAL_STAGE" "$@" || { rm -rf "$LOCAL_STAGE"; return 1; }
    [ -d "$LOCAL_STAGE/$site" ] && cp -a "$LOCAL_STAGE/$site/." "$CONDA_PREFIX/$site/"
    [ -d "$LOCAL_STAGE/bin" ] && cp -a "$LOCAL_STAGE/bin/." "$CONDA_PREFIX/bin/"
    rm -rf "$LOCAL_STAGE"
}

# copy_tree_local <src_on_local_disk> <dst_on_lustre>: plain cp, the write path that works.
copy_tree_local() { mkdir -p "$2" && cp -a "$1/." "$2/"; }
