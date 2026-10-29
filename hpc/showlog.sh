#!/bin/bash
# Show a job log without the per-frame noise (Mesa/EGL warnings, debug shape prints).
#   bash hpc/showlog.sh <jobid> [lines]      (searches logs/*-<jobid>.out)
#   bash hpc/showlog.sh wait <jobid> [lines] (first wait for the job to finish, max ~9 min)
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
if [ "$1" = wait ]; then
    shift
    for _ in $(seq 1 54); do squeue -h -j "$1" 2>/dev/null | grep -q . || break; sleep 10; done
    squeue -h -j "$1" 2>/dev/null | grep -q . && echo "== job $1 STILL RUNNING" || echo "== job $1 finished: $(sacct -X -n -j "$1" -o State,Elapsed | xargs)"
fi
f=$(ls logs/*-"$1".out 2>/dev/null | head -1)
[ -z "$f" ] && { echo "no log for job $1"; exit 1; }
grep -vE 'libEGL|^torch\.Size|^\(|SemanticScene|pci id|kmsro|dri2|^ *$|Habitat-Sim|Renderer:|OpenGL|GL_|^Using|mesa-|no-layout|pad_token|FutureWarning|warnings\.warn|Lighting Layout' "$f" | tail -n "${2:-40}"
