#!/bin/bash
# Watch the agent live from your laptop (Git Bash / Linux / macOS). Uses the `plaksha` SSH alias.
#   hpc/live.sh --scene 00824-Dd4bFSTQ8gi --task rest --rule ours+llm --seed 1
#   hpc/live.sh --task "place to keep food cold" --rule ours+llm --words "refrigerator,freezer"
#   hpc/live.sh --scene 00853-5cdEh9F2hJL --task cook --rule paper --slow 0.1
# What it does: pushes the code, submits hpc/live.sbatch (one GPU slice, <= 40 min; counts toward the GPU hours),
# waits until it runs, opens an SSH tunnel localhost:PORT -> compute node, opens the browser, and shows the log.
# Ctrl+C: closes the tunnel and cancels the job. Results + graphs: outputs/live/<episode>/ on the cluster, copied back.
set -e
PORT=${PORT:-8765}
HOST=plaksha
cd "$(dirname "$0")/.."
echo "== pushing code"
tar -cf - atlas_sim scripts hpc data 2>/dev/null | ssh $HOST 'cd /tmp && srun -A courses -q course -p rtx -c 1 --mem=1G -t 00:03:00 tar -xf - -C $HOME/project-atlas' 2>/dev/null
# arguments travel base64-encoded (the script itself goes through stdin, the cluster's usual route, A59)
B64=$(printf '%s\0' "$@" | base64 | tr -d '\n')
JOB=$(ssh $HOST "cd /tmp && sbatch --parsable --chdir=\$HOME/project-atlas --export=ALL,PORT=$PORT,LIVE_ARGS=$B64" < hpc/live.sbatch)
JOB=${JOB%%;*}
echo "== job $JOB submitted; waiting for a GPU slice (the queue may take a while)"
cleanup() { echo; echo "== stopping"; [ -n "$TUN" ] && kill $TUN 2>/dev/null; ssh $HOST "scancel $JOB" 2>/dev/null;
            echo "== copying results back to outputs/live/"; mkdir -p outputs/live
            ssh $HOST "cd /tmp && srun -A courses -q course -p rtx -c 1 --mem=1G -t 00:02:00 tar -cf - -C \$HOME/project-atlas outputs/live" 2>/dev/null | tar -xf - || true; exit 0; }
trap cleanup INT TERM
while true; do
  ST=$(ssh $HOST "squeue -h -j $JOB -o %T" 2>/dev/null)
  [ "$ST" = "RUNNING" ] && break
  [ -z "$ST" ] && { echo "job ended before running; log:"; ssh $HOST "tail -30 \$HOME/project-atlas/logs/atlas-live-$JOB.out"; exit 1; }
  printf "."; sleep 10
done
NODE=$(ssh $HOST "squeue -h -j $JOB -o %N")
echo; echo "== running on $NODE; models load in ~1 min"
ssh -N -L $PORT:$NODE:$PORT $HOST & TUN=$!
sleep 3
URL="http://localhost:$PORT"
(command -v start >/dev/null && start "$URL") || (command -v xdg-open >/dev/null && xdg-open "$URL") || (command -v open >/dev/null && open "$URL") || echo "open $URL"
echo "== live page: $URL   (Ctrl+C to stop)"
ssh $HOST "tail -n +1 -f \$HOME/project-atlas/logs/atlas-live-$JOB.out" &
TAIL=$!
while [ -n "$(ssh $HOST "squeue -h -j $JOB -o %T" 2>/dev/null)" ]; do sleep 15; done
kill $TAIL 2>/dev/null; cleanup
