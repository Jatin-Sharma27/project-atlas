"""LLaVA verifier as a worker process, for runs whose own environment cannot load it (plan item 2: VLFM's venv pins
transformers 4.26 for BLIP-2; LLaVA-OneVision needs the atlas env's 4.46). Same TaskVerifier as every ObjectNav run.

Protocol: pickled requests on stdin, pickled replies on stdout (stdout is reserved; all printing goes to stderr).
  ("question", word)          -> TaskVerifier.question(word, crop=True)
  ("p_yes", rgb_uint8, text)  -> P(yes)
  ("quant",)                  -> the quantisation actually loaded
Started by scripts/run_vlfm.py --check ours with the atlas env's python.
"""
import os
import pickle
import sys

proto = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
sys.stdout = sys.stderr                                   # keep library prints off the protocol stream
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from atlas_sim.vlm import TaskVerifier  # noqa: E402

v = TaskVerifier(quant=sys.argv[1] if len(sys.argv) > 1 else "4bit")
inp = sys.stdin.buffer
while True:
    try:
        req = pickle.load(inp)
    except EOFError:
        break
    if req[0] == "question":
        out = v.question(req[1], crop=True)
    elif req[0] == "p_yes":
        out = float(v.p_yes(req[1], req[2]))
    elif req[0] == "quant":
        out = v.quant
    else:
        out = None
    pickle.dump(out, proto)
    proto.flush()
