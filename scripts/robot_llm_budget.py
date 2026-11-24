"""Does the LLM step fit the robot's computer? (paper Sec. IV.C: Ryzen 5 3600 = 6 cores / 12 threads, 32 GB RAM,
RTX 4000 Ada SFF 20 GB). CPU only, no GPU.

The LLM is used once per task, before the robot moves: (1) LLaVA-OV 7B's language part lists object words,
(2) Qwen2.5-1.5B scores each word's fit to the task (ours+llm+fit). This measures both on the CPU with the thread
count capped at the Ryzen's 12 threads: wall time per task and peak process RAM.

Caveat: the cluster's CPU cores are not a Ryzen 5 3600; the thread cap matches the count, not the per-core speed.

  python scripts/robot_llm_budget.py --threads 12 -> outputs/part2/taskfit/robot_budget.{json,md}
"""
import argparse
import json
import os
import resource
import time

import torch

p = argparse.ArgumentParser()
p.add_argument("--threads", type=int, default=12)
p.add_argument("--out", default="outputs/part2/taskfit")
args = p.parse_args()
torch.set_num_threads(args.threads)
HF = os.path.expandvars("/scratch/$USER/hf_models")
TASKS = {t["id"]: t["task"] for t in json.load(open("data/tasks/00824-Dd4bFSTQ8gi_abstract.json"))["tasks"]}
PROMPT = ("A home robot is asked to find: \"{task}\". List up to 4 kinds of household objects that would satisfy "
          "this request, most typical first. Answer with the object names only, lowercase, separated by commas.")
FIT = "A person asks a home robot to find \"{task}\". Would a {obj} be a good answer? Answer yes or no."
WORDS = {k: v["words"] for k, v in json.load(open("data/tasks/00824-Dd4bFSTQ8gi_decomposed.json"))["tasks"].items()}


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20      # Linux: KiB


R = {"threads": args.threads, "cpu": open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(": "),
     "robot": "Ryzen 5 3600, 6 cores / 12 threads, 32 GB RAM", "steps": {}}
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, LlavaOnevisionForConditionalGeneration  # noqa: E402

# 1) decomposition with the 7B (the words every +llm run used)
t0 = time.time()
proc = AutoProcessor.from_pretrained(f"{HF}/llava-ov-7b")
m = LlavaOnevisionForConditionalGeneration.from_pretrained(f"{HF}/llava-ov-7b", torch_dtype=torch.bfloat16,
                                                           low_cpu_mem_usage=True).eval()
load = time.time() - t0
tok = proc.tokenizer
ts = []
for tid, task in TASKS.items():
    x = tok(proc.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": PROMPT.format(task=task)}]}],
                                     add_generation_prompt=True), return_tensors="pt")
    t1 = time.time()
    with torch.no_grad():
        m.generate(**x, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id)
    ts.append(time.time() - t1)
    print(f"7b decompose {tid}: {ts[-1]:.1f} s", flush=True)
R["steps"]["decompose_7b"] = {"load_s": round(load, 1), "s_per_task": round(sum(ts) / len(ts), 1),
                              "max_s": round(max(ts), 1), "peak_ram_gb": round(rss_gb(), 1)}
del m
import gc  # noqa: E402
gc.collect()

# 2) task-fit scoring with the 1.5B (one yes/no forward pass per word)
t0 = time.time()
tok = AutoTokenizer.from_pretrained(f"{HF}/qwen2.5-1.5b")
m = AutoModelForCausalLM.from_pretrained(f"{HF}/qwen2.5-1.5b", torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
load = time.time() - t0
per_task = []
for tid, task in TASKS.items():
    t1 = time.time()
    for w in WORDS[tid]:
        x = tok(tok.apply_chat_template([{"role": "user", "content": FIT.format(task=task, obj=w)}], tokenize=False,
                                        add_generation_prompt=True), return_tensors="pt")
        with torch.no_grad():
            m(**x)
    per_task.append(time.time() - t1)
R["steps"]["fit_1.5b"] = {"load_s": round(load, 1), "s_per_task": round(sum(per_task) / len(per_task), 2),
                          "peak_ram_gb_process": round(rss_gb(), 1)}
os.makedirs(args.out, exist_ok=True)
json.dump(R, open(os.path.join(args.out, "robot_budget.json"), "w"), indent=1)
d, f = R["steps"]["decompose_7b"], R["steps"]["fit_1.5b"]
md = f"""# LLM step on a robot-sized CPU budget

CPU: {R['cpu']}, capped at {R['threads']} threads (robot: {R['robot']}). No GPU. Runs once per task, before driving.

| step | model | load (s) | time per task (s) | peak RAM of the process (GB) |
|---|---|---|---|---|
| list object words | LLaVA-OV 7B, language part, bf16 | {d['load_s']} | {d['s_per_task']} (max {d['max_s']}) | {d['peak_ram_gb']} |
| score word fit | Qwen2.5-1.5B, bf16 | {f['load_s']} | {f['s_per_task']} | {f['peak_ram_gb_process']} (includes the 7B's peak; the 1.5B alone is ~3) |

Source: scripts/robot_llm_budget.py. The thread count matches the Ryzen 5 3600; per-core speed does not, so treat the
times as a lower bound on the robot's.
"""
open(os.path.join(args.out, "robot_budget.md"), "w").write(md)
print(md)
