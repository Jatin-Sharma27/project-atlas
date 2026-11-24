"""Part 2, new direction, offline check (CPU only): can a language model small enough for the robot (a) break an
abstract task into objects and (b) say how well each object FITS the task, so the words that cause wrong stops
(a couch for "warm up on a cold evening", chairs for "work on a laptop") are dropped before the run?

Hardware constraint (paper Sec. IV.C): RTX 4000 Ada SFF, 20 GB; the mapping stack + CLIP + LLaVA 0.5B already peaks at
14-16 GB in our logs, so a co-resident decomposer must be <= ~4 GB, or run once at task time and be unloaded.

For each model (7B LLaVA-OV language model = Step 4's; Qwen2.5 3B / 1.5B instruct; LLaVA-OV 0.5B = the paper's checker):
  1. decomposition words (Step 4's prompt, task phrase only)
  2. task fit P(yes) for (task, object) pairs: 'A person asks a home robot to find "<task>". Would a <object> be a good
     answer? Answer yes or no.'  P(yes) = softmax over the yes/no next-token logits.
     Labels (fixed before any of this, from the frozen answer lists of all 8 houses):
       positive = a category accepted for that task in any house
       negative = a category listed as NOT an answer for that task, or proposed by the 7B for that task but accepted in no
                  house ("hard negatives": exactly the words that caused wrong stops), or an answer of another task
     -> ROC AUC (all / hard negatives only); threshold tau chosen on the DEVELOPMENT house 00824's labels only
        (max Youden J), then applied unchanged to every other house.
  3. cost: parameters, GPU memory estimate (fp16 and 4-bit), CPU seconds per decomposition
  4. replay: ours+llm episodes (Step 4, and the new houses when present). If words with fit < tau were dropped before
     the run, would the object the robot confirmed still be one of its words? Count wrong stops prevented and successes
     lost (the run itself is not replayed: a prevented wrong stop may or may not become a success).

  python scripts/task_fit.py --models 7b 3b 1.5b 0.5b   -> outputs/part2/taskfit/{taskfit.json, report.md, *.png}
"""
import argparse
import glob
import json
import os
import re
import time

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--models", nargs="+", default=["7b", "3b", "1.5b", "0.5b"])
p.add_argument("--out", default="outputs/part2/taskfit")
p.add_argument("--replay-only", action="store_true", help="skip the models; recompute the replay from taskfit.json")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.set_num_threads(os.cpu_count() or 8)
HF = os.path.expandvars("/scratch/$USER/hf_models")
MODELS = {"7b": ("llava", f"{HF}/llava-ov-7b"), "3b": ("causal", f"{HF}/qwen2.5-3b"),
          "1.5b": ("causal", f"{HF}/qwen2.5-1.5b"), "0.5b": ("llava", "llava-hf/llava-onevision-qwen2-0.5b-ov-hf")}
PROMPT = ("A home robot is asked to find: \"{task}\". List up to 4 kinds of household objects that would satisfy "
          "this request, most typical first. Answer with the object names only, lowercase, separated by commas.")
FIT = "A person asks a home robot to find \"{task}\". Would a {obj} be a good answer? Answer yes or no."

# ---- labels from the frozen answer lists ---------------------------------------------------------------------------
files = sorted(glob.glob("data/tasks/*_abstract.json"))
frozen = [json.load(open(f)) for f in files]
frozen = [d for d in frozen if str(d.get("status", "")).startswith("FROZEN")]
DEV = "00824-Dd4bFSTQ8gi"
dec7 = json.load(open(f"data/tasks/{DEV}_decomposed.json"))["tasks"]
TASKS = {t["id"]: t["task"] for t in frozen[0]["tasks"]}
# The written answer rule (scripts/propose_answers.py: ACCEPT / NOT lists, applied to every house) decides the labels,
# not which objects a house happens to contain: "freezer" is an answer to "keep food cold" even where none exists.
import ast  # noqa: E402
_tree = ast.parse(open("scripts/propose_answers.py", encoding="utf-8").read())
RULE = {t.targets[0].id: ast.literal_eval(t.value) for t in _tree.body
        if isinstance(t, ast.Assign) and getattr(t.targets[0], "id", "") in ("ACCEPT", "NOT")}
ACC = {t: set(RULE["ACCEPT"][t]) for t in TASKS}
for d in frozen:                                            # plus every frozen answer (00824's list predates the rule)
    for t in d["tasks"]:
        ACC[t["id"]] |= set(t["answers"])
DEV_POS = {t: set() for t in TASKS}
for d in frozen:
    if d["scene"] == DEV:
        for t in d["tasks"]:
            DEV_POS[t["id"]] |= set(t["answers"])
ALL_OBJ = set().union(*ACC.values()) | {o for v in RULE["NOT"].values() for o in v} | {w for x in dec7.values() for w in x["words"]}


def label_pairs(acc, objects):
    """Every (task, object) for objects in the candidate set: 1 if the rule accepts it for the task, else 0. The kind
    says why it is a negative; 'LLM word, not an answer' = the hard cases that caused wrong stops."""
    pairs = []
    for t in TASKS:
        for o in sorted(objects):
            if o in acc[t]:
                pairs.append((t, o, 1, "answer"))
            elif o in dec7[t]["words"]:
                pairs.append((t, o, 0, "LLM word, not an answer"))
            elif o in RULE["NOT"].get(t, {}):
                pairs.append((t, o, 0, "listed not-answer"))
            else:
                pairs.append((t, o, 0, "answer of another task / unrelated"))
    return pairs


PAIRS = label_pairs(ACC, ALL_OBJ)
DEV_OBJ = set().union(*DEV_POS.values()) | {w for x in dec7.values() for w in x["words"]}
PAIRS_DEV = label_pairs({t: DEV_POS[t] for t in TASKS}, DEV_OBJ)   # tau: chosen on 00824's own labels only


def auc(scores, labels):
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    if y.min() == y.max():
        return None
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                                  # average ranks for ties
        ranks[s == v] = ranks[s == v].mean()
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def parse(text):
    words = [re.sub(r"[^a-z \-]", "", w.strip().lower()).strip() for w in re.split(r",|\n|;| or | and ", text)]
    out = []
    for w in words:
        w = re.sub(r"^(a|an|the) ", "", w)
        if w and len(w.split()) <= 3 and w not in out:
            out.append(w)
    return out[:4]


RES = json.load(open(os.path.join(args.out, "taskfit.json"))) if os.path.exists(os.path.join(args.out, "taskfit.json")) else {}
RES["labels"] = {"pairs": len(PAIRS), "positives": sum(x[2] for x in PAIRS), "houses": [d["scene"] for d in frozen]}

if not args.replay_only:
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, LlavaOnevisionForConditionalGeneration
    for key in args.models:
        kind, path = MODELS[key]
        if path.startswith("/") and not os.path.isdir(path):
            print(f"skip {key}: {path} missing", flush=True)
            continue
        t0 = time.time()
        if kind == "llava":
            proc = AutoProcessor.from_pretrained(path)
            tok = proc.tokenizer
            model = LlavaOnevisionForConditionalGeneration.from_pretrained(path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
            n_params = sum(p.numel() for p in model.language_model.parameters())
            chat = lambda text: proc.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": text}]}],
                                                         add_generation_prompt=True)
        else:
            tok = AutoTokenizer.from_pretrained(path)
            model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
            n_params = sum(p.numel() for p in model.parameters())
            chat = lambda text: tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        load_s = time.time() - t0
        yes_ids = {tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes", " yes", " Yes")}
        no_ids = {tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No", " no", " No")}

        def ids(text):
            return tok(chat(text), return_tensors="pt")

        words, dec_s = {}, []
        for tid, task in TASKS.items():
            x = ids(PROMPT.format(task=task))
            t1 = time.time()
            with torch.no_grad():
                out = model.generate(**x, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id)
            dec_s.append(time.time() - t1)
            raw = tok.decode(out[0][x["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            words[tid] = {"raw": raw, "words": parse(raw)}
            print(f"{key:5s} {task!r:40s} -> {parse(raw)}", flush=True)
        fit, fit_s = {}, []
        for t, o, y, why in sorted(set(PAIRS) | set(PAIRS_DEV)):
            x = ids(FIT.format(task=TASKS[t], obj=o))
            t1 = time.time()
            with torch.no_grad():
                lg = model(**x).logits[0, -1].float()
            fit_s.append(time.time() - t1)
            ly = torch.logsumexp(lg[list(yes_ids)], 0)
            ln = torch.logsumexp(lg[list(no_ids)], 0)
            fit[f"{t}|{o}"] = round(float(torch.sigmoid(ly - ln)), 4)
        RES[key] = {"path": path, "params_b": round(n_params / 1e9, 2), "gpu_fp16_gb_est": round(n_params * 2 / 2 ** 30, 1),
                    "gpu_4bit_gb_est": round(n_params * 0.55 / 2 ** 30, 1), "cpu_load_s": round(load_s, 1),
                    "cpu_s_per_decomposition": round(float(np.mean(dec_s)), 1),
                    "cpu_s_per_fit_query": round(float(np.mean(fit_s)), 2), "words": words, "fit": fit}
        json.dump(RES, open(os.path.join(args.out, "taskfit.json"), "w"), indent=1)
        del model
        print(f"== {key} done ({time.time() - t0:.0f} s)", flush=True)

# ---- scores: AUC, tau on the dev house, word agreement with the 7B ---------------------------------------------------
# ---- replay on ours+llm episodes -----------------------------------------------------------------------------------
objs_cache = {}


def confirmed_word(r, words):
    """Which of its words the robot confirmed: the category of the nearest object within 2.5 m whose head noun equals a
    word's head noun (the same rule as the Step 4 report)."""
    sc = r["scene"]
    if sc not in objs_cache:
        o = json.load(open(f"data/targets/{sc}_objects.json"))
        objs_cache[sc] = (o, np.array([x["center"][:2] for x in o]))
    o, oc = objs_cache[sc]
    d = np.linalg.norm(oc - np.asarray(r["end_position"][:2]), axis=1)
    for i in np.argsort(d)[:60]:
        if d[i] > 2.5:
            break
        c = o[i]["category"].lower()
        for w in words:
            if c.split()[-1] == w.split()[-1]:
                return w, c
    return None, None


eps = []
for f in glob.glob("outputs/part2/step4/*ours+llm.json") + glob.glob("outputs/part2/scenes/*/*ours+llm.json"):
    r = json.load(open(f))
    if r.get("false_stop") or r.get("success"):
        eps.append(r)

L = ["# Task fit: can a robot-sized language model drop the words that cause wrong stops?", "",
     f"Labels: {RES['labels']['pairs']} (task, object) pairs from the written answer rule (ACCEPT/NOT) and the frozen lists of {len(RES['labels']['houses'])} houses "
     f"({RES['labels']['positives']} answers). tau is chosen on the development house 00824 only.", "",
     "| model | params | GPU fp16 / 4-bit (est.) | CPU s per decomposition | AUC all | AUC vs LLM's own wrong words | tau (00824) | "
     "words same as 7B | replay: wrong stops prevented / successes lost |", "|---|---|---|---|---|---|---|---|---|"]
for key in ("7b", "3b", "1.5b", "0.5b"):
    if key not in RES:
        continue
    x = RES[key]
    fs = lambda pairs: ([x["fit"].get(f"{t}|{o}") for t, o, y, w in pairs], [y for t, o, y, w in pairs])
    s, y = fs(PAIRS)
    keep = [i for i, v in enumerate(s) if v is not None]
    a_all = auc([s[i] for i in keep], [y[i] for i in keep])
    hard = [(t, o, yy, w) for t, o, yy, w in PAIRS if yy == 1 or w == "LLM word, not an answer"]
    sh, yh = fs(hard)
    a_hard = auc(sh, yh)
    sd, yd = fs(PAIRS_DEV)
    cand = sorted(set(sd))
    tau = max(cand, key=lambda th: np.mean([v >= th for v, l in zip(sd, yd) if l == 1]) - np.mean([v >= th for v, l in zip(sd, yd) if l == 0]))
    x["auc_all"], x["auc_hard"], x["tau_dev"] = a_all, a_hard, tau
    same = np.mean([len(set(x["words"][t]["words"]) & set(dec7[t]["words"])) / max(len(dec7[t]["words"]), 1) for t in TASKS])
    # replay with this model's fit scores applied to the words the robot actually used (the 7B's)
    prevented = lost = 0
    rows = []
    for r in eps:
        tid = r.get("task_id")
        w, c = confirmed_word(r, r.get("llm_words") or [])
        if w is None:
            continue
        sc = x["fit"].get(f"{tid}|{w}")
        if sc is None:                                       # score the word directly if it was not in the label set
            continue
        if sc < tau:
            if r["success"]:
                lost += 1
            else:
                prevented += 1
            rows.append(f"{r['scene'][:5]} {tid} s{r['seed']}: confirmed '{c}' (word '{w}', fit {sc:.2f}) -> "
                        f"{'SUCCESS LOST' if r['success'] else 'wrong stop prevented'}")
    x["replay"] = {"episodes": len(eps), "prevented": prevented, "lost": lost, "rows": rows}
    L.append(f"| {key} | {x['params_b']} B | {x['gpu_fp16_gb_est']} / {x['gpu_4bit_gb_est']} GB | {x['cpu_s_per_decomposition']} | "
             f"{a_all and round(a_all, 3)} | {a_hard and round(a_hard, 3)} | {tau:.2f} | {same:.0%} | {prevented} / {lost} |")
L += ["", "Words each model proposes (task phrase only):", ""]
for key in ("7b", "3b", "1.5b", "0.5b"):
    if key in RES:
        L.append(f"- **{key}**: " + "; ".join(f"{t}: {', '.join(RES[key]['words'][t]['words']) or '(nothing usable)'}" for t in TASKS))
for key in ("7b", "3b", "1.5b", "0.5b"):
    if key in RES and RES[key]["replay"]["rows"]:
        L += ["", f"Replay with {key} fit scores (tau {RES[key]['tau_dev']:.2f}):", ""] + [f"- {s}" for s in RES[key]["replay"]["rows"]]
L += ["", "Fit scores of the LLM's own words that are not answers (the hard cases) vs the answers, 7B:", ""]
if "7b" in RES:
    for t in TASKS:
        L.append(f"- {TASKS[t]}: " + ", ".join(f"{o} {RES['7b']['fit'].get(f'{t}|{o}')}" + ("" if o in ACC[t] else " ✗")
                                              for o in sorted(set(dec7[t]['words']) | (ACC[t] & DEV_OBJ))))
json.dump(RES, open(os.path.join(args.out, "taskfit.json"), "w"), indent=1)
open(os.path.join(args.out, "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L), flush=True)
