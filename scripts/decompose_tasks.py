"""Part 2 Step 4a: turn each abstract task into concrete object words with an LLM, ONCE, before any navigation run.

The ATLAS paper (Sec. VI.C) suggests "additional tools, such as large language models (LLMs) ... to decompose the tasks
into more manageable components". Here the LLM sees ONLY the task phrase: no scene, no map, no answer list. Its
output is saved with the model id, prompt and raw text, so the words every run uses are fixed and auditable.

Model: the language part of LLaVA-OneVision 7B (Qwen2-7B), used text-only. It is already cached on the HPC (Round 6),
the same family as the paper's checker, and small enough to run on a robot once per task. The 0.5B model is run too,
for the record (does the paper's own checker know what "a place to rest" is?).

Also measured here (for the confuser rule, Step 4b): CLIP text similarity between every proposed word and every
confuser of the Round 4 list, so the rule "drop confusers that mean the same as an answer word" can be set from data.

  python scripts/decompose_tasks.py [--scene 00824-Dd4bFSTQ8gi] -> data/tasks/<scene>_decomposed.json
"""
import argparse
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from atlas_sim.semantics import CONFUSERS  # noqa: E402

PROMPT = ("A home robot is asked to find: \"{task}\". List up to 4 kinds of household objects that would satisfy "
          "this request, most typical first. Answer with the object names only, lowercase, separated by commas.")
MODELS = {"7b": "llava-hf/llava-onevision-qwen2-7b-ov-hf", "0.5b": "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"}

p = argparse.ArgumentParser()
p.add_argument("--scene", default="00824-Dd4bFSTQ8gi")
p.add_argument("--use", default="7b", choices=list(MODELS), help="which model's words the runs use")
p.add_argument("--model-7b", default=None, help="local copy of the 7B model (HPC: /scratch/$USER/hf_models/llava-ov-7b "
               "copied to node-local /tmp, as Round 6 did; A19)")
args = p.parse_args()
if args.model_7b:
    MODELS["7b"] = args.model_7b
tasks = json.load(open(f"data/tasks/{args.scene}_abstract.json"))["tasks"]


def parse(text):
    words = [re.sub(r"[^a-z \-]", "", w.strip().lower()).strip() for w in re.split(r",|\n|;| or | and ", text)]
    out = []
    for w in words:
        w = re.sub(r"^(a|an|the) ", "", w)
        if w and len(w.split()) <= 3 and w not in out:
            out.append(w)
    return out[:4]


from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration  # noqa: E402
res = {"prompt": PROMPT, "models": MODELS, "use": args.use, "tasks": {}}
for key in (args.use, *[k for k in MODELS if k != args.use]):
    proc = AutoProcessor.from_pretrained(MODELS[key])
    model = LlavaOnevisionForConditionalGeneration.from_pretrained(MODELS[key], torch_dtype=torch.float16,
                                                                   low_cpu_mem_usage=True).cuda().eval()
    for t in tasks:
        conv = [{"role": "user", "content": [{"type": "text", "text": PROMPT.format(task=t["task"])}]}]
        inputs = proc(text=proc.apply_chat_template(conv, add_generation_prompt=True), return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=40, do_sample=False,
                                 pad_token_id=proc.tokenizer.eos_token_id)
        raw = proc.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        res["tasks"].setdefault(t["id"], {"task": t["task"]})[key] = {"raw": raw, "words": parse(raw)}
        print(f"{key:4s} {t['task']!r:40s} -> {parse(raw)}   (raw: {raw!r})", flush=True)
    del model
    torch.cuda.empty_cache()
for tid, x in res["tasks"].items():
    x["words"] = x[args.use]["words"]

# CLIP text similarity (the same CLIP that ATLAS uses: ViT-B/16, prompt "a photo of a <word>") for the confuser rule
import open_clip  # noqa: E402
clip, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="laion2b_s34b_b88k")
tok = open_clip.get_tokenizer("ViT-B-16")
clip = clip.cuda().eval()


def emb(words):
    with torch.no_grad():
        e = clip.encode_text(tok([f"a photo of a {w}" for w in words]).cuda()).float()
    return e / e.norm(dim=-1, keepdim=True)


C = emb(CONFUSERS)
res["clip_similarity"] = {}
for tid, x in res["tasks"].items():
    if not x["words"]:
        continue
    S = (emb(x["words"]) @ C.T).cpu().numpy()
    res["clip_similarity"][tid] = {w: {c: round(float(S[i, j]), 3) for j, c in enumerate(CONFUSERS)}
                                   for i, w in enumerate(x["words"])}
# reference pairs: same thing under two names vs. different things that co-occur
ref = [("sofa", "couch"), ("cushion", "pillow"), ("sofa", "armchair"), ("sofa", "bed"), ("table", "desk"),
       ("table", "dining table"), ("chair", "stool"), ("cabinet", "refrigerator"), ("lamp", "fireplace"), ("bed", "couch")]
E = {w: emb([w])[0] for pair in ref for w in pair}
res["clip_reference_pairs"] = {f"{a}~{b}": round(float(E[a] @ E[b]), 3) for a, b in ref}
print(json.dumps(res["clip_reference_pairs"], indent=1))
out = f"data/tasks/{args.scene}_decomposed.json"
json.dump(res, open(out, "w"), indent=1)
print("wrote", out)
