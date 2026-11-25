"""Task-completion check with a vision-language model, as in the paper (LLaVA-OneVision 0.5B), plus measurements.

PORT: fp16 by default (rounds 1-7); quant="4bit" loads it exactly as upstream (bitsandbytes NF4), used for the
official ObjectNav runs with ATLAS's planner.

Round 4 additions (ours):
  - p_yes(): the answer as a probability, from the logits of the first answer token ("Yes" vs "No").
  - window_map(): "where does LLaVA see the target?" - P(yes) for overlapping crops, painted into a heatmap.
  - evidence_map(): "what is LLaVA's yes based on?" - occlusion sensitivity: grey out one patch at a time and record
    how much P(yes) drops.
"""
import numpy as np
import torch
from PIL import Image

MODEL_ID = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"


class TaskVerifier:
    def __init__(self, model_id=MODEL_ID, quant=None):
        """quant=None: fp16 (earlier rounds). quant="4bit": exactly upstream (atlasnav language_features._load_vlm:
        bitsandbytes NF4, fp16 compute). If bitsandbytes fails on this GPU, falls back to fp16 and says so in .quant."""
        from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.quant = "fp16"
        if quant == "4bit":
            try:
                from transformers import BitsAndBytesConfig
                q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
                self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(
                    model_id, torch_dtype=torch.float16, low_cpu_mem_usage=True, quantization_config=q,
                    device_map={"": torch.cuda.current_device()}).eval()
                self.quant = "4bit-nf4"
            except Exception as e:                                   # noqa: BLE001
                print(f"[TaskVerifier] 4-bit load failed ({type(e).__name__}: {e}); using fp16", flush=True)
        if self.quant == "fp16":
            self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(
                model_id, torch_dtype=torch.float16, low_cpu_mem_usage=True).cuda().eval()
        tok = self.processor.tokenizer
        ids = lambda words: sorted({tok.encode(w, add_special_tokens=False)[0] for w in words})
        self.yes_ids, self.no_ids = ids(["Yes", "yes", " Yes", " yes"]), ids(["No", "no", " No", " no"])

    def _inputs(self, rgb, question):
        conversation = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True)
        return self.processor(images=Image.fromarray(rgb), text=prompt, return_tensors="pt").to("cuda", torch.float16)

    @staticmethod
    def upstream_question(task):
        """atlasnav language_features.query_vlm, verbatim."""
        return "Are there {} in this image? Please answer with yes or no".format(task)

    @staticmethod
    def question(task, crop=False):
        # Crops: "Is this a tv?" scored the real TV only 0.33 (vs 0.75 for "Is there a tv in this image?"), so crops use
        # the short "is there" question (docs/engineering_log.md, A41).
        return f"Is there a {task} in this image? Answer yes or no." if crop else \
            f"Is there a {task} in this image? Answer yes or no, then describe the scene in one short sentence."

    @torch.no_grad()
    def p_yes(self, rgb, question):
        logits = self.model(**self._inputs(rgb, question)).logits[0, -1].float()
        y, n = torch.logsumexp(logits[self.yes_ids], 0), torch.logsumexp(logits[self.no_ids], 0)
        return torch.sigmoid(y - n).item()

    @torch.no_grad()
    def ask(self, rgb, task, crop=False, question=None):
        """Returns (found, answer text, P(yes)) for an HxWx3 uint8 image. question overrides the default wording."""
        q = question or self.question(task, crop)
        inputs = self._inputs(rgb, q)
        out = self.model.generate(**inputs, max_new_tokens=40, do_sample=False, output_scores=True,
                                  return_dict_in_generate=True, pad_token_id=self.processor.tokenizer.eos_token_id)
        logits = out.scores[0][0].float()
        p = torch.sigmoid(torch.logsumexp(logits[self.yes_ids], 0) - torch.logsumexp(logits[self.no_ids], 0)).item()
        answer = self.processor.decode(out.sequences[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return answer.lower().startswith("yes"), answer, p

    @torch.no_grad()
    def window_map(self, rgb, task, rows=3, cols=3):
        """P(yes) for overlapping half-size windows ('Is this a <task>?'), averaged per pixel. HxW in [0, 1]."""
        h, w = rgb.shape[:2]
        wh, ww = h // 2, w // 2
        acc, cnt = np.zeros((h, w)), np.zeros((h, w))
        for r in np.linspace(0, h - wh, rows).astype(int):
            for c in np.linspace(0, w - ww, cols).astype(int):
                p = self.p_yes(rgb[r:r + wh, c:c + ww], self.question(task, crop=True))
                acc[r:r + wh, c:c + ww] += p
                cnt[r:r + wh, c:c + ww] += 1
        return acc / np.maximum(cnt, 1)

    @torch.no_grad()
    def evidence_map(self, rgb, task, rows=4, cols=6, crop=False):
        """Occlusion sensitivity: drop in P(yes) when each patch is greyed out. HxW in [0, 1] (1 = decisive)."""
        q = self.question(task, crop)
        base = self.p_yes(rgb, q)
        h, w = rgb.shape[:2]
        out = np.zeros((h, w))
        for r in range(rows):
            for c in range(cols):
                y0, y1, x0, x1 = r * h // rows, (r + 1) * h // rows, c * w // cols, (c + 1) * w // cols
                masked = rgb.copy()
                masked[y0:y1, x0:x1] = 128
                out[y0:y1, x0:x1] = max(0.0, base - self.p_yes(masked, q))
        return out, base
