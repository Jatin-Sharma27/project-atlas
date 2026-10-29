"""Task-completion check with a vision-language model, as in the paper (LLaVA-OneVision 0.5B).

PORT: loaded in fp16 instead of upstream's 4-bit bitsandbytes (0.5B params fit easily in 24 GB, and it avoids a
bitsandbytes build for Blackwell). Prompt asks for yes/no plus a short description (paper Sec. III.C).
"""
import torch
from PIL import Image

MODEL_ID = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"


class TaskVerifier:
    def __init__(self, model_id=MODEL_ID):
        from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.float16, low_cpu_mem_usage=True).cuda().eval()

    @torch.no_grad()
    def ask(self, rgb, task):
        """Returns (found: bool, answer: str) for an HxWx3 uint8 image."""
        conversation = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": f"Is there a {task} in this image? Answer yes or no, then describe the scene in one short sentence."},
        ]}]
        prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True)
        inputs = self.processor(images=Image.fromarray(rgb), text=prompt, return_tensors="pt").to("cuda", torch.float16)
        out = self.model.generate(**inputs, max_new_tokens=40, do_sample=False)
        answer = self.processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return answer.lower().startswith("yes"), answer
