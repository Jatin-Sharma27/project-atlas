"""List files (with sizes) in a Hugging Face repo, to pick download patterns. Usage: python hpc/hf_files.py <repo_id>"""
import sys
from huggingface_hub import HfApi

info = HfApi().model_info(sys.argv[1], files_metadata=True)
for s in sorted(info.siblings, key=lambda s: s.rfilename):
    print(f"{(s.size or 0) / 2**20:9.1f} MB  {s.rfilename}")
