"""Contrastive vocabulary for CLIP-DINOiser relevancy (Round 4, ours).

ATLAS scores every pixel as a 2-way softmax: "a photo of a <task>" vs "a photo of a background". Anything that isn't
background then scores high for the task: the sofa for "tv", a dark lampshade for "tv" (0.998, Round 2). Here the
softmax also includes common indoor confusers, so a pixel only counts as the task if it looks more like the task than
like a sofa, lamp, painting, ... Column 1 of the softmax stays the task, so every ATLAS consumer (map relevancy,
clustering, regions, planner) works unchanged.
"""
CONFUSERS = ["sofa", "chair", "table", "lamp", "lampshade", "painting", "picture frame", "window", "door", "wall",
             "floor", "ceiling", "plant", "cabinet", "bed", "mirror", "cushion"]


def negatives_for(task):
    """Confusers minus anything that names (part of) the task itself."""
    t = task.lower()
    return [c for c in CONFUSERS if c not in t and t not in c]


def confusers_for(words, drop=()):
    """Part 2 Step 4: confusers for a decomposed task (several object words). A confuser is left out when it contains
    or is contained in an answer word (as negatives_for), or when it is listed in `drop`: the confusers whose CLIP text
    similarity to an answer word is >= 0.95, i.e. the same thing under another name (sofa ~ couch 0.98, cushion ~
    pillow 0.96; different things stay: table ~ desk 0.92, sofa ~ bed 0.87). Measured in scripts/decompose_tasks.py,
    stored per task in data/tasks/<scene>_decomposed.json. Without this, 'place to rest' scored its own answers
    against 'bed' and 'sofa' and they went dark (A63)."""
    ws = [w.lower() for w in words]
    return [c for c in CONFUSERS if c not in drop and not any(c in w or w in c for w in ws)]


class _MergedF:
    """Stands in for `torch.nn.functional` inside the two modules that score pixels / Gaussians against the text
    classes. Every ATLAS consumer reads column 1 of `softmax(sim * 100)` as "the task". With k answer words in
    columns 1..k, column 1 becomes their sum: P(any answer word) vs background and confusers. k = 1 (every concrete
    task, Part 1, Steps 1-3) returns softmax unchanged."""
    k = 1

    def __init__(self, real):
        self._F = real

    def __getattr__(self, name):
        return getattr(self._F, name)

    def softmax(self, x, dim=None, **kw):
        import torch
        out = self._F.softmax(x, dim=dim, **kw)
        k = _MergedF.k
        if k > 1 and out.size(dim) > k:
            merged = out.narrow(dim, 1, k).sum(dim, keepdim=True)
            out = torch.cat([out.narrow(dim, 0, 1), merged, out.narrow(dim, 2, out.size(dim) - 2)], dim)
        return out


def _merge_answer_columns(lfm, k):
    import sys
    head = lfm.clipdino.model.clip_backbone.decode_head
    for mod in {sys.modules[type(head).cls_seg.__module__], sys.modules[type(lfm).compute_relevancy_ptcloud.__module__]}:
        if not isinstance(mod.F, _MergedF):
            mod.F = _MergedF(mod.F)
    _MergedF.k = k


def set_vocabulary(lfm, task, negatives=(), positives=None):
    """Rebuild CLIP-DINOiser's text classifier as [background, task, *negatives] (same steps as ClipDino.set_prompt).
    positives (Part 2 Step 4): several answer words in place of the task phrase; their columns are merged into one."""
    import clip_dinoiser.clipdino_gpu as cg
    cd = lfm.clipdino
    pos = list(positives) if positives else [task]
    names = ["background", *pos, *negatives]
    cd.prompts = names
    cd.model = cg.build_model(cd.cfg.model, class_names=names)
    cd.model.load_state_dict(cd.checkpoint["model_state_dict"], strict=False)
    cd.model.eval().to(cd.device)
    cd.model.apply_found = True
    lfm.task = task
    _merge_answer_columns(lfm, len(pos))
    return names
