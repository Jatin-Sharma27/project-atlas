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


def set_vocabulary(lfm, task, negatives=()):
    """Rebuild CLIP-DINOiser's text classifier as [background, task, *negatives] (same steps as ClipDino.set_prompt)."""
    import clip_dinoiser.clipdino_gpu as cg
    cd = lfm.clipdino
    names = ["background", task, *negatives]
    cd.prompts = names
    cd.model = cg.build_model(cd.cfg.model, class_names=names)
    cd.model.load_state_dict(cd.checkpoint["model_state_dict"], strict=False)
    cd.model.eval().to(cd.device)
    cd.model.apply_found = True
    lfm.task = task
    return names
