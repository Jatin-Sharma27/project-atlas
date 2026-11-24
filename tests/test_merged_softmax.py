"""Part 2 Step 4: merging several answer words into ATLAS's 'task' column (atlas_sim/semantics.py)."""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from atlas_sim.semantics import _MergedF, confusers_for  # noqa: E402


def test_one_word_is_unchanged():
    m, x = _MergedF(F), torch.randn(5, 7)
    _MergedF.k = 1
    assert torch.equal(m.softmax(x * 100, dim=-1), F.softmax(x * 100, dim=-1))


def test_column_one_is_sum_of_answer_words():
    m = _MergedF(F)
    _MergedF.k = 3
    x = torch.randn(5, 7)
    y, p = m.softmax(x, dim=-1), F.softmax(x, dim=-1)
    assert y.shape == p.shape and torch.allclose(y[:, 1], p[:, 1:4].sum(1)) and torch.allclose(y[:, 0], p[:, 0])
    x4 = torch.randn(1, 6, 4, 4)                                    # cls_seg layout: (B, classes, H, W), dim=1
    assert torch.allclose(m.softmax(x4, dim=1)[0, 1], F.softmax(x4, dim=1)[0, 1:4].sum(0))
    _MergedF.k = 1


def test_confusers_drop_answers_and_synonyms():
    neg = confusers_for(["bed", "couch", "chair", "ottoman"], ["bed", "chair", "sofa"])
    assert not {"bed", "chair", "sofa"} & set(neg) and "lamp" in neg and "table" in neg


if __name__ == "__main__":
    for f in [test_one_word_is_unchanged, test_column_one_is_sum_of_answer_words, test_confusers_drop_answers_and_synonyms]:
        f()
    print("merged-softmax tests passed")
