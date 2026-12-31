"""Independent, model-free exercise of the contextual evaluation rules.

The original V4/V5 scorer and frozen artifacts remain in research/. Here a
caller supplies a dictionary predicate, so tests can run without pymorphy3.
The exact edit classifier and alignment are loaded from the archived script.
"""
from collections import Counter
import importlib.util
from pathlib import Path

SOURCE = (Path(__file__).resolve().parents[1] /
          "research/experiments/contextual-typos/v4-round/v2/freeze.py")
spec = importlib.util.spec_from_file_location("frozen_edit_rules", SOURCE)
rules = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rules)
KEY = {c: (row, col + (0.25 if row == 1 else 0.5 if row == 2 else 0))
       for row, chars in enumerate(("йцукенгшщзхъ", "фывапролджэ", "ячсмитьбю"))
       for col, c in enumerate(chars)}


def likely_physical(x, y):
    edit = rules.kind(x, y)
    if edit in ("missing", "extra", "swap"):
        return True
    if edit != "substitution":
        return False
    i = next(i for i, (a, b) in enumerate(zip(x, y)) if a != b)
    p, q = KEY.get(x[i]), KEY.get(y[i])
    return p is not None and q is not None and abs(p[0] - q[0]) <= 1 and abs(p[1] - q[1]) <= 1.2


def score(source, reference, replacements, is_known):
    """Count accepted replacements by source alphabetic token index.

    This exercises the archived alignment and edit definition on invented
    examples. It does not reproduce model predictions or real dictionary
    membership.
    """
    src = rules.toks(source)
    aligned = rules.alignment(source, reference)
    result = Counter()
    result["clean_rows"] = int(source == reference)
    for i, raw in enumerate(src):
        gold = aligned.get(i, "")
        edit = rules.kind(raw, gold)
        target = edit in rules.TYPES
        oov = target and not is_known(raw)
        physical = oov and likely_physical(raw, gold)
        result["all_total"] += target
        result["oov_total"] += oov
        result["physical_total"] += physical
        result["clean_total"] += edit == "same"
        if i not in replacements:
            continue
        result["changes"] += 1
        if target and replacements[i].casefold() == gold:
            result["correct"] += 1
            result["all_fixed"] += 1
            result["oov_fixed"] += oov
            result["physical_fixed"] += physical
        else:
            result["wrong"] += 1
            result["clean_damage"] += edit == "same"
            result["unaligned_changed"] += not gold
    if set(replacements) - set(range(len(src))):
        raise ValueError("replacement token index out of range")
    result["clean_rows_changed"] = int(bool(replacements) and source == reference)
    return result
