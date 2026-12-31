"""Offline checks for archived aggregate results.

This does not rerun inference, train a model, or attest to labels. It checks
stored arithmetic, subset counts and split IDs against preserved manifests.
"""
from pathlib import Path
import hashlib
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "research/experiments/contextual-typos"
EDIT_TYPES = ("missing", "extra", "substitution", "swap")
RATIOS = {
    "precision": ("correct", "changes"),
    "recall": ("all_fixed", "all_total"),
    "oov_recall": ("oov_fixed", "oov_total"),
    "physical_recall": ("physical_fixed", "physical_total"),
    "clean_damage_rate": ("clean_damage", "clean_total"),
}
COUNT_FIELDS = (
    "clean_total", "clean_rows", "all_total", "oov_total", "physical_total",
    "dirty_rows", "changes", "correct", "all_fixed", "oov_fixed",
    "physical_fixed", "wrong", "clean_damage", "unaligned_changed",
    "clean_rows_changed", "all_fixed_rows",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_counts(m, label="metrics"):
    def count(key):
        n = m.get(key, 0)
        require(type(n) is int and n >= 0, f"{label}: invalid count {key}")
        return n

    for key in COUNT_FIELDS:
        count(key)
    require(count("changes") == count("correct") + count("wrong"),
            f"{label}: changes do not equal correct + wrong")
    require(count("correct") == count("all_fixed"), f"{label}: correct != all_fixed")
    require(count("physical_total") <= count("oov_total") <= count("all_total"),
            f"{label}: target subsets inconsistent")
    require(count("physical_fixed") <= count("oov_fixed") <= count("all_fixed"),
            f"{label}: fixed subsets inconsistent")
    for ratio, (num, den) in RATIOS.items():
        a, b = count(num), count(den)
        require(a <= b, f"{label}: {num} exceeds {den}")
        require(math.isclose(m[ratio], a / max(1, b), rel_tol=0, abs_tol=1e-12),
                f"{label}: {ratio} does not match archived counts")
    require(count("clean_rows_changed") <= count("clean_rows"),
            f"{label}: too many clean rows changed")
    require(count("all_fixed_rows") <= count("dirty_rows"),
            f"{label}: too many dirty rows fixed")
    require(count("clean_damage") <= count("wrong") and
            count("unaligned_changed") <= count("wrong"),
            f"{label}: damage counts exceed wrong edits")
    if "by_type" in m:
        for field in ("total", "fixed"):
            overall = "all_total" if field == "total" else "all_fixed"
            require(sum(m["by_type"].get(k, {}).get(field, 0) for k in EDIT_TYPES)
                    == count(overall), f"{label}: per-type {field} mismatch")
    if "by_domain" in m:
        for domain, part in m["by_domain"].items():
            validate_counts(part, f"{label}/{domain}")
        for key in COUNT_FIELDS:
            require(sum(x.get(key, 0) for x in m["by_domain"].values()) == count(key),
                    f"{label}: domain totals differ for {key}")
    return m


def load(rel):
    return json.loads((LAB / rel).read_text(encoding="utf-8"))


def manifest_counts(rel, expected_rows, expected_targets):
    data = load(rel)
    ids = [row for part in data.values() for row in part["ids"]]
    require(len(ids) == len(set(ids)) == expected_rows, f"{rel}: row count or duplicate")
    targets = sum(sum(part["classes"].get(k, 0) for k in EDIT_TYPES)
                  for part in data.values())
    require(targets == expected_targets, f"{rel}: target count mismatch")
    return set(ids)


def verify():
    seen = set()
    for rel, rows, targets in [
        ("v1/manifest.json", 3200, 1792),
        ("v2/manifest.json", 3960, 2046),
        ("v3-round/v3/manifest.json", 880, 481),
        ("v4-round/v4/manifest.json", 1033, 668),
        ("v5-round/v5/manifest.json", 1066, 694),
    ]:
        ids = manifest_counts(rel, rows, targets)
        require(not (ids & seen), f"{rel}: source ID overlap with earlier split")
        seen.update(ids)

    cases = []
    for label, rel in [
        ("V4 conservative", "v4-round/cross_evaluated_v4.json"),
        ("V4 physical", "v4-round/cross_evaluated_v4_physical.json"),
        ("V4 balanced", "v4-round/cross_evaluated_v4_balanced.json"),
        ("GERA strict", "v4-round/cross_evaluated_gera_physical.json"),
    ]:
        cases.append((label, validate_counts(load(rel), label)))
    results = load("v5-round/fallback_v5_v5.json")
    for key in ("primary", "fallback", "rule_only_diagnostic"):
        cases.append(("V5 " + key, validate_counts(results[key], key)))
    a, b = results["primary"], results["fallback"]
    for field in ("changes", "correct", "wrong"):
        require(b[field] - a[field] == results["additional_" + field],
                f"V5 additional_{field}: inconsistent")
    require(results["eligible_abstentions"] == 3 and a == b,
            "V5 frozen verifier should be unchanged on three eligible abstentions")
    gera = dict(cases)["GERA strict"]
    diagnostic = load("v4-round/gera_secondary_diagnostic.json")["physical"]
    require(diagnostic["strict_typo_correct"] == gera["correct"] and
            diagnostic["other_annotated_S:ORTH"] +
            diagnostic["no_matching_single_word_annotation"] == gera["wrong"],
            "GERA diagnostic counts do not match strict result")
    require((gera["physical_fixed"], gera["physical_total"], gera["all_fixed"],
             gera["all_total"], gera["changes"]) == (18, 18, 18, 32, 47),
            "GERA expected strict counts differ")

    lines = ["| Policy | Correct / edits | Precision | Broad recall | Physical recall |",
             "|---|---:|---:|---:|---:|"]
    for label, m in cases:
        lines.append(f"| {label} | {m['correct']}/{m['changes']} | {m['precision']:.2%} "
                     f"| {m['all_fixed']}/{m['all_total']} | "
                     f"{m['physical_fixed']}/{m['physical_total']} |")
    return "\n".join(lines)


def verify_hashes():
    for line in (ROOT / "audit/archive.sha256").read_text().splitlines():
        expected, rel = line.split("  ", 1)
        actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        require(actual == expected, f"{rel}: archive checksum mismatch")


if __name__ == "__main__":
    try:
        verify_hashes()
        print(verify())
        print("\nStored checksums, aggregate arithmetic and source IDs verified.")
        print("No model inference was run.")
    except (ValueError, KeyError, OSError) as exc:
        print(f"Verification failed: {exc}", file=sys.stderr)
        sys.exit(1)
