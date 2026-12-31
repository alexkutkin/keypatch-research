"""Stage the archived V5 scripts and public manifests into an empty workdir.

No dataset, fitted model or intermediate prediction is downloaded or created.
The exact input prerequisites are listed in research/REPRODUCTION.md.
"""
import argparse
from pathlib import Path
import shutil

ARCHIVE = Path(__file__).resolve().parents[1] / "research/experiments/contextual-typos"


def stage(dest):
    dest = Path(dest).resolve()
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f"Destination is not empty: {dest}")
    dest.mkdir(parents=True, exist_ok=True)

    def copy(src, target):
        p = dest / target
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ARCHIVE / src, p)

    # Recreate the historical lab layout. Do not copy model weights or results
    # to filenames used by the training/evaluation scripts.
    for p in (ARCHIVE / "v1").glob("*.py"):
        copy("v1/" + p.name, p.name)
    for folder in ("v2", "v3-round/v3", "v4-round/v4", "v5-round/v5"):
        target = folder.split("/")[-1]
        for p in (ARCHIVE / folder).glob("*.py"):
            copy(folder + "/" + p.name, target + "/" + p.name)
        copy("v1/freeze.py", target + "/freeze.py")
    for p in (ARCHIVE / "v5-round").glob("*.py"):
        copy("v5-round/" + p.name, p.name)
    for src, dst in [
        ("v4-round/noisy_channel.py", "noisy_channel.py"),
        ("v4-round/cross_fit.json", "cross_fit_ref.json"),
        ("v4-round/sage_preds.py", "sage_preds.py"),
        ("v5-round/run_duplicate.sh", "run_duplicate.sh"),
        ("v1/manifest.json", "manifest-v1-ref.json"),
        ("v2/manifest.json", "manifest-v2-ref.json"),
        ("v3-round/v3/manifest.json", "manifest-v3-ref.json"),
        ("v4-round/v4/manifest.json", "manifest-v4-ref.json"),
        ("v5-round/v5/manifest.json", "manifest-v5-ref.json"),
    ]:
        copy(src, dst)
    for split in ("train-full", "dev-full", "v5"):
        for src, name in [
            ("v4-round/source_context_rank.py", "source_context_rank.py"),
            ("v4-round/sage_preds.py", "sage_preds.py"),
            ("v1/freeze.py", "freeze.py"),
        ]:
            copy(src, f"{split}/{name}")
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print("Staged source and manifests at", stage(args.directory))
    print("External datasets, lexicon, models and predictions are still required.")


if __name__ == "__main__":
    main()
