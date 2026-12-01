"""Assign a protein family to generated sequences by nearest training protein.

    uv run python eval/family_judge.py --check
    uv run python eval/family_judge.py --samples results/sequences/guided_HPr.csv --target HPr
    uv run python eval/family_judge.py --samples results/sequences/rnn_cfg.csv

A generated sequence carries no family label, so to ask whether guidance worked we need one.
Each sample is aligned against the training set with the same 3-mer prefilter and global
alignment used for the novelty measure, and takes the family of its closest training protein.

The judge is independent of every neural model trained here: it never sees the generator, the
guidance classifier, or the conditional model, so a guided sample is not graded by the predictor
that steered it. `--check` measures the judge itself, by labelling held-out test proteins whose
true family is known.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from protgen.metrics.sequences import NearestFinder, is_valid  # noqa: E402


def load_reference(path):
    """(sequences, families) of the training set, in one order."""
    frame = pd.read_csv(path)
    return frame["sequence"].tolist(), frame["family"].tolist()


def judge(sequences, finder, families, log=None):
    """The family of the nearest training protein for each sequence, None when unscoreable."""
    labels = []
    for done, sequence in enumerate(sequences, start=1):
        if not is_valid(sequence):
            labels.append(None)
        else:
            index, _ = finder.nearest(sequence)
            labels.append(None if index is None else families[index])
        if log and done % 250 == 0:
            log(f"  judged {done}/{len(sequences)}")
    return labels


def check(finder, families, data_dir, num=256, seed=0):
    """Judge held-out test proteins, whose true family is known, and report the accuracy."""
    test = pd.read_csv(data_dir / "test.csv")
    sample = test.sample(n=min(num, len(test)), random_state=seed)
    predicted = judge(sample["sequence"].tolist(), finder, families)
    correct = sum(p == t for p, t in zip(predicted, sample["family"]))
    print(f"judge accuracy on {len(sample)} held-out test proteins: "
          f"{correct}/{len(sample)} = {correct / len(sample):.3f}")
    return correct / len(sample)


def report(path, finder, families, target=None):
    """One on-target fraction per group of a sample file."""
    frame = pd.read_csv(path)
    print(f"\n{path}: {len(frame)} sequences")
    frame["judged"] = judge(frame["sequence"].tolist(), finder, families,
                            log=lambda message: print(message, flush=True))

    # The requested family is a column for the conditional model, and the same for every row of
    # a classifier-guidance sweep, where it is given with --target.
    if "family" in frame:
        frame["target"] = frame["family"]
    elif target:
        frame["target"] = target
    else:
        print(frame["judged"].value_counts(dropna=False).to_string())
        return None

    # Group by whatever distinguishes the settings within the file.
    keys = [name for name in ("setting", "guidance_w") if name in frame]
    frame["on_target"] = frame["judged"] == frame["target"]

    if keys:
        table = frame.groupby(keys + ["target"], sort=True)["on_target"].agg(["mean", "size"])
        print(table.round(3).to_string())
        overall = frame.groupby(keys, sort=True)["on_target"].mean()
        print("\nall families:")
        print(overall.round(3).to_string())
    else:
        print(f"on target: {frame['on_target'].mean():.3f}")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=Path, nargs="*", default=[],
                        help="sample CSVs to label; each needs a `sequence` column")
    parser.add_argument("--target", help="requested family, for a file without a `family` column")
    parser.add_argument("--reference", type=Path, default=ROOT / "data" / "train.csv")
    parser.add_argument("--check", action="store_true",
                        help="measure the judge on held-out test proteins")
    parser.add_argument("--out", type=Path, help="write the per-sequence labels here")
    args = parser.parse_args()

    sequences, families = load_reference(args.reference)
    print(f"indexing {len(sequences)} training sequences")
    finder = NearestFinder(sequences)

    if args.check:
        check(finder, families, args.reference.parent)

    for path in args.samples:
        frame = report(path, finder, families, target=args.target)
        if frame is not None and args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(args.out, index=False)
            print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
