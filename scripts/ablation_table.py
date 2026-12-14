"""The annuli ablation table of the paper: for every model and lambda, the
number of runs with at least 99% test sign-accuracy at the last epoch.

    uv run --no-sync python -m scripts.ablation_table [annuli1d]
"""

import argparse
import glob
import os

import pandas as pd

# (row label, csv glob relative to results/), in the order of the paper's table
ROWS = [
    ("NODE, endpoint", "node_{exp}_*.csv"),
    ("AIT-NODE, mean field", "ait_{exp}_*.csv"),
    ("AIT-NODE, endpoint", "ablation/ait-endpoint_{exp}_*.csv"),
    ("AIT-NODE, endpoint, no t input", "ablation/ait-endpoint-notime_{exp}_*.csv"),
    ("SAIT (no lambda)", "sait/sait-*_{exp}.csv"),
]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("experiment", nargs="?", default="annuli1d")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--threshold", type=float, default=0.99)
    args = p.parse_args()

    rows = []
    for label, pattern in ROWS:
        for path in sorted(glob.glob(os.path.join(args.results_dir, pattern.format(exp=args.experiment)))):
            df = pd.read_csv(path)
            last = df[df["epoch"] == df["epoch"].max()]
            name = label if not label.startswith("SAIT") else f"SAIT ({os.path.basename(path)[5:].split('_')[0]})"
            column = "no lambda" if label.startswith("SAIT") or label.startswith("NODE") else f"lam={df['lam'].iloc[0]:g}"
            rows.append(dict(model=name, column=column,
                             solved=int((last["test_score"] >= args.threshold).sum()),
                             runs=last["run"].nunique()))
    if not rows:
        raise SystemExit(f"no results for {args.experiment} in {args.results_dir}")
    table = pd.DataFrame(rows)
    order = list(dict.fromkeys(table["model"]))
    columns = ["no lambda"] + sorted((c for c in table["column"].unique() if c != "no lambda"),
                                     key=lambda c: float(c.split("=")[1]))
    wide = table.pivot_table(index="model", columns="column", values="solved", aggfunc="first")
    wide = wide.reindex(index=order, columns=[c for c in columns if c in wide.columns])
    wide = wide.map(lambda v: "" if pd.isna(v) else str(int(v)))
    print(f"runs (of {table['runs'].max()}) with test accuracy >= {args.threshold:.0%}, "
          f"{args.experiment}, last epoch")
    print(wide.to_string())


if __name__ == "__main__":
    main()
