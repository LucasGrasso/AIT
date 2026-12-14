"""The reveal tables of the paper, from results/reveal/ (after
experiments.reveal.evaluate and experiments.reveal.diagnose).

    uv run --no-sync python -m scripts.reveal_tables

Table 1, per method: test accuracy, mean fraction read and solver steps (mean
over runs; SAIT at q = 0.5), the Spearman correlation of the stopping time
with tau, and the median of (stopping time - tau). Table 2, per model: the
medians of (time - tau) where its readout is first reliably right, where it
stops, and of SAIT's optimum p*, with the fraction read and the accuracy at
p*. Also: SAIT models against the threshold matched on validation accuracy.
"""

import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RESULTS = os.path.join("results", "reveal")
TABLE1 = [("fixed", 1.0, None), ("fixed", 0.9, None),
          ("ait", 0.01, "ait_0.01"), ("ait", 0.7, "ait_0.7"), ("ait", 2.0, "ait_2"),
          ("sait-r8-b0.1", 0.5, "sait-r8-b0.1_q0.5"), ("sait-r24-b0.1", 0.5, "sait-r24-b0.1_q0.5"),
          ("threshold", 0.9, "threshold0.9"), ("threshold", 0.95, "threshold0.95"), ("oracle", 0.0, "oracle"),
          ("sait-frozen-r16-b0.01-conf", 0.5, "sait-frozen-r16-b0.01-conf_q0.5"),
          ("sait-frozen-r8-b0.1-conf", 0.5, "sait-frozen-r8-b0.1-conf_q0.5"),
          ("sait-frozen-err-r8-b0.1-conf", 0.5, "sait-frozen-err-r8-b0.1-conf_q0.5"),
          ("sait-frozen-err-r16-b0.01-conf", 0.5, "sait-frozen-err-r16-b0.01-conf_q0.5")]
TABLE2 = ["ait_0.7", "sait-r8-b0.1", "sait-r16-b0.01", "sait-frozen-r8-b0.1-conf",
          "sait-frozen-r16-b0.01-conf", "sait-frozen-err-r8-b0.1-conf", "sait-frozen-err-r16-b0.01-conf"]


def main():
    ev = pd.read_csv(os.path.join(RESULTS, "eval.csv")).query("split == 'test'")
    g = ev.groupby(["method", "setting"])[["acc", "read_mean", "steps_mean"]].mean()
    h = np.load(os.path.join(RESULTS, "halting.npz"))
    tau = h["tau"]
    stops = defaultdict(list)
    for k in h.files:
        m = re.fullmatch(r"(.+)_run(\d+)", k)
        if m:
            stops[m.group(1)].append(h[k])

    print("Table 1: method setting | acc % read steps | rho stop-tau")
    for method, setting, key in TABLE1:
        acc, read, steps = g.loc[(method, setting)]
        rho = np.nanmean([spearmanr(t, tau).statistic for t in stops[key]]) if key else np.nan
        med = np.mean([np.median(t - tau) for t in stops[key]]) if key else np.nan
        print(f"  {method:32s} {setting:5g} | {100 * acc:5.1f} {read:.2f} {steps:5.1f} | {rho:5.2f} {med:+.2f}")

    d = pd.read_csv(os.path.join(RESULTS, "diagnostics", "stops.csv")).groupby("tag").mean(numeric_only=True)
    print("\nTable 2: model | ready stop p* | read and acc at p*")
    for tag in TABLE2:
        r = d.loc[tag]
        print(f"  {tag:32s} | {r.ready_minus_tau:.2f} {r.actual_minus_tau:.2f} "
              f"{r.get('pstar_minus_tau', np.nan):.2f} | {r.get('pstar_read', np.nan):.2f} "
              f"{100 * r.get('pstar_acc', np.nan):.1f}")
    ready = d.drop(index=["ait_2"], errors="ignore").ready_minus_tau
    print(f"  readout ready, all models but AIT lambda=2: {ready.min():.2f} to {ready.max():.2f}")

    mt = pd.read_csv(os.path.join(RESULTS, "matched.csv"))
    print("\nSAIT against the threshold matched on validation accuracy (q = 0.5, test):")
    sel = mt[mt.method.str.startswith("sait") & (mt.setting == 0.5)]
    print(sel.groupby("method")[["acc", "read", "thr_acc", "thr_read"]].mean().round(3).to_string())
    err = mt[mt.method.str.startswith("sait-frozen-err")]
    print(f"  0-1 models, every q and run: read - threshold's read, mean {(err.read - err.thr_read).mean():+.3f}")


if __name__ == "__main__":
    main()
