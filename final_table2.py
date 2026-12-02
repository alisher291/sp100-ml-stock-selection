import argparse
import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description="Final paper inference: two direct ML-only contrasts plus seven hybrid contrasts.")
parser.add_argument("archive", type=Path, help="The full backtest ZIP with weekly returns and the seven component checks.")
parser.add_argument("--output", type=Path, default=Path("results/table2_nine_tests.csv"))
args = parser.parse_args()

with zipfile.ZipFile(args.archive) as z:
    old = pd.read_csv(z.open("paired_hac_tests.csv"))
    pairs = [(family + "_ml_only", family + "_rule_only") for family in ["momentum", "mean_reversion"]]
    pairs += list(zip(old.strategy_a, old.strategy_b))
    assert len(pairs) == len(set(pairs)) == 9, "Expected the seven unique intermediate contrasts."

    def get(key):
        file = "benchmark_spy.csv" if key == "spy" else "weekly_" + key + ".csv"
        with z.open(file) as stream:
            t = pd.read_csv(stream, index_col=0, parse_dates=True).net_ret
        assert len(t) == 417 and t.index.is_unique and t.index.is_monotonic_increasing and t.notna().all()
        return t

    rows = []
    for a, b in pairs:
        x, y = get(a), get(b)
        assert x.index.equals(y.index) and x.index[0] == pd.Timestamp("2018-01-05") and x.index[-1] == pd.Timestamp("2025-12-26")
        v = (x - y).values
        m = v.mean()
        u = v - m
        n = len(v)
        omega = (u @ u + 2 * sum((1 - j / 5) * (u[j:] @ u[:-j]) for j in range(1, 5))) / n
        se = (omega / (n - 1)) ** 0.5
        p = math.erfc(abs(m / se) / 2**0.5)
        rows.append([a, b, m, se, p, m - 1.96 * se, m + 1.96 * se])

t = pd.DataFrame(rows, columns=["a", "b", "mean", "se", "p", "lo", "hi"])
np.testing.assert_allclose(t.p[2:], old.two_sided_normal_p, atol=1e-10)
order = np.argsort(t.p)
adj = np.zeros(9)
adj[order] = np.minimum(1, np.maximum.accumulate(t.p.to_numpy()[order] * np.arange(9, 0, -1)))
t["holm"] = adj
print(t.to_string(index=False))
args.output.parent.mkdir(parents=True, exist_ok=True)
t.to_csv(args.output, index=False)
