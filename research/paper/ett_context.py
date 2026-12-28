"""Descriptive ETT statistics. Standard library only. No learned forecasts."""
import csv
from datetime import datetime, timedelta
from itertools import islice
from math import sqrt
from pathlib import Path
from statistics import fmean
import sys

# Official ETT-small CSV files at this revision, first 360 days only.
REV = "1d16c8f4f943005d613b5bc962e9eeb06058cf07"
SETS = ("ETTh1", "ETTh2", "ETTm1", "ETTm2")
COLUMNS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]


def correlation(x, y):
    mx, my = fmean(x), fmean(y)
    a = [v - mx for v in x]
    b = [v - my for v in y]
    return sum(u*v for u, v in zip(a, b)) / sqrt(sum(u*u for u in a) * sum(v*v for v in b))


def describe(name, root):
    q = 24 if name.startswith("ETTh") else 96
    with (root / (name + ".csv")).open(encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        assert next(reader)[1:] == COLUMNS
        rows = list(islice(reader, 360*q))
    assert len(rows) == 360*q
    dates = [datetime.fromisoformat(row[0]) for row in rows]
    step = timedelta(days=1) / q
    assert all(b-a == step for a, b in zip(dates, dates[1:]))
    for i, channel in enumerate(COLUMNS, 1):
        x = [float(row[i]) for row in rows]
        mu = fmean(x)
        # Nonoverlapping Haar pairs. Denominator is total centered energy.
        share = sum((u-v)**2/2 for u, v in zip(x[::2], x[1::2])) / sum((u-mu)**2 for u in x)
        # Compare clock-aligned lags on exactly the same 339 target days.
        start = 21*q
        r = [correlation(x[start:], x[start-d*q:len(x)-d*q]) for d in range(1,22)]
        yield [name, channel, *[f"{v:.8f}" for v in [share, *r]]]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["dataset", "channel", "haar_detail_share", *[f"day_{d}" for d in range(1,22)]])
    for dataset in SETS:
        writer.writerows(describe(dataset, Path(sys.argv[1])))
