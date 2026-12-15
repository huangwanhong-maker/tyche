"""Reference values for tyche's box search (check_box_search.cpp), from astropy and scipy.

Writes tests/fixtures/box-reference.txt: one line per record, a key and then its numbers,

    key v0 v1 v2 …

('#' starts a comment).

- box/t, box/y, box/sigma: 420 uneven times over 60 days with a gap, values with a dip of depth 0.8 for 0.31 every
  3.7, and errors that differ from one observation to the next (numpy's PCG64, seeded).
- box/trial (one line for each pair of a period and a duration): the period, the duration, and of
  astropy.timeseries.BoxLeastSquares(t, y, dy).power(period, duration, method='slow', objective='snr', oversample=20) the
  depth's S, the centre, the depth and the depth's error. The 'slow' method sums over the observations themselves, with no
  bins, for centres spaced by duration/oversample.
- median/t, median/y, median/out: an evenly sampled series and scipy.ndimage.median_filter(y, size=15, mode='mirror') away
  from its ends.

    python3 -I foundations/tyche/time_series/tests/make_box_fixtures.py
"""

import datetime
from pathlib import Path

import astropy
import numpy as np
import scipy
from astropy.timeseries import BoxLeastSquares
from scipy.ndimage import median_filter

OUT = Path(__file__).resolve().parent / "fixtures" / "box-reference.txt"


def row(key, values):
    return key + " " + " ".join(f"{float(v):.17g}" for v in values)


def main() -> None:
    lines = [
        f"# tyche time_series: reference values from astropy {astropy.__version__} and scipy {scipy.__version__} (numpy {np.__version__}), {datetime.date.today().isoformat()}.",
        "# Written by make_box_fixtures.py; each line is a key and its numbers.",
    ]
    rng = np.random.default_rng(20261215)
    t = np.sort(rng.uniform(0, 60, 420))
    t = np.concatenate([t[t < 24], t[t >= 24] + 5.5])
    sigma = rng.uniform(0.2, 0.6, t.size)
    period, epoch, duration, depth = 3.7, 1.234, 0.31, 0.8
    inside = np.abs((t - epoch + period / 2) % period - period / 2) < duration / 2
    y = 10.0 - depth * inside + sigma * rng.standard_normal(t.size)
    lines += [row("box/t", t), row("box/y", y), row("box/sigma", sigma)]
    model = BoxLeastSquares(t, y, sigma)
    for p in [1.3, 2.111, 3.55, 3.7, 3.71, 5.0, 7.4, 11.1]:
        for d in [0.2, 0.31, 0.5]:
            r = model.power([p], [d], method="slow", objective="snr", oversample=20)
            lines.append(row("box/trial", [p, d, r.depth_snr[0], r.transit_time[0], r.depth[0], r.depth_err[0]]))
    x = np.cumsum(rng.standard_normal(300))
    lines += [row("median/y", x), row("median/out", median_filter(x, size=15, mode="mirror"))]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
