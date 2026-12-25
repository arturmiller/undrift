"""How large the errors of the GPS are and how long they last (Table 1, Figure 3).

Run with: uv run papers/withheld-tuning/gps_errors.py    takes about a minute
"""

import json

import numpy as np
from experiments import DAYS, HERE, nclt

LAGS = np.array([1, 2, 5, 10, 20, 30, 45, 60, 90, 120, 180, 240, 300])  # seconds
LARGE = 30.0  # metres, larger errors do not count for the autocorrelation


def errors(day) -> dict:
    drive = nclt.load(nclt.download(day))
    fixes = [m for m in drive.messages if m.topic == "/fix" and m.t > 20]
    t = np.array([m.t for m in fixes])
    true = np.column_stack([np.interp(t, drive.t, drive.position[:, i]) for i in (0, 1)])
    error = np.array([m.value for m in fixes])[:, :2] - true
    size = np.hypot(*error.T)

    # One error per second, missing where there is no fix
    seconds = np.arange(20, drive.t[-1], 1.0)
    i = np.clip(np.searchsorted(t, seconds), 0, len(t) - 1)
    available = np.abs(t[i] - seconds) < 0.6
    regular = np.where(available[:, None], error[i], np.nan)
    regular[np.hypot(*regular.T) > LARGE] = np.nan
    variance = np.nanmean(regular**2)
    return {
        "minutes": float(drive.t[-1] / 60),
        "km": float(np.sum(np.hypot(*np.diff(drive.position[:, :2], axis=0).T)) / 1000),
        "rms": nclt.rms(size),
        "p50": float(np.median(size)),
        "p95": float(np.percentile(size, 95)),
        "max": float(size.max()),
        "available": float(np.mean(available)),
        "longest_gap": float(np.diff(t).max()),
        "acf": [float(np.nanmean(regular[:-k] * regular[k:]) / variance) for k in LAGS],
    }


if __name__ == "__main__":
    days = {day: errors(day) for day in DAYS}
    for day, d in days.items():
        print(day, {k: round(v, 2) for k, v in d.items() if k != "acf"})
    result = {"lags": LAGS.tolist(), "days": days}
    (HERE / "results/gps_errors.json").write_text(json.dumps(result, indent=1))
