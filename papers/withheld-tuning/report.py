"""Writes all numbers, tables and figures of the paper from the files in results/.

Run with: uv run papers/withheld-tuning/report.py    needs pdflatex for the figures
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("pgf")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "generated"
RECORDING = "2013-01-10"
BLUE, GREEN, YELLOW = "#2a78d6", "#1baf7a", "#eda100"
INK, MUTED, GREY, GRID = "#1c1c1a", "#6b6a66", "#b9b8b3", "#e4e3df"
STYLE = {
    "pgf.texsystem": "pdflatex",
    "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}",
    "pgf.rcfonts": False,
    "font.family": "serif",
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 9,
    "axes.titlelocation": "left",
    "axes.axisbelow": True,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "legend.fontsize": 8,
}
NAMES = {
    "defaults": "Defaults",
    "nis": "NIS",
    "likelihood": "Likelihood",
    "next": "Next measurement",
    "withheld10": r"Withheld 10\,s",
    "withheld30": r"Withheld 30\,s",
    "withheld60": r"Withheld 60\,s",
    "hand": "By hand",
}
# Whole-drive errors (m) from the FusionCore paper, arXiv 2605.25239: theirs, robot_localization
PUBLISHED = {
    "2012-01-08": (18.6, 41.2),
    "2012-06-15": (49.2, 18.2),
    "2012-09-28": (10.8, 55.7),
    "2013-02-23": (59.4, 82.2),
    "2013-04-05": (12.1, 268.9),
}


def load(name) -> dict:
    return json.loads((HERE / f"results/{name}.json").read_text())


GPS = load("gps_errors")
DRIVES = GPS["days"]
RUNS = {name: load(name) for name in NAMES}
SCALAR = {n: {r["withheld"]: r for r in rows} for n, rows in load("scalar_models").items()}


def column(run, key, but=RECORDING) -> np.ndarray:
    """One value for each drive that was not used for tuning."""
    return np.array([run["days"][d][key] for d in DRIVES if d != but])


def geometric(values) -> float:
    return float(np.exp(np.mean(np.log(values))))


def short(value) -> str:
    return f"{value:.0f}" if value >= 20 else f"{value:.1f}"


def table(name, columns, head, rows):
    lines = [" & ".join(row) + r" \\" if isinstance(row, list) else row for row in rows]
    text = "\n".join([rf"\begin{{tabular}}{{{columns}}}\toprule", head + r" \\\midrule", *lines])
    (OUT / f"table_{name}.tex").write_text(text + "\n\\bottomrule\\end{tabular}\n")


def pairs():
    """Next measurement and withholding, tuned on the same recording."""
    for recording in (RECORDING, "2012-04-29", "2012-11-17"):
        suffix = "" if recording == RECORDING else f"_{recording}"
        yield recording, load(f"next{suffix}"), load(f"withheld30{suffix}")


def tables():
    head = (
        "&&&&\\multicolumn{4}{c}{GPS error (m)}\\\\\\cmidrule(l){5-8}\n"
        "Drive & min & km & Available & median & 95\\,\\% & RMS & max"
    )
    rows = [
        [day, f"{d['minutes']:.0f}", f"{d['km']:.1f}", rf"{100 * d['available']:.0f}\,\%"]
        + [f"{d['p50']:.1f}", f"{d['p95']:.1f}", f"{d['rms']:.1f}", f"{d['max']:.0f}"]
        for day, d in DRIVES.items()
    ]
    table("data", "lrrrrrrr", head, rows)

    shown = ("defaults", "nis", "likelihood", "next", "withheld30", "hand")
    labels = {**NAMES, "next": "Next", "withheld30": "Withheld"}
    rows = [
        [day, f"{d['rms']:.1f}", *(f"{RUNS[n]['days'][day]['rms_fix']:.1f}" for n in shown)]
        for day, d in DRIVES.items()
        if day != RECORDING
    ]
    gps = np.mean([d["rms"] for day, d in DRIVES.items() if day != RECORDING])
    errors = [f"{column(RUNS[n], 'rms_fix').mean():.1f}" for n in shown]
    nees = [column(RUNS[n], "nees") for n in shown]
    rows += [
        r"\midrule",
        ["Mean", f"{gps:.1f}", *errors],
        ["NEES, geom. mean", "", *(f"{geometric(v):.1f}" for v in nees)],
        ["NEES, worst drive", "", *(short(v.max()) for v in nees)],
    ]
    table("results", "lrrrrrrr", " & ".join(["Drive", "GPS", *(labels[n] for n in shown)]), rows)

    head = (
        "& IMU & \\multicolumn{2}{c}{GPS (m)} & \\multicolumn{2}{c}{Wheels} & No slip & Error & "
        "\\\\\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n"
        "Criterion & $\\sigma_a$ & white & $\\sigma_o$ & m/s & scale & m/s & (m) & NEES"
    )
    defaults = {"/imu": {"accel_noise": "0.0015"}, "/fix": {"noise": "3"}}
    defaults |= {"/odom": {"noise": "0.03"}, "no_side_slip": {"noise": "0.03"}}

    def first(value):
        return value.strip("()").split(",")[0]

    rows = []
    for name, label in NAMES.items():
        if name == "hand":
            continue
        found = RUNS[name].get("settings", defaults)
        rows.append([
            label,
            first(found["/imu"]["accel_noise"]),
            first(found["/fix"]["noise"]),
            first(found["/fix"].get("offset", "--")),
            first(found["/odom"]["noise"]),
            "yes" if "scale" in found["/odom"] else "--",
            first(found["no_side_slip"]["noise"]),
            f"{column(RUNS[name], 'rms_fix').mean():.1f}",
            short(geometric(column(RUNS[name], "nees"))),
        ])  # fmt: skip
    table("settings", "lrrrrrrrr", head, rows)

    head = (
        "& \\multicolumn{3}{c}{Error (m)} & \\multicolumn{3}{c}{NEES}"
        "\\\\\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\n"
        "Tuned on & Next & Withheld & better on & Next & Withheld & better on"
    )
    rows = []
    for recording, *both in pairs():
        a, b = (column(run, "rms_fix", recording) for run in both)
        c, d = (column(run, "nees", recording) for run in both)
        rows.append([
            recording,
            f"{a.mean():.1f}", f"{b.mean():.1f}", f"{np.sum(b < a)} of {len(a)}",
            f"{geometric(c):.1f}", f"{geometric(d):.1f}", f"{np.sum(d < c)} of {len(c)}",
        ])  # fmt: skip
    table("rec", "lrrrrrr", head, rows)


def numbers() -> dict:
    """All numbers in the text, as LaTeX commands."""
    motion, measurement = SCALAR["motion"], SCALAR["measurement"]
    days = DRIVES.values()
    medians = [d["p50"] for d in days]
    acf = np.array([d["acf"] for d in days])
    result = {
        "ToyBzero": f"{motion[0]['ratio']['60.0']:.1f}",
        "ToyBthirtyatthirty": f"{motion[30]['ratio']['30.0']:.1f}",
        "ToyBthirtyatsixty": f"{motion[30]['ratio']['60.0']:.1f}",
        "ToyBrmszero": f"{motion[0]['rms']:.2f}",
        "ToyBrmsthirty": f"{motion[30]['rms']:.2f}",
        "ToyAstdzero": f"{measurement[0]['stated']:.2f}",
        "ToyAstdthirty": f"{measurement[30]['stated']:.2f}",
        "TotalKm": f"{sum(d['km'] for d in days):.0f}",
        "GpsMedianRange": f"{min(medians):.1f}--{max(medians):.1f}",
        "GpsAcfTen": f"{acf[:, GPS['lags'].index(10)].mean():.2f}",
        "GpsAcfSixty": f"{acf[:, GPS['lags'].index(60)].mean():.2f}",
        "GpsLongestGap": f"{max(d['longest_gap'] for d in days) / 60:.0f}",
    }
    letters = {"withheld30": "W", "next": "O", "likelihood": "L", "nis": "N", "defaults": "D"}
    letters |= {"hand": "H", "withheld10": "WT", "withheld60": "WS"}
    for name, letter in letters.items():
        nees = column(RUNS[name], "nees")
        result[letter + "rms"] = f"{column(RUNS[name], 'rms_fix').mean():.1f}"
        result[letter + "nees"] = short(geometric(nees))
        result[letter + "worst"] = short(nees.max())

    errors, consistency = [], []
    for recording, *both in pairs():
        errors.append([column(run, "rms_fix", recording) for run in both])
        consistency.append([column(run, "nees", recording) for run in both])
    means = [following.mean() for following, _ in errors]
    following, withheld = np.hstack(errors)
    gain = np.mean(following - withheld)
    more, less = np.hstack(consistency)
    ours, theirs = RUNS["withheld30"]["days"], RUNS["next"]["days"]
    result |= {
        "RecOmin": f"{min(means):.1f}",
        "RecOmax": f"{max(means):.1f}",
        "Wins": str(np.sum(withheld < following)),
        "Total": str(len(withheld)),
        "WinsNees": str(np.sum(less < more)),
        "MeanGain": f"{gain:.1f}",
        "GainPct": f"{100 * gain / following.mean():.0f}",
        "Winsone": str(np.sum(errors[0][1] < errors[0][0])),
        "WnewA": f"{ours['2012-08-04']['rms_fix']:.1f}",
        "WnewB": f"{ours['2013-02-23']['rms_fix']:.1f}",
        "OnewA": f"{theirs['2012-08-04']['rms_fix']:.1f}",
        "OnewB": f"{theirs['2013-02-23']['rms_fix']:.1f}",
        "TuneMin": f"{RUNS['withheld30']['seconds'] / 60:.0f}",
        "FCours": ", ".join(f"{ours[d]['rms_all']:.1f}" for d in PUBLISHED),
        "FCfc": ", ".join(f"{v[0]:.1f}" for v in PUBLISHED.values()),
        "FCrl": ", ".join(f"{v[1]:.1f}" for v in PUBLISHED.values()),
    }
    return result


def scalar_figure():
    figure, (left, right) = plt.subplots(1, 2, figsize=(6.2, 2.5), layout="constrained")
    motion = SCALAR["motion"]
    for outage, color in (("30.0", BLUE), ("60.0", GREEN), ("120.0", YELLOW)):
        ratios = [row["ratio"][outage] for row in motion.values()]
        label = f"{float(outage):.0f} s outage"
        left.plot(range(len(ratios)), ratios, "o-", color=color, ms=4, lw=1.5, label=label)
    left.set(ylabel="True / stated variance", title="Motion error lasts")
    left.legend()
    kept = [s for s in SCALAR["measurement"] if s not in (1, 300)]
    ratios = [SCALAR["measurement"][s]["ratio"]["0.0"] for s in kept]
    right.plot(range(len(kept)), ratios, "o-", color=BLUE, ms=4, lw=1.5)
    right.set(title="Measurement error lasts")
    for axes, seconds, ticks in ((left, motion, [0.5, 1, 2, 5]), (right, kept, [1, 10, 100])):
        axes.axhline(1, color=MUTED, lw=0.8, ls="--")
        axes.set(yscale="log", xlabel="Withheld while tuning (s)")
        axes.set_xticks(range(len(seconds)), ["next", *list(seconds)[1:]])
        axes.set_yticks(ticks, [f"{t:g}" for t in ticks])
        axes.minorticks_off()
    right.set_ylim(0.7, 400)
    return figure


def gps_figure():
    figure, (left, right) = plt.subplots(1, 2, figsize=(6.2, 2.4), layout="constrained")
    acf, t = np.array([d["acf"] for d in DRIVES.values()]), np.linspace(0, 300, 200)
    left.plot(GPS["lags"], acf.T, color=GREY, lw=0.9)
    left.plot(GPS["lags"], acf.mean(axis=0), color=BLUE, lw=1.8, label="mean")
    left.plot(t, np.exp(-t / 60), "--", color=INK, lw=1, label=r"$e^{-t/60\,\mathrm{s}}$")
    left.set(xlabel="Time apart (s)", ylabel="Autocorrelation", xlim=(0, 300), ylim=(-0.2, 1.02))
    left.legend()
    y = np.arange(len(DRIVES))[::-1]
    median, most = np.array([(d["p50"], d["p95"]) for d in DRIVES.values()]).T
    right.hlines(y, median, most, color=GREY, lw=1.5)
    right.plot(median, y, "o", color=BLUE, ms=5, label="median")
    right.plot(most, y, "s", color=YELLOW, ms=4.5, label=r"95\,\%")
    right.set(xlabel="GPS error (m)", xlim=(0, 20))
    right.set_yticks(y, list(DRIVES), fontsize=7.5)
    right.grid(axis="y", visible=False)
    right.legend(loc="upper right", ncols=2, bbox_to_anchor=(1.02, 1.15))
    return figure


def results_figure():
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(6.2, 3.0), layout="constrained", sharey=True
    )
    days = [day for day in DRIVES if day != RECORDING]
    y = np.arange(len(days))[::-1]
    marks = {"defaults": (GREY, "s"), "next": (YELLOW, "^"), "withheld30": (BLUE, "o")}
    for name, (color, mark) in {**marks, "hand": (INK, "|")}.items():
        look = {"ms": 8, "mew": 1.6} if mark == "|" else {"ms": 5.5, "mew": 0}
        left.plot(column(RUNS[name], "rms_fix"), y, mark, color=color, label=NAMES[name], **look)
        right.plot(column(RUNS[name], "nees"), y, mark, color=color, **look)
    left.set(xlabel="Horizontal error, RMS (m)", xlim=(0, 17))
    left.set_yticks(y, days, fontsize=8)
    right.set(xscale="log", xlabel="NEES (1 is ideal)")
    right.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    right.axvline(1, color=MUTED, lw=0.8, ls="--")
    figure.legend(ncols=4, loc="outside upper center", handletextpad=0.2)
    return figure


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update(STYLE)
    tables()
    commands = [f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in numbers().items()]
    (OUT / "numbers.tex").write_text("".join(commands))
    for name, draw in (("scalar", scalar_figure), ("gps", gps_figure), ("results", results_figure)):
        draw().savefig(OUT / f"fig_{name}.pdf")
