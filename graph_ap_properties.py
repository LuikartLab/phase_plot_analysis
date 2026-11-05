"""Six dot plots of action potential properties, one point per neuron.

Panels are drawn unlettered, at a fixed geometry and type scale, so that panel letters can
be assigned when the figure is assembled and reordering the panels needs no change here.

Four measures come straight from the capture: spike amplitude, rate of rise, repolarisation
rate and spike threshold. The AIS and somatic components are taken from
'rising_phase_components.csv', which applies the corrected landmark rule -- the deepest interior
trough of d2V/dt2 standing clear of that trace's own noise, rather than the single most
negative sample of d2V/dt2, which on these recordings usually sits at the window's edge and
caused most traces to be reported as having no saddle.

Two things to keep in mind when reading the last two panels. The somatic component is by
definition the maximum of the first derivative, so it is the same quantity as the rate of
rise up to the smoothing window, and the two panels are not independent. The AIS component
exists only where a saddle is resolvable in the second derivative, which at this sampling rate is a
minority of spikes, so that panel carries its own smaller n. See README.md.

One action potential per neuron, so the group comparison is a Welch t-test; a dataset with
several spikes per neuron would need a mixed-effects model instead.
"""
import csv
import struct
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

ROOT = Path(__file__).parent
OUT = ROOT / "analysis"

PALETTE = {"Uninfected": "#808080", "dKO": "#128D8D"}
EDGE = {"Uninfected": "#4D4D4D", "dKO": "#0A5F5F"}
SCALE = 1.65
FS_YLABEL, FS_YTICK = 10.0 * SCALE, 8.5 * SCALE
FS_XTICK, FS_STAR = 8.5 * SCALE * 0.82, 12.0 * SCALE
FIGSIZE, MARKER, JITTER = (3.15, 4.0), 28.0 * SCALE, 0.095
TAG = {"Uninfected": "Uninfected", "dKO": "Pten Raptor dKO"}

rcParams["font.family"] = "sans-serif"
rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
rcParams["pdf.fonttype"] = 42
rcParams["ps.fonttype"] = 42


def stars(p):
    return "****" if p < 1e-4 else "***" if p < 1e-3 else "**" if p < 1e-2 \
        else "*" if p < 0.05 else "ns"


def read_axgx(path):
    b = Path(path).read_bytes()
    ncol = struct.unpack(">l", b[8:12])[0]
    i, ser, cols = 12, None, []
    for _ in range(ncol):
        n, t, tl = struct.unpack(">lll", b[i:i + 12])
        i += 12 + tl
        if t == 9:
            ser = struct.unpack(">dd", b[i:i + 16]); i += 16
        else:
            cols.append(np.frombuffer(b[i:i + 8 * n], dtype=">f8").astype(float))
            i += 8 * n
    return ser, cols


def check_labels(fig, ax):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(renderer=r) for t in ax.get_xticklabels()]
    w, _ = fig.canvas.get_width_height()
    out = []
    for i in range(len(boxes) - 1):
        gap = boxes[i + 1].x0 - boxes[i].x1
        if gap < 0:
            out.append("labels %d/%d overlap by %.0f px" % (i, i + 1, -gap))
    for i, b in enumerate(boxes):
        if b.x0 < 0:
            out.append("label %d overflows left" % i)
        if b.x1 > w:
            out.append("label %d overflows right" % i)
    return out


def panel(w, d, key, ylabel, pval):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    rng = np.random.default_rng(7)
    for i, (v, g) in enumerate(((w, "Uninfected"), (d, "dKO"))):
        x = rng.normal(i, JITTER, len(v))
        ax.scatter(x, v, s=MARKER, c=PALETTE[g], edgecolor=EDGE[g],
                   linewidth=0.5 * SCALE, zorder=3, clip_on=False)
        m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        ax.plot([i - 0.28, i + 0.28], [m, m], color="black", lw=1.5 * SCALE, zorder=5,
                solid_capstyle="butt")
        ax.errorbar(i, m, se, color="black", lw=1.3 * SCALE, capsize=4 * SCALE,
                    capthick=1.3 * SCALE, zorder=5, fmt="none")

    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Wild-type\n(%d)" % len(w), "$Pten$;$Raptor$\ndKO (%d)" % len(d)],
                       fontsize=FS_XTICK, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=FS_YLABEL, fontweight="bold")
    ax.tick_params(axis="y", labelsize=FS_YTICK, width=1.1 * SCALE, length=4 * SCALE)
    ax.tick_params(axis="x", length=0)
    for lab in ax.get_yticklabels():
        lab.set_fontweight("bold")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(1.1 * SCALE)
        ax.spines[sp].set_color("black")

    lo, hi = ax.get_ylim()
    span = hi - lo
    y = max(np.concatenate([w, d])) + 0.10 * span
    ax.plot([0, 0, 1, 1], [y, y + 0.02 * span, y + 0.02 * span, y], color="black",
            lw=1.1 * SCALE, clip_on=False)
    ax.text(0.5, y + 0.03 * span, stars(pval), ha="center", va="bottom",
            fontsize=FS_STAR, fontweight="bold")

    fig.subplots_adjust(left=0.33, right=0.99, top=0.90, bottom=0.21)
    probs = check_labels(fig, ax)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / ("graph %s.%s" % (key, ext)), dpi=500, facecolor="white")
    plt.close(fig)
    return probs


# ---------------------------------------------------------------- gather
rows = {r["cell"]: r for r in csv.DictReader(open(OUT / "ap_properties.csv",
                                                  encoding="utf-8"))}
ais = {r["cell"]: r for r in csv.DictReader(open(OUT / "rising_phase_components.csv",
                                                 encoding="utf-8"))}
data = {g: [] for g in ("Uninfected", "dKO")}
for geno in ("Uninfected", "dKO"):
    sub = sorted([r for r in rows.values() if r["genotype"] == geno],
                 key=lambda r: int(r["column"]))
    for r in sub:
        a = ais.get(r["cell"], {})
        num = lambda k: (float(a[k]) if a.get(k) not in ("", "None", None) else np.nan)
        data[geno].append(dict(cell=r["cell"],
                               ap_amplitude=float(r["ap_amplitude"]),
                               peak_dvdt=float(r["peak_dvdt"]),
                               min_dvdt=abs(float(r["min_dvdt"])),
                               v_threshold=float(r["v_threshold"]),
                               somatic_component=num("somatic"),
                               ais_component=num("ais")))

SPEC = [("ap_amplitude", "Spike Amplitude (mV)"),
        ("peak_dvdt", "Rate of Rise (mV/ms)"),
        ("min_dvdt", "Repolarization Rate (mV/ms)"),
        ("v_threshold", "Spike Threshold (mV)"),
        ("ais_component", "AIS Component (mV/ms)"),
        ("somatic_component", "Somatic Component (mV/ms)")]

print("%-20s%10s%10s%10s%11s%7s   n" % ("graph", "WT", "dKO", "% diff", "p", "sig"))
for key, ylab in SPEC:
    w = np.array([r[key] for r in data["Uninfected"] if np.isfinite(r[key])])
    d = np.array([r[key] for r in data["dKO"] if np.isfinite(r[key])])
    t, p = stats.ttest_ind(w, d, equal_var=False)
    probs = panel(w, d, key, ylab, p)
    print("%-20s%10.2f%10.2f%9.1f%%%11.3g%7s   %d / %d%s"
          % (key, w.mean(), d.mean(), 100 * (d.mean() - w.mean()) / abs(w.mean()),
             p, stars(p), len(w), len(d),
             "" if not probs else "   labels: " + "; ".join(probs)))

sw = np.array([r["somatic_component"] for r in data["Uninfected"]])
pw = np.array([r["peak_dvdt"] for r in data["Uninfected"]])
ok = np.isfinite(sw)
print("\nsomatic component vs rate of rise (uninfected): r = %.4f -- the same quantity"
      % np.corrcoef(sw[ok], pw[ok])[0, 1])
for g in ("Uninfected", "dKO"):
    n = sum(1 for r in data[g] if np.isfinite(r["ais_component"]))
    print("   %-12s AIS trough resolved in %d of %d spikes (%.0f%%)"
          % (g, n, len(data[g]), 100 * n / len(data[g])))
print("\nwrote 6 panels (PNG at 500 dpi and vector PDF) to %s" % OUT)
