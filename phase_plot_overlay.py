"""Overlaid phase plots, with the axis under our control.

AxoGraph autoscales to the widest trace. One neuron in this dataset rises at 954 mV/ms, over
three standard deviations above its group and genuinely the fastest cell in the set, so the
dV/dt axis stretches to accommodate it and the repolarising half of the loop, where the fAHP
difference lies, is squeezed into a fraction of the panel.

The fix is to set the axis rather than to remove the cell. Two panels are drawn from the
same, complete data: the full loop with the dV/dt axis clipped to a percentile of the
group so the outlier runs off the top rather than compressing everything else, and a second
panel zoomed on the repolarising trough where the genotypes differ.

Control traces are black and dKO red, drawn over them. Line weight and transparency are set
by LW and ALPHA below; at this many overlaid traces, heavier lines need a lower alpha or the
density information is lost.

Traces are the threshold-baselined captures, so voltage is plotted relative to each spike's
own threshold. Orientation is the conventional one, membrane
potential on x and dV/dt on y -- AxoGraph plots these transposed.
"""
import struct
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
from scipy.signal import savgol_filter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

ROOT = Path(__file__).parent
OUT = ROOT / "analysis"
PALETTE = {"Uninfected": "#000000", "dKO": "#D62728"}
LW, ALPHA = 1.05, 0.55        # line weight and transparency of the overlaid traces
TAG = {"Uninfected": "Uninfected", "dKO": "Pten Raptor dKO"}
LABEL = {"Uninfected": "Uninfected", "dKO": "$\\it{Pten;Raptor}$ dKO"}
SCALE = 1.25
YTOP_PCT = 98          # clip the dV/dt axis here, so one fast cell cannot set the scale

rcParams["font.family"] = "sans-serif"
rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
rcParams["pdf.fonttype"] = 42
rcParams["ps.fonttype"] = 42


def read_axgx(p):
    b = Path(p).read_bytes()
    ncol = struct.unpack(">l", b[8:12])[0]
    i, ser, cols = 12, None, []
    for _ in range(ncol):
        n, t, tl = struct.unpack(">lll", b[i:i + 12]); i += 12 + tl
        if t == 9:
            ser = struct.unpack(">dd", b[i:i + 16]); i += 16
        else:
            cols.append(np.frombuffer(b[i:i + 8 * n], dtype=">f8").astype(float)); i += 8 * n
    return ser, cols


data, peaks, troughs = {}, [], []
for geno in ("Uninfected", "dKO"):
    ser, cols = read_axgx(OUT / ("AP captures baselined - %s.axgx" % TAG[geno]))
    fs = 1.0 / ser[1]
    tr = []
    for v in cols:
        y = v * 1e3
        dv = np.gradient(savgol_filter(y, 7, 3)) * fs / 1e3
        tr.append((y, dv))
        peaks.append(dv.max())
        troughs.append(dv.min())
    data[geno] = tr

ytop = float(np.percentile(peaks, YTOP_PCT))
ybot = float(np.min(troughs))
clipped = sum(1 for p in peaks if p > ytop)

fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6))

for ax, zoom in zip(axes, (False, True)):
    for geno in ("Uninfected", "dKO"):
        for k, (y, dv) in enumerate(data[geno]):
            ax.plot(y, dv, lw=LW, color=PALETTE[geno], alpha=ALPHA,
                    label=(LABEL[geno] + " (n = %d)" % len(data[geno])) if k == 0 else None,
                    zorder=2 if geno == "Uninfected" else 3)
    ax.axhline(0, color="black", lw=0.7, zorder=1)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel("Membrane potential from threshold (mV)",
                  fontsize=10 * SCALE, fontweight="bold")
    ax.set_ylabel("dV/dt (mV ms$^{-1}$)", fontsize=10 * SCALE, fontweight="bold")
    ax.tick_params(labelsize=8.5 * SCALE)
    if zoom:
        ax.set_ylim(ybot * 1.08, 60)
        ax.set_xlim(-25, 100)
        ax.set_title("repolarising trough and fAHP", fontsize=9.5 * SCALE)
    else:
        ax.set_ylim(ybot * 1.08, ytop * 1.02)
        ax.set_xlim(-25, 105)
        ax.set_title("full trajectory, dV/dt axis clipped at the %dth percentile"
                     % YTOP_PCT, fontsize=9.5 * SCALE)
        ax.legend(fontsize=8.5 * SCALE, frameon=False, loc="upper left")

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / ("Phase plot overlay.%s" % ext), dpi=500, facecolor="white")

print("dV/dt axis: %.0f to %.0f mV/ms (%dth percentile cap)" % (ybot, ytop, YTOP_PCT))
print("   %d of %d traces run off the top and are clipped, not removed" % (clipped, len(peaks)))
for geno in ("Uninfected", "dKO"):
    tro = np.array([dv.min() for _, dv in data[geno]])
    print("   %-12s repolarising trough %7.1f +- %4.1f mV/ms"
          % (geno, tro.mean(), tro.std(ddof=1) / np.sqrt(len(tro))))
print("\nwrote 'Phase plot overlay.png' and .pdf")
