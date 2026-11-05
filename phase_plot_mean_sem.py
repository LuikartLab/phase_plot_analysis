"""Mean phase plot with SEM at every sample, in the style of the NRG1 paper's Figure 1M.

That figure plots one averaged trajectory per group rather than a bundle of individual traces,
and hangs a vertical error bar off every sampled point, so the reader sees both the mean
waveform and how tightly the cells agree at each moment of it. The groups are labelled in
their own colour beside the plot instead of in a legend box, and a small inset carries the
voltage traces with a scale bar.

How the averaging works, since a phase plot is a parametric curve and cannot simply be
averaged along either axis. Every capture is already aligned in time on its own threshold, and
the baselined files are already expressed as Vm - Vth, so sample k of every trace refers to the
same moment relative to that cell's own spike. The mean trajectory is therefore the mean
membrane potential at sample k plotted against the mean dV/dt at sample k, and the error bar is
the standard error of dV/dt across cells at that same sample. Averaging within voltage bins
instead would fail, because the rising and falling limbs pass through the same voltage twice.

Colours are the manuscript's own: grey for wild-type, teal for Pten;Raptor dKO, the same values
the Figure 2 panels use.

Type is sized for the panel as it will sit on the page, not for the file viewed alone, so the
labels look oversized at full size and correct once the panel is placed. Everything that was
adjusted by hand in the mocked-up panel - the axis wording, the tick positions, the two-line
genotype label, the size and placement of the inset - is a named constant in the block below.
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

WIN, POLY = 11, 3
PRE_MS = 2.0
N_HAIRS = 260             # error bars, spaced evenly along the trajectory rather than evenly
                          # in time. One hair per acquired sample gives a comb that is sparse
                          # on the upstroke and crowded on the downstroke, because the spike
                          # crosses 80 mV in about 0.4 ms and then takes several milliseconds
                          # to come back: at 200 kHz that is roughly eighty samples for the
                          # whole rising limb against several hundred for the fall. Spacing by
                          # arc length instead puts the same number of bars on every part of
                          # the loop, which is what makes the reference figure's comb read as
                          # uniformly dense. Interpolating between samples is legitimate here
                          # because the signal is band-limited at 30 kHz and so is fully
                          # determined by the 200 kHz samples; no bar asserts more than the
                          # recording contains.
CAPSIZE = 1.4

# ---------------------------------------------------------------- panel appearance
XLABEL = "Membrane Voltage (mV)"
YLABEL = "dV/dt (mV/ms)"   # mV/ms, not V/s: the scale action potentials are read in.
XLIM, YLIM = (-14.0, 86.0), (-155.0, 810.0)
XTICKS = [0, 40, 80]
YTICKS = [0, 200, 400, 600, 800]
# YLIM must clear the top of the upstroke error bar, not just the mean: the dKO peaks at
# 741 +- 42 mV/ms, so the comb reaches 783. The 610 this panel inherited from the 80 kHz
# dataset, where the peaks were 467 and 556, cut the whole top of the teal loop off.
# Ticks go in 200s rather than 100s because nine bold labels crowd the axis.

FS_LABEL, FS_TICK, FS_LEG, FS_SCALE = 27, 24, 22, 13.5
LW_SPINE, LW_TRACE, LW_HAIR, LW_INSET, LW_SCALE = 2.8, 2.0, 0.9, 2.6, 2.5

AXES_RECT = [0.205, 0.175, 0.780, 0.795]
LEG_X, LEG_Y, LEG_LINE = 0.03, 0.980, 0.082     # LEG_LINE is one line of the label

INSET_RECT = [0.359, 0.052, 0.326, 0.506]
# The inset sits in the hole of the loop, which is fixed in data coordinates, so widening
# YLIM compresses that hole on the page and the box has to follow it down and in. This is
# the largest box of the original proportions that fits inside both mean trajectories with
# a clear gap from the error-bar comb, found by searching placements against the two loops
# rather than by eye: 1.68 x 2.38 in against 1.85 x 2.63 before. Shrinking both sides by
# the same factor is what keeps the spike from being squashed.
INSET_XLIM = (-1.4, 7.3)   # 8.7 ms across the box, so the spike draws at 75% of the width it
INSET_YLIM = (-26.0, 98.0) # would have if the box were filled by the 6.5 ms of capture
SCALE_XY = (4.6, 36.0)     # scale-bar corner, in the inset's own ms / mV
SCALE_MS, SCALE_MV = 1.0, 20.0

GROUPS = [("Uninfected", "Uninfected", "Wild-type", "#808080", "#5C5C5C"),
          ("dKO", "Pten Raptor dKO", "Pten;Raptor dKO", "#128D8D", "#0A5F5F")]
# one entry per printed line, with a flag for the italic gene names. Written as separate text
# runs rather than as one mathtext string, because mathtext treats ";" as punctuation and pads
# it on both sides, which renders the genotype as "Pten ; Raptor".
LEGEND = {"Uninfected": [("Wild-type (%d)", False)],
          "dKO": [("Pten;Raptor", True), ("dKO (%d)", False)]}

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


data = {}
for key, tag, label, fill, edge in GROUPS:
    ser, cols = read_axgx(OUT / ("AP captures baselined - %s.axgx" % tag))
    fs = 1.0 / ser[1]
    v = np.vstack([c * 1e3 for c in cols])                 # mV, already Vm - Vth
    d = np.vstack([savgol_filter(x, WIN, POLY, deriv=1, delta=1e3 / fs) for x in v])
    data[key] = dict(v=v, d=d, fs=fs, n=len(cols), label=label, fill=fill, edge=edge)
    print("%-16s %2d cells, %d samples at %.0f kHz" % (label, len(cols), v.shape[1],
                                                       fs / 1e3))

fig = plt.figure(figsize=(6.6, 5.9))
ax = fig.add_axes(AXES_RECT)

# the axis ranges the arc length is measured in, so "evenly spaced" means evenly spaced
# on the page rather than in the units of either axis
XR = max(np.ptp(data[k]["v"].mean(0)) for k in data)
YR = max(np.ptp(data[k]["d"].mean(0)) for k in data)

for key, tag, label, fill, edge in GROUPS:
    g = data[key]
    mv, md = g["v"].mean(0), g["d"].mean(0)
    se = g["d"].std(0, ddof=1) / np.sqrt(g["n"])
    # cumulative distance along the mean trajectory, in normalised display units
    step = np.hypot(np.diff(mv) / XR, np.diff(md) / YR)
    arc = np.concatenate([[0.0], np.cumsum(step)])
    at = np.linspace(0, arc[-1], N_HAIRS)
    hv = np.interp(at, arc, mv)
    hd = np.interp(at, arc, md)
    hs = np.interp(at, arc, se)
    ax.errorbar(hv, hd, yerr=hs, fmt="none", ecolor=fill, elinewidth=LW_HAIR,
                capsize=CAPSIZE, capthick=LW_HAIR, alpha=0.9, zorder=2)
    ax.plot(mv, md, "-", color=edge, lw=LW_TRACE, zorder=3)

ax.axhline(0, color="#CCCCCC", lw=1.2, zorder=1)
ax.set_xlim(*XLIM)
ax.set_ylim(*YLIM)
ax.set_xticks(XTICKS)
ax.set_yticks(YTICKS)
ax.set_xlabel(XLABEL, fontsize=FS_LABEL, fontweight="bold", labelpad=8)
ax.set_ylabel(YLABEL, fontsize=FS_LABEL, fontweight="bold", labelpad=6)
ax.tick_params(labelsize=FS_TICK, width=LW_SPINE, length=9, pad=6)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_linewidth(LW_SPINE)
for lb in ax.get_xticklabels() + ax.get_yticklabels():
    lb.set_fontweight("bold")

# group labels in their own colour, as the paper does, instead of a legend box. The genotype
# runs onto a second line so the block stays clear of the rising limb.
y = LEG_Y
for key, tag, label, fill, edge in GROUPS:
    g = data[key]
    for line, italic in LEGEND[key]:
        ax.text(LEG_X, y, line % g["n"] if "%d" in line else line, transform=ax.transAxes,
                fontsize=FS_LEG, fontweight="bold", color=fill, va="top",
                style="italic" if italic else "normal")
        y -= LEG_LINE

# Inset: the mean voltage waveform of each group, with a scale bar. It sits inside the loop,
# which on a phase plot is the one region the trajectory can never cross, so nothing is
# obscured. The time axis is wider than the drawn trace, which compresses the spike
# horizontally without touching the scale bar's meaning.
ins = ax.inset_axes(INSET_RECT)
for key, tag, label, fill, edge in GROUPS:
    g = data[key]
    t = (np.arange(g["v"].shape[1]) / g["fs"] - PRE_MS * 1e-3) * 1e3
    ins.plot(t, g["v"].mean(0), color=edge, lw=LW_INSET, solid_capstyle="round")
ins.set_xlim(*INSET_XLIM)
ins.set_ylim(*INSET_YLIM)
ins.axis("off")
x0, y0 = SCALE_XY
ins.plot([x0, x0 + SCALE_MS], [y0, y0], color="black", lw=LW_SCALE, solid_capstyle="butt")
ins.plot([x0, x0], [y0, y0 + SCALE_MV], color="black", lw=LW_SCALE, solid_capstyle="butt")
ins.text(x0 + SCALE_MS * 0.5, y0 - 4.5, "%gms" % SCALE_MS, ha="center", va="top",
         fontsize=FS_SCALE, fontweight="bold")
ins.text(x0 - 0.42, y0 + SCALE_MV * 0.5, "%gmV" % SCALE_MV, ha="right", va="center",
         fontsize=FS_SCALE, fontweight="bold", rotation=90)

for ext in ("png", "pdf"):
    fig.savefig(OUT / ("Phase plot mean SEM.%s" % ext), dpi=500, facecolor="white")
print("\nwrote 'Phase plot mean SEM.png/.pdf'")

# the numbers behind the peaks, for the legend
for key, tag, label, fill, edge in GROUPS:
    g = data[key]
    mv, md = g["v"].mean(0), g["d"].mean(0)
    se = g["d"].std(0, ddof=1) / np.sqrt(g["n"])
    i_up, i_dn = int(np.argmax(md)), int(np.argmin(md))
    print("   %-16s peak dV/dt %6.1f +- %4.1f at %+5.1f mV;  trough %6.1f +- %4.1f at %+5.1f mV"
          % (label, md[i_up], se[i_up], mv[i_up], md[i_dn], se[i_dn], mv[i_dn]))
    print("   %-16s v spans %+6.1f to %+6.1f mV,  dV/dt spans %6.1f to %6.1f"
          % ("", mv.min(), mv.max(), md.min(), md.max()))
