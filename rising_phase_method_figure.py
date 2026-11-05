"""Show where the AIS and somatic components are measured, on one example spike.

The two landmarks are found in different places from where their values are read, which is
the part that is easy to lose:

  the somatic component is the maximum of dV/dt, located and read on the same curve
  the AIS component is LOCATED at the trough of d2V/dt2, but its VALUE is dV/dt there

So the second derivative only says *where* along the rising phase to look; the number that
goes into the figure is always a first derivative. Note in panel 2 that the trough is an
interior local minimum and need not be negative -- here it is a dip to about +200 between
two larger positive peaks. That is why taking the single most negative sample of d2V/dt2
across the window, as the first implementation did, missed it: the most negative sample sits
at the window edge, not at the landmark. Three panels follow that logic left to
right, ending on the phase plot itself.
"""
import csv
import struct
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
from scipy.signal import savgol_filter, find_peaks

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

ROOT = Path(__file__).parent
OUT = ROOT / "analysis"
EXAMPLE = "091126N002AA"           # a wild-type spike with a wide, clean separation. The
                                  # 80 kHz dataset used 121423N001AA, which is not in this
                                  # one; this is the 200 kHz cell with the widest clean
                                  # separation (170 us) at a typical AIS ratio (0.40)
WIN, POLY, THRESH_VS, PROM_SD, NOISE_MS = 11, 3, 15.0, 2.0, 1.0
MIN_RATIO = 0.15                  # as in rising_phase_components.py
TAG = {"Uninfected": "Uninfected", "dKO": "Pten Raptor dKO"}
C_AIS, C_SOM, C_THR = "#1F77B4", "#D62728", "#7F7F7F"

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


rows = list(csv.DictReader(open(OUT / "ap_properties.csv", encoding="utf-8")))
rec = next(r for r in rows if r["cell"] == EXAMPLE)
geno = rec["genotype"]
ser, cols = read_axgx(OUT / ("AP captures baselined - %s.axgx" % TAG[geno]))
v = cols[int(rec["column"]) - 1] * 1e3
fs = 1.0 / ser[1]
t = (ser[0] + np.arange(len(v)) * ser[1]) * 1e3

dt = 1e3 / fs
d1 = savgol_filter(v, WIN, POLY, deriv=1, delta=dt)
d2 = savgol_filter(v, WIN, POLY, deriv=2, delta=dt)

a = int(np.argmax(v))
som = int(np.argmax(d1[:a]))
j = som
while j > 0 and d1[j] > 0:
    j -= 1
w = np.where(d1[j:som + 1] >= THRESH_VS)[0]
thr = j + int(w[0]) if len(w) else som
noise = float(np.std(d2[:int(NOISE_MS * 1e-3 * fs)]))
seg = d2[thr:som]
idx, _ = find_peaks(-seg, prominence=PROM_SD * noise)
# the shoulder, not the foot: largest dV/dt among the candidates, accepted at MIN_RATIO
# of the somatic peak (the rule in rising_phase_components.py)
k = max([int(x) for x in idx if 0 < x < len(seg) - 1], key=lambda i: d1[thr + i])
assert d1[thr + k] >= MIN_RATIO * d1[som], "example cell has no shoulder clearing the ratio floor"
ais = thr + k

print("%s (%s): threshold %.2f mV, AIS %.1f, somatic %.1f mV/ms, separation %.0f us"
      % (EXAMPLE, geno, v[thr], d1[ais], d1[som], (som - ais) / fs * 1e6))

lo, hi = thr - int(0.0004 * fs), a + int(0.0004 * fs)
sl = slice(max(0, lo), hi)

fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.5))

# ---- 1. dV/dt against time: where the two values are read ------------------
ax = axes[0]
ax.plot(t[sl], d1[sl], color="black", lw=1.6)
for i, c, lab in ((ais, C_AIS, "AIS component"), (som, C_SOM, "somatic component")):
    ax.plot(t[i], d1[i], "o", ms=9, color=c, zorder=5)
    ax.axhline(d1[i], color=c, ls="--", lw=1.1, zorder=1)
    ax.annotate("%s\n%.0f mV/ms" % (lab, d1[i]), xy=(t[i], d1[i]),
                xytext=(8, -4 if i == som else 10), textcoords="offset points",
                fontsize=9, color=c, fontweight="bold")
ax.axvline(t[thr], color=C_THR, ls=":", lw=1.2)
ax.text(t[thr], ax.get_ylim()[0], " threshold", fontsize=8.5, color=C_THR, va="bottom")
ax.set_title("1.  dV/dt: the values that are reported", fontsize=10, fontweight="bold")
ax.set_xlabel("time from threshold (ms)", fontsize=9.5)
ax.set_ylabel("dV/dt (mV ms$^{-1}$)", fontsize=9.5)

# ---- 2. d2V/dt2 against time: where the AIS landmark comes from ------------
ax = axes[1]
ax.plot(t[sl], d2[sl], color="black", lw=1.6)
ax.axhline(0, color="#BBBBBB", lw=0.8)
ax.axvline(t[som], color=C_SOM, ls="--", lw=1.2)
ax.text(t[som], ax.get_ylim()[1] * 0.96, " somatic peak\n(max of dV/dt)", fontsize=8.5,
        color=C_SOM, va="top", fontweight="bold")
ax.plot(t[ais], d2[ais], "o", ms=10, color=C_AIS, zorder=6,
        markeredgecolor="white", markeredgewidth=1.2)
ax.annotate("interior trough of d$^2$V/dt$^2$\nmarks the AIS point",
            xy=(t[ais], d2[ais]), xytext=(-14, -78), textcoords="offset points",
            fontsize=9, color=C_AIS, fontweight="bold", ha="center",
            arrowprops=dict(arrowstyle="->", color=C_AIS, lw=1.3))
ax.axvline(t[thr], color=C_THR, ls=":", lw=1.2)
ax.set_title("2.  d$^2$V/dt$^2$: locates the AIS point only", fontsize=10, fontweight="bold")
ax.set_xlabel("time from threshold (ms)", fontsize=9.5)
ax.set_ylabel("d$^2$V/dt$^2$ (mV ms$^{-2}$)", fontsize=9.5)

# ---- 3. the phase plot -----------------------------------------------------
ax = axes[2]
ax.plot(v, d1, color="black", lw=1.6, zorder=3)
for i, c, lab in ((ais, C_AIS, "AIS"), (som, C_SOM, "somatic")):
    ax.axhline(d1[i], color=c, ls="--", lw=1.2, zorder=1)
    ax.plot(v[i], d1[i], "o", ms=11, color=c, zorder=6,
            markeredgecolor="white", markeredgewidth=1.2)
    ax.annotate("%s = %.0f" % (lab, d1[i]), xy=(v[i], d1[i]), xytext=(12, 6),
                textcoords="offset points", fontsize=9.5, color=c, fontweight="bold")
ax.axvline(0, color=C_THR, ls=":", lw=1.2, zorder=1)
ax.text(0, d1.min(), " threshold", fontsize=8.5, color=C_THR, va="bottom")
ax.set_title("3.  the same two points on the phase plot", fontsize=10, fontweight="bold")
ax.set_xlabel("membrane potential from threshold (mV)", fontsize=9.5)
ax.set_ylabel("dV/dt (mV ms$^{-1}$)", fontsize=9.5)

for ax in axes:
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=8.5)

fig.suptitle("Where the AIS and somatic components are measured   "
             "(%s, %s)" % (EXAMPLE, "wild-type" if geno == "Uninfected" else "dKO"),
             fontsize=11.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94))
for ext in ("png", "pdf"):
    fig.savefig(OUT / ("Rising phase method.%s" % ext), dpi=400, facecolor="white")
print("wrote 'Rising phase method.png' and .pdf")
