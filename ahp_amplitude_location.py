"""fAHP amplitude against fAHP location for the Figure 2 action potentials, wild-type and dKO.

One spike per neuron, the one capture_action_potentials.py captures: the first action potential
of the first step that fires at least four. The captures end 4.5 ms after threshold and a late
trough needs more of the sweep, so each spike is found again in its raw recording and checked
against 'analysis/ap_properties.csv' (threshold, amplitude, peak dV/dt, spikes in the step and
the step current) before anything is measured.

The fAHP trough is the first point after the peak at which the smoothed dV/dt turns from falling
to rising. The first such point, not the lowest: in dKO cells, with the fAHP reduced, the lowest
point after the spike is usually a slow trough 13 to 15 ms later that belongs to the medium AHP,
and measuring it would understate the genotype difference. ap_shape_classic.py made the same
choice for the same reason. Panel b shows what the lowest point would have given.

A first trough more than 3 ms after threshold is not accepted as an fAHP. That spike is taken to
have no discernible fast AHP, and its fAHP is read instead at the typical location: the median
time of the discernible troughs in its own genotype. This formalises reading a point near the
average wild-type location by eye. The median is genotype-specific because the dKO fAHP comes
later, so a dKO spike read at the wild-type time would be read on the falling limb of a slower
spike; the value the pooled median would give is printed as well.

Location is time from threshold, the reference of the amplitude and time 0 of the captures.
Genotypes are compared with Welch's t test, one spike per neuron.
"""
import csv
import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import find_peaks, savgol_filter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.lines import Line2D
import neo.rawio.baserawio as brio
brio.BaseRawIO._check_stream_signal_channel_characteristics = lambda self: None
from neo.rawio import AxographRawIO

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).parent
OUT = ROOT / "analysis"
RAW_DIRS = [ROOT / "raw recordings",
            ROOT.parent / "Claude Generated Phase Plots" / "raw recordings"]
DVDT_THRESH = 20.0
DISCERNIBLE_MS = 3.0     # a first trough later than this after threshold is not an fAHP
SEARCH_MS = 15.0         # trough search after the peak, as in the other fAHP measures
GENOS = ("Uninfected", "dKO")
FILL = {"Uninfected": "#808080", "dKO": "#128D8D"}
EDGE = {"Uninfected": "#4D4D4D", "dKO": "#0A5F5F"}
NAME = {"Uninfected": "wild-type", "dKO": "dKO"}
FS_AX, FS_TICK, FS_TXT = 10.0, 9.0, 8.2

rcParams["font.family"] = "sans-serif"
rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
rcParams["pdf.fonttype"] = 42
rcParams["ps.fonttype"] = 42


def raw_path(name):
    for d in RAW_DIRS:
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(name)


def read(row):
    """The captured spike's sweep, in mV, with the step parameters from the pulse notes."""
    r = AxographRawIO(filename=str(raw_path(row["source_file"])))
    r.parse_header()
    ch = r.header["signal_channels"][0]
    g, fs = float(ch["gain"]), float(ch["sampling_rate"])
    notes = r.raw_annotations["blocks"][0].get("notes", "") or ""
    mm = re.search(r"Pulse #\d+ : Current Command-\d+\s*[\r\n]+(.*?)[\r\n]", notes)
    p = [float(x) for x in mm.group(1).strip().split("\t") if x.strip()]
    y = r.get_analogsignal_chunk(block_index=0, seg_index=int(row["episode"]) - 1,
                                 channel_indexes=[0]).astype(float).ravel() * g * 1e3
    return y, fs, p[3], p[5], p[11], p[12]


def first_spike(y, fs, on, wid):
    """capture_action_potentials.py's spike detection and threshold, for the first spike."""
    dv = np.gradient(savgol_filter(y, 7, 3)) * fs / 1e3
    lo, hi = int(on * 1e-3 * fs), min(len(y), int((on + wid) * 1e-3 * fs))
    cand, _ = find_peaks(y[lo:hi], height=-10.0, distance=int(0.001 * fs))
    aps = sorted(int(c) + lo for c in cand
                 if dv[max(0, int(c) + lo - int(0.002 * fs)):int(c) + lo].max() > 100.0)
    a = aps[0]
    l3 = max(0, a - int(0.003 * fs))
    ipk = l3 + int(np.argmax(dv[l3:a]))
    j = ipk
    while j > l3 and dv[j] > 0:
        j -= 1
    w = np.where(dv[j:ipk + 1] >= DVDT_THRESH)[0]
    return dv, aps, a, (j + int(w[0]) if len(w) else ipk), ipk


# ---------------------------------------------------------------- find and check every spike
rows = list(csv.DictReader(open(OUT / "ap_properties.csv", encoding="utf-8")))
spk, bad = [], []
for row in rows:
    y, fs, on, wid, amp0, incr = read(row)
    dv, aps, a, thr, ipk = first_spike(y, fs, on, wid)
    same = [round(float(y[thr]), 2) == float(row["v_threshold"]),
            round(float(y[a] - y[thr]), 2) == float(row["ap_amplitude"]),
            round(float(dv[ipk]), 1) == float(row["peak_dvdt"]),
            len(aps) == int(row["spikes_in_step"]),
            abs(amp0 + (int(row["episode"]) - 1) * incr - float(row["step_pA"])) < 0.5]
    if not all(same):
        bad.append((row["cell"], same))
        continue
    h = min(len(y), a + int(SEARCH_MS * 1e-3 * fs))
    zc = np.where(np.diff(np.sign(dv[a:h])) > 0)[0]
    e = min(h, aps[1]) if len(aps) > 1 else h
    spk.append(dict(row=row, y=y, fs=fs, thr=thr, a=a,
                    turn=(a + int(zc[0]) if len(zc) else None),
                    low=a + int(np.argmin(y[a:e]))))
if bad:
    print("spikes that do not reproduce 'analysis/ap_properties.csv'; nothing measured:")
    for c, s in bad:
        print("   %s  threshold/amplitude/peak dV/dt/spike count/step current: %s" % (c, s))
    sys.exit(1)
print("check passed: all %d spikes reproduce 'analysis/ap_properties.csv'" % len(spk))


def at(s, i):
    return (i - s["thr"]) / s["fs"] * 1e3, float(s["y"][i] - s["y"][s["thr"]])


for s in spk:
    s["turn_ms"], s["turn_mV"] = at(s, s["turn"]) if s["turn"] is not None else (np.nan, np.nan)
    s["ok"] = bool(np.isfinite(s["turn_ms"]) and s["turn_ms"] <= DISCERNIBLE_MS)
ref = {g: float(np.median([s["turn_ms"] for s in spk if s["row"]["genotype"] == g and s["ok"]]))
       for g in GENOS}
pooled = float(np.median([s["turn_ms"] for s in spk if s["ok"]]))

out = []
for s in spk:
    g = s["row"]["genotype"]
    if s["ok"]:
        loc, amp, how = s["turn_ms"], s["turn_mV"], "trough"
    else:
        loc, amp = at(s, s["thr"] + int(round(ref[g] * 1e-3 * s["fs"])))
        how = "no trough by %.0f ms: read at the %s median, %.3f ms" % (DISCERNIBLE_MS, NAME[g],
                                                                        ref[g])
        pl = at(s, s["thr"] + int(round(pooled * 1e-3 * s["fs"])))
        print("   %s (%s): first trough %.3f ms, %+.2f mV -> read at %.3f ms, %+.2f mV "
              "(at the pooled median %.3f ms it would be %+.2f mV)"
              % (s["row"]["cell"], g, s["turn_ms"], s["turn_mV"], loc, amp, pooled, pl[1]))
    lo_ms, lo_mV = at(s, s["low"])
    out.append(dict(cell=s["row"]["cell"], genotype=g, source_file=s["row"]["source_file"],
                    episode=int(s["row"]["episode"]), step_pA=float(s["row"]["step_pA"]),
                    first_trough_ms=round(s["turn_ms"], 4), first_trough_mV=round(s["turn_mV"], 4),
                    discernible_fahp=("yes" if s["ok"] else "no"),
                    fahp_location_ms=round(loc, 4), fahp_mV=round(amp, 4), measured_at=how,
                    lowest_point_ms=round(lo_ms, 4), lowest_point_mV=round(lo_mV, 4),
                    next_spike_ms=float(s["row"]["next_isi_ms"])))
df = pd.DataFrame(out)
df.to_csv(OUT / "ahp_amplitude_location.csv", index=False)

print("\nmedian location of discernible troughs: wild-type %.3f ms, dKO %.3f ms, pooled %.3f ms"
      % (ref["Uninfected"], ref["dKO"], pooled))
res = {}
print("%-34s%18s%18s%12s" % ("", "wild-type", "dKO", "Welch p"))
for key, lab in (("fahp_mV", "fAHP amplitude, mV"), ("fahp_location_ms", "fAHP location, ms"),
                 ("first_trough_mV", "  first trough, no 3 ms rule, mV"),
                 ("first_trough_ms", "  first trough, no 3 ms rule, ms"),
                 ("lowest_point_mV", "lowest point within 15 ms, mV"),
                 ("lowest_point_ms", "lowest point within 15 ms, ms")):
    w, d = df[df.genotype == "Uninfected"][key], df[df.genotype == "dKO"][key]
    p = stats.ttest_ind(w, d, equal_var=False).pvalue
    res[key] = p
    print("%-34s%9.3f +- %-6.3f%9.3f +- %-6.3f%12.3g" % (lab, w.mean(), w.sem(), d.mean(),
                                                         d.sem(), p))
print("no discernible fAHP by %.0f ms: wild-type %d of %d, dKO %d of %d"
      % (DISCERNIBLE_MS, *[x for g in GENOS for x in ((df[(df.genotype == g) &
                                                            (df.discernible_fahp == "no")]).shape[0],
                                                           (df.genotype == g).sum())]))


# ---------------------------------------------------------------- figure
def p_text(p):
    return "p < 0.001" if p < 0.001 else "p = %.3f" % p


fig = plt.figure(figsize=(7.1, 3.8))
gs = fig.add_gridspec(1, 2, left=0.09, right=0.985, top=0.83, bottom=0.25, wspace=0.08)
ax, bx = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
ys = np.concatenate([df.fahp_mV, df.first_trough_mV, df.lowest_point_mV])
ylim = (ys.min() - 2.0, ys.max() + 6.0)
for g in GENOS:
    s = df[df.genotype == g]
    ok, moved = s[s.discernible_fahp == "yes"], s[s.discernible_fahp == "no"]
    ax.scatter(ok.fahp_location_ms, ok.fahp_mV, s=34, facecolor=FILL[g], edgecolor=EDGE[g],
               linewidth=0.8, alpha=0.85, zorder=3)
    for _, m in moved.iterrows():
        ax.plot([m.first_trough_ms, m.fahp_location_ms], [m.first_trough_mV, m.fahp_mV], "--",
                color=EDGE[g], lw=0.9, zorder=2)
        ax.scatter(m.first_trough_ms, m.first_trough_mV, s=34, facecolor="white",
                   edgecolor=EDGE[g], linewidth=1.1, zorder=3)
        ax.scatter(m.fahp_location_ms, m.fahp_mV, s=40, marker="s", facecolor=FILL[g],
                   edgecolor=EDGE[g], linewidth=1.0, zorder=4)
    bx.scatter(s.lowest_point_ms, s.lowest_point_mV, s=34, facecolor=FILL[g], edgecolor=EDGE[g],
               linewidth=0.8, alpha=0.85, zorder=3)
    for a_, xk, yk in ((ax, "fahp_location_ms", "fahp_mV"), (bx, "lowest_point_ms",
                                                            "lowest_point_mV")):
        a_.errorbar(s[xk].mean(), s[yk].mean(), xerr=s[xk].sem(), yerr=s[yk].sem(), fmt="D",
                    ms=8, mfc=FILL[g], mec="black", mew=1.4, ecolor="black", elinewidth=1.2,
                    capsize=2.5, zorder=6)
ax.axvline(DISCERNIBLE_MS, color="#AAAAAA", lw=0.9, ls=":", zorder=0)
ax.text(DISCERNIBLE_MS + 0.03, ylim[0] + 0.6, "3 ms", fontsize=FS_TXT - 0.5, color="#777777",
        ha="left", va="bottom")
ax.text(0.03, 0.97, "amplitude %s\nlocation %s" % (p_text(res["fahp_mV"]),
                                                  p_text(res["fahp_location_ms"])),
        transform=ax.transAxes, ha="left", va="top", fontsize=FS_TXT, linespacing=1.35)
xs = np.concatenate([df.fahp_location_ms, df.first_trough_ms])
ax.set_xlim(min(1.0, xs.min() - 0.2), max(3.6, xs.max() + 0.25))
bx.set_xlim(0, SEARCH_MS + 2.0)
bx.set_xticks([0, 5, 10, 15])
ax.set_title("fAHP: first trough, or typical location\nif no trough by 3 ms (as measured)",
             fontsize=FS_AX - 0.5, fontweight="bold")
bx.set_title("Lowest point after the spike\n(not used: the medium AHP in the dKO)",
             fontsize=FS_AX - 0.5, fontweight="bold")
for a_, xl in ((ax, "fAHP location (ms after threshold)"),
               (bx, "Time of lowest point (ms after threshold)")):
    a_.set_ylim(*ylim)
    a_.axhline(0, color="#DDDDDD", lw=0.8, zorder=0)
    for sp_ in ("top", "right"):
        a_.spines[sp_].set_visible(False)
    for sp_ in ("left", "bottom"):
        a_.spines[sp_].set_linewidth(1.4)
    a_.tick_params(labelsize=FS_TICK, width=1.2, length=4)
    a_.set_xlabel(xl, fontsize=FS_AX, fontweight="bold")
ax.set_ylabel("mV from threshold", fontsize=FS_AX, fontweight="bold")
bx.set_yticklabels([])
fig.text(0.012, 0.975, "a", fontsize=13, fontweight="bold", va="top")
fig.text(0.51, 0.975, "b", fontsize=13, fontweight="bold", va="top")

n = {g: int((df.genotype == g).sum()) for g in GENOS}
handles = [Line2D([], [], ls="none", marker="o", ms=6, mfc=FILL["Uninfected"],
                  mec=EDGE["Uninfected"]),
           Line2D([], [], ls="none", marker="o", ms=6, mfc=FILL["dKO"], mec=EDGE["dKO"]),
           Line2D([], [], ls="--", marker="s", ms=6, color=EDGE["dKO"], mfc=FILL["dKO"],
                  mec=EDGE["dKO"], lw=0.9),
           Line2D([], [], ls="none", marker="D", ms=6.5, mfc="white", mec="black", mew=1.4)]
fig.legend(handles, ["Wild-type (%d)" % n["Uninfected"], "Pten;Raptor dKO (%d)" % n["dKO"],
                     "first trough after 3 ms, moved to typical location", "Mean ± SEM"],
           loc="lower center", ncol=4, fontsize=FS_TXT - 0.4, frameon=False,
           bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.0)
for ext in ("png", "pdf"):
    fig.savefig(OUT / ("AHP amplitude vs location.%s" % ext), dpi=600, facecolor="white")
print("\nwrote 'analysis/AHP amplitude vs location.png/.pdf' and 'analysis/ahp_amplitude_location.csv'")
