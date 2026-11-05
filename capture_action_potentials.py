"""Capture the first action potential of the first current step that fires at least four.

For each cell every current-clamp step is examined in order of injected current. The first
step whose spike count reaches four is taken, and the first action potential of that step
is captured. This is a different anchor from rheobase: rheobase asks the smallest current that fires at
all, this asks the smallest current that fires a train. See README.md for why.

t = 0 is the spike's own threshold, defined as the first sample of its contiguous rise at which dV/dt
reaches 20 mV/ms, and the window runs 2 ms before threshold to 4.5 ms after.

Two versions of each genotype are written from the same captures. The absolute file keeps
the real membrane potential; the baselined file is baselined to threshold, so every trace
sits at exactly 0 mV at t = 0. Baselining to threshold rather than to a pre-spike window
matters here because the first spike of a four-spike step often sits on a depolarised
ramp, so a pre-window mean would carry the ramp into the baseline.

Only drug-free runs are read. Every cell here was recorded in a session where a drug was
later washed on, and the run that counts is the one before any of it reached the cell: the
t = 0 run of the paired drug analysis, or an earlier rheobase run where the cell has one.
data/drug_free_runs.csv lists those runs per cell, built from each drug folder's own
catalogue and notebook transcription with three tests applied at once - series position at
or before t = 0, rig clock at or before the t = 0 run, and a run number strictly below the
run the notebook marks '(drug on)'. The last test is the one that bites: two cells have
'(drug on)' written against the very run the paired analysis calls t = 0, and for those the
run before it is listed. No AxoGraph capture file is consulted; the spike is found, aligned
and windowed here from the raw recording. Where a cell has more than one drug-free rheobase
run they are pooled and ordered by injected current, as repeats of the same cell.

Cells are restricted to a series resistance below 35 MOhm, read from
data/cell_properties_and_exclusions.csv. Peak dV/dt falls with Rs in the control group (about -7 mV/ms per MOhm), so trimming
the high-Rs tail removes the cells where the electrode contributes most to the measured
rate of rise.

Quality gates are the published ones for upstroke samples, implausible peak/amplitude and
minimum peak dV/dt. The published 6 ms next-spike rule is replaced by one tied to the window actually used: a
spike is dropped if the next one arrives inside the POST_MS window, so that no captured
trace contains part of a second spike. The script prints every cell that rule removes,
with the interval, so the criterion can be checked against the distribution each time
the set changes.
"""
import csv
import json
import re
import struct
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import neo.rawio.baserawio as brio
brio.BaseRawIO._check_stream_signal_channel_characteristics = lambda self: None
from neo.rawio import AxographRawIO
from scipy.signal import find_peaks, savgol_filter

ROOT = Path(__file__).parent
RAW = ROOT / "raw recordings"
EXCL = ROOT / "data" / "cell_properties_and_exclusions.csv"
OUT = ROOT / "analysis"
COMPANION = ROOT / "data" / "drug_free_runs.csv"

PRE_MS, POST_MS = 2.0, 4.5
DVDT_THRESH = 20.0
MIN_SPIKES = 4
MAX_RS = 35.0
MIN_UPSTROKE, MIN_PEAK_DVDT = 6, 150.0
MAX_PEAK_MV, MAX_AMP_MV = 60.0, 110.0
COLNAME = "Membrane Voltage-1 (V)"
TAG = {"Uninfected": "Uninfected", "dKO": "Pten Raptor dKO"}


def write_axgx(path, npts, start, inc, cols):
    """Column 0 must be a type-9 series column or AxoGraph plots it as data."""
    o = b"axgx" + struct.pack(">l", 6) + struct.pack(">l", 1 + len(cols))
    nb = "Time (s)".encode("utf-16-be")
    o += struct.pack(">lll", npts, 9, len(nb)) + nb + struct.pack(">dd", start, inc)
    nb2 = COLNAME.encode("utf-16-be")
    for d in cols:
        a = np.asarray(d, dtype=">f8")
        o += struct.pack(">lll", len(a), 7, len(nb2)) + nb2 + a.tobytes()
    Path(path).write_bytes(o)


def cc_steps(cell, runs):
    """Current-clamp steps for one cell, restricted to its drug-free runs."""
    out = []
    for p in sorted(RAW.glob(cell[:9] + "*.axgd")):
        m = re.match(r"(\d{6}N\d+\w*?)\s+(\d+)", p.name)
        if not m or m.group(1).upper() != cell.upper():
            continue
        if m.group(2) not in runs:
            continue
        try:
            r = AxographRawIO(filename=str(p))
            r.parse_header()
        except Exception:
            continue
        ch = r.header["signal_channels"][0]
        if str(ch["units"]) != "V":
            continue
        notes = r.raw_annotations["blocks"][0].get("notes", "") or ""
        mm = re.search(r"Pulse #\d+ : Current Command-\d+\s*[\r\n]+(.*?)[\r\n]", notes)
        if not mm:
            continue
        v = [float(x) for x in mm.group(1).strip().split("\t") if x.strip()]
        on_ms, wid_ms, amp0, incr = v[3], v[5], v[11], v[12]
        g, fs = float(ch["gain"]), float(ch["sampling_rate"])
        for s in range(r.segment_count(0)):
            y = r.get_analogsignal_chunk(block_index=0, seg_index=s,
                                         channel_indexes=[0]).astype(float).ravel() * g * 1e3
            out.append(dict(pA=amp0 + s * incr, file=p.name, ep=s + 1, v=y, fs=fs,
                            on=on_ms, wid=wid_ms))
    out.sort(key=lambda d: (d["pA"], d["file"], d["ep"]))
    return out


def spikes_in_step(y, fs, on_ms, wid_ms):
    """Spike peak indices inside the current step."""
    dv = np.gradient(savgol_filter(y, 7, 3)) * fs / 1e3
    lo = int(on_ms * 1e-3 * fs)
    hi = min(len(y), int((on_ms + wid_ms) * 1e-3 * fs))
    cand, _ = find_peaks(y[lo:hi], height=-10.0, distance=int(0.001 * fs))
    aps = [int(c) + lo for c in cand
           if dv[max(0, int(c) + lo - int(0.002 * fs)):int(c) + lo].max() > 100.0]
    return sorted(aps), dv


def threshold_index(dv, a, fs):
    lo = max(0, a - int(0.003 * fs))
    ipk = lo + int(np.argmax(dv[lo:a]))
    j = ipk
    while j > lo and dv[j] > 0:
        j -= 1
    w = np.where(dv[j:ipk + 1] >= DVDT_THRESH)[0]
    return (j + int(w[0]) if len(w) else ipk), ipk


cells = json.load(open(ROOT / "data" / "cells.json"))
props = {r["cell"]: r for r in csv.DictReader(open(EXCL, encoding="utf-8"))}
drug_free_runs = {}
for r in csv.DictReader(open(COMPANION, encoding="utf-8")):
    drug_free_runs[r["cell"]] = [x for x in r["drug_free_runs"].split(",") if x]
excluded = {c for c, r in props.items() if r["exclude"]}

rows, dropped = [], []
traces = {"Uninfected": [], "dKO": []}
based = {"Uninfected": [], "dKO": []}
npts = fs_out = None

for cell in sorted(cells):
    geno = cells[cell]
    if cell in excluded:
        dropped.append((cell, geno, "cell excluded in the published dataset"))
        continue
    rs_txt = props.get(cell, {}).get("Rs", "")
    if not rs_txt:
        dropped.append((cell, geno, "no curated Rs on record"))
        continue
    if float(rs_txt) >= MAX_RS:
        dropped.append((cell, geno, "Rs %.1f MOhm, at or above the %.0f MOhm limit"
                        % (float(rs_txt), MAX_RS)))
        continue
    runs = drug_free_runs.get(cell, [])
    if not runs:
        dropped.append((cell, geno, "no drug-free run on record for this cell"))
        continue
    steps = cc_steps(cell, runs)
    if not steps:
        dropped.append((cell, geno, "drug-free run(s) %s hold no current-clamp series"
                        % ",".join(runs)))
        continue

    hit = None
    for st in steps:
        aps, dv = spikes_in_step(st["v"], st["fs"], st["on"], st["wid"])
        if len(aps) >= MIN_SPIKES:
            hit = (st, aps, dv)
            break
    if hit is None:
        best = max((len(spikes_in_step(s["v"], s["fs"], s["on"], s["wid"])[0])
                    for s in steps), default=0)
        dropped.append((cell, geno, "no step in the drug-free run(s) reached %d spikes "
                        "(most was %d)" % (MIN_SPIKES, best)))
        continue

    st, aps, dv = hit
    v, fs = st["v"], st["fs"]
    if npts is None:
        npts, fs_out = int((PRE_MS + POST_MS) * 1e-3 * fs), fs
    if fs != fs_out:
        dropped.append((cell, geno, "sampling rate %g kHz differs from %g kHz"
                        % (fs / 1e3, fs_out / 1e3)))
        continue

    a = aps[0]
    thr, ipk = threshold_index(dv, a, fs)
    s0, e0 = thr - int(PRE_MS * 1e-3 * fs), thr - int(PRE_MS * 1e-3 * fs) + npts
    if s0 < 0 or e0 > len(v):
        dropped.append((cell, geno, "capture window runs off the sweep"))
        continue
    seg = v[s0:e0]

    upstroke = ipk - thr
    amp = v[a] - v[thr]
    peak_dvdt = float(dv[ipk])
    reason = ""
    if upstroke < MIN_UPSTROKE:
        reason = "upstroke <%d samples (digitisation artefact)" % MIN_UPSTROKE
    elif v[a] > MAX_PEAK_MV or amp > MAX_AMP_MV:
        reason = "implausible peak/amplitude (electrical artefact)"
    elif peak_dvdt < MIN_PEAK_DVDT:
        reason = "peak dV/dt <%.0f mV/ms (incomplete spike)" % MIN_PEAK_DVDT
    if reason:
        dropped.append((cell, geno, reason))
        continue

    nxt = (aps[1] - a) / fs * 1e3
    if nxt < POST_MS:
        dropped.append((cell, geno, "next spike at %.2f ms, inside the %.1f ms capture "
                        "window" % (nxt, POST_MS)))
        continue
    traces[geno].append(seg * 1e-3)                 # absolute, volts
    based[geno].append((seg - v[thr]) * 1e-3)      # 0 mV at threshold
    rows.append(dict(
        cell=cell, genotype=geno, column=len(traces[geno]),
        source_file=st["file"], episode=st["ep"], step_pA=st["pA"],
        drug_free_runs=",".join(runs),
        spikes_in_step=len(aps),
        peak_dvdt=round(peak_dvdt, 1),
        min_dvdt=round(float(dv[a:min(len(v), a + int(0.015 * fs))].min()), 1),
        v_threshold=round(float(v[thr]), 2), v_peak=round(float(v[a]), 2),
        ap_amplitude=round(float(amp), 2),
        Rs=round(float(rs_txt), 3),
        upstroke_samples=int(upstroke),
        thr_to_peak_us=round((a - thr) / fs * 1e6, 1),
        next_isi_ms=round(nxt, 3)))

if fs_out is None:
    raise SystemExit(
        "No action potential was captured, so there is nothing to write." + chr(10) +
        "This step needs the raw AxoGraph recordings; put the .axgd files in" + chr(10) +
        "    %s" % RAW + chr(10) +
        "Everything downstream reads the captures and tables already in analysis/, so" + chr(10) +
        "the figures and statistics reproduce without them.")

for geno in ("Uninfected", "dKO"):
    for label, cols in (("absolute", traces[geno]), ("baselined", based[geno])):
        name = "AP captures %s - %s.axgx" % (label, TAG[geno])
        write_axgx(OUT / name, npts, -PRE_MS * 1e-3, 1.0 / fs_out, cols)
        print("wrote %-46s %3d traces x %d pts" % (name, len(cols), npts))

with open(OUT / "ap_properties.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(sorted(rows, key=lambda r: (r["genotype"], r["cell"])))

print("\n%d cells captured, %d not captured" % (len(rows), len(dropped)))
for geno in ("Uninfected", "dKO"):
    sub = [r for r in rows if r["genotype"] == geno]
    if not sub:
        continue
    d = np.array([r["peak_dvdt"] for r in sub])
    print("   %-16s n=%2d   peak dV/dt %6.1f +- %4.1f SEM   median %6.1f   range %.0f-%.0f"
          % (geno, len(sub), d.mean(), d.std(ddof=1) / np.sqrt(len(d)), np.median(d),
             d.min(), d.max()))
    st = np.array([r["step_pA"] for r in sub])
    ns = np.array([r["spikes_in_step"] for r in sub])
    isi = np.array([r["next_isi_ms"] for r in sub])
    print("   %-16s step %.0f +- %.0f pA, %.1f spikes in that step, "
          "nearest next spike %.1f ms"
          % ("", st.mean(), st.std(ddof=1) / np.sqrt(len(st)), ns.mean(), isi.min()))

if len(rows) > 3:
    from scipy import stats
    u = np.array([r["peak_dvdt"] for r in rows if r["genotype"] == "Uninfected"])
    k = np.array([r["peak_dvdt"] for r in rows if r["genotype"] == "dKO"])
    t, p = stats.ttest_ind(u, k, equal_var=False)
    mw = stats.mannwhitneyu(u, k, alternative="two-sided")
    print("\n   peak dV/dt, dKO vs uninfected: %+.1f%%   Welch t = %.2f, p = %.4g"
          "   Mann-Whitney p = %.4g"
          % (100 * (k.mean() - u.mean()) / u.mean(), t, p, mw.pvalue))

if dropped:
    print("\nnot captured:")
    for c, g, why in sorted(dropped, key=lambda x: (x[2], x[0])):
        print("   %-16s %-11s %s" % (c, g, why))
