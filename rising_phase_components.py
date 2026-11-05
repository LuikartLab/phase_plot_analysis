"""Resolve the AIS and somatic components of the rising phase, with a corrected landmark rule.

The published definition puts the AIS component at the trough of d2V/dt2 occurring during
the rising phase before the somatic peak. The earlier implementation took the single most
negative sample of d2V/dt2 across the window and accepted it only if it was interior. On
these recordings that most-negative sample usually sits at the window's start, where the
trace is still coming off its pre-spike trajectory, so a genuine trough further along was
never examined and the trace was reported as having no saddle.

Here a trough means what it says: an interior local minimum of d2V/dt2. Because d2V/dt2 is
a second derivative over 14 to 20 samples, an unguarded local-minimum search would also
find noise, so each candidate must clear a prominence threshold set from that trace's own
noise. The noise is measured as the standard deviation of d2V/dt2 over the first
millisecond of the capture, which is a quiet stretch two milliseconds ahead of threshold,
and a trough must stand PROM_SD standard deviations clear of the shallower of its two
flanking maxima.

Where more than one trough qualifies, the one with the largest dV/dt is used, and it counts
only if that dV/dt reaches MIN_RATIO of the somatic peak. Selecting on depth instead, as an
earlier version did, mislocates the landmark: d2V/dt2 grows in absolute magnitude through the
upstroke, so the most negative sample is biased towards the earliest candidate. On these
200 kHz recordings that put the landmark on a ripple at the foot of the spike in eight
neurons, which reported an AIS component of 11 to 41 mV/ms, 1 to 6 per cent of the somatic
peak, against 16 to 63 per cent for every other neuron. Those traces rise monophasically and
have no shoulder to find. Selecting on dV/dt fixes the mislocation and the ratio floor takes
over the job of rejecting spurious troughs, which is what lets the prominence bar come down
from three standard deviations to two.

The somatic component is unchanged: the maximum of the first derivative.
"""
import csv
import struct
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
from scipy.signal import find_peaks, savgol_filter

ROOT = Path(__file__).parent
OUT = ROOT / "analysis"
PROPS = Path(__file__).parent / "data" / "cell_properties_and_exclusions.csv"

WIN, POLY, THRESH_VS = 11, 3, 15.0
PROM_SD = 2.0            # a trough must clear this many noise SDs to count
MIN_RATIO = 0.15         # and its dV/dt must reach this fraction of the somatic peak
NOISE_MS = 1.0           # length of the quiet pre-spike stretch used to measure noise
PRE_MS = 2.0             # the capture starts this far before threshold
TAG = {"Uninfected": "Uninfected", "dKO": "Pten Raptor dKO"}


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


def components(v_mV, fs):
    """AIS and somatic components of one threshold-aligned action potential."""
    dt = 1e3 / fs
    d1 = savgol_filter(v_mV, WIN, POLY, deriv=1, delta=dt)
    d2 = savgol_filter(v_mV, WIN, POLY, deriv=2, delta=dt)
    a = int(np.argmax(v_mV))
    if a < WIN:
        return dict(status="trace too short before the peak")

    som = int(np.argmax(d1[:a]))
    j = som
    while j > 0 and d1[j] > 0:
        j -= 1
    w = np.where(d1[j:som + 1] >= THRESH_VS)[0]
    thr = j + int(w[0]) if len(w) else som

    noise = float(np.std(d2[:int(NOISE_MS * 1e-3 * fs)]))
    out = dict(somatic=float(d1[som]), n_upstroke=int(som - thr),
               noise_d2=noise, v_threshold=float(v_mV[thr]),
               upstroke_us=(som - thr) / fs * 1e6)

    if som - thr < 3:
        out["status"] = "upstroke under 3 samples"
        return out

    seg = d2[thr:som]
    # interior local minima of d2, i.e. peaks of -d2, that stand clear of the noise
    idx, props = find_peaks(-seg, prominence=PROM_SD * noise)
    cand = [(int(k), float(p)) for k, p in zip(idx, props["prominences"])
            if 0 < int(k) < len(seg) - 1]
    if not cand:
        # was there any interior local minimum at all, prominence aside?
        bare = [i for i in range(1, len(seg) - 1)
                if seg[i] < seg[i - 1] and seg[i] <= seg[i + 1]]
        out["status"] = ("trough present but under the noise threshold" if bare
                         else "no interior trough in d2V/dt2 (monophasic rise)")
        out["n_bare_troughs"] = len(bare)
        return out

    # a shoulder on the rise, not the foot of the spike
    k, prom = max(cand, key=lambda c: d1[thr + c[0]])
    if d1[thr + k] < MIN_RATIO * d1[som]:
        out["status"] = "no trough reaching %.2f of the somatic peak (monophasic rise)" % MIN_RATIO
        out["n_bare_troughs"] = len(cand)
        return out

    out.update(status="resolved", ais=float(d1[thr + k]),
               ratio=float(d1[thr + k] / d1[som]),
               prominence=prom,
               separation_us=(som - (thr + k)) / fs * 1e6,
               n_troughs=len(cand))
    return out


rows = {r["cell"]: r for r in csv.DictReader(open(OUT / "ap_properties.csv",
                                                  encoding="utf-8"))}
props = {r["cell"]: r for r in csv.DictReader(open(PROPS, encoding="utf-8"))}

out_rows = []
for geno in ("Uninfected", "dKO"):
    ser, cols = read_axgx(OUT / ("AP captures absolute - %s.axgx" % TAG[geno]))
    fs = 1.0 / ser[1]
    sub = sorted([r for r in rows.values() if r["genotype"] == geno],
                 key=lambda r: int(r["column"]))
    for r, v in zip(sub, cols):
        c = components(v * 1e3, fs)
        p = props[r["cell"]]
        out_rows.append(dict(
            cell=r["cell"], genotype=geno, source_file=r["source_file"],
            episode=r["episode"], status=c["status"],
            ais=round(c.get("ais", np.nan), 1) if c.get("ais") == c.get("ais") else None,
            somatic=round(c.get("somatic", np.nan), 1),
            ais_ratio=round(c["ratio"], 4) if "ratio" in c else None,
            separation_us=round(c["separation_us"], 1) if "separation_us" in c else None,
            n_upstroke=c.get("n_upstroke"), upstroke_us=round(c.get("upstroke_us", 0), 1),
            noise_d2=round(c.get("noise_d2", np.nan), 2),
            peak_dvdt=float(r["peak_dvdt"]), ap_amplitude=float(r["ap_amplitude"]),
            Rs=float(r["Rs"]), Rm=float(p["Rm"]) if p["Rm"] else None,
            Cm=float(p["Cm"]) if p["Cm"] else None))

with open(OUT / "rising_phase_components.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
    w.writeheader()
    w.writerows(out_rows)

print("landmark rule: interior trough in d2V/dt2 clearing %.0f x noise SD with the largest dV/dt, "
      "accepted at >= %.2f of the somatic peak\n" % (PROM_SD, MIN_RATIO))
for geno in ("Uninfected", "dKO"):
    sub = [r for r in out_rows if r["genotype"] == geno]
    ok = [r for r in sub if r["status"] == "resolved"]
    print("%-12s %2d of %2d resolved (%.0f%%)" % (geno, len(ok), len(sub),
                                                  100 * len(ok) / len(sub)))
    import collections
    for s, n in collections.Counter(r["status"] for r in sub if r["status"] != "resolved").most_common():
        print("      %-52s %2d" % (s, n))
    if ok:
        print("      AIS %.1f, somatic %.1f, ratio %.3f, separation %.0f us"
              % (np.mean([r["ais"] for r in ok]), np.mean([r["somatic"] for r in ok]),
                 np.mean([r["ais_ratio"] for r in ok]),
                 np.mean([r["separation_us"] for r in ok])))

print("\nwrote 'rising_phase_components.csv'")
