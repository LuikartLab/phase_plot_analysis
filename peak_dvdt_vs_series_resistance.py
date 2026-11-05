"""Peak dV/dt against series resistance.

Series resistance filters a fast event on its way to the electrode, so a genotype
difference in rate of rise has to be checked against it before it is read as biology. Two
things are tested: whether peak dV/dt tracks Rs within each genotype, and whether the
difference between genotypes survives adjustment for Rs.

Rs is read from data/cell_properties_and_exclusions.csv.
"""
import csv
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy import stats
import statsmodels.api as sm

ROOT = Path(__file__).parent
OUT = ROOT / "analysis"
PROPS = Path(__file__).parent / "data" / "cell_properties_and_exclusions.csv"

PALETTE = {"Uninfected": "#808080", "dKO": "#128D8D"}
EDGE = {"Uninfected": "#4D4D4D", "dKO": "#0A5F5F"}
LABEL = {"Uninfected": "Uninfected", "dKO": "$\\it{Pten;Raptor}$ dKO"}
SCALE = 1.3

rcParams["font.family"] = "sans-serif"
rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
rcParams["pdf.fonttype"] = 42
rcParams["ps.fonttype"] = 42

rs = {r["cell"]: r for r in csv.DictReader(open(PROPS, encoding="utf-8"))}
rows = []
for r in csv.DictReader(open(OUT / "ap_properties.csv", encoding="utf-8")):
    p = rs.get(r["cell"])
    if not p or not p["Rs"]:
        continue
    rows.append(dict(cell=r["cell"], geno=r["genotype"],
                     dvdt=float(r["peak_dvdt"]), Rs=float(p["Rs"])))

print("%d cells with both peak dV/dt and Rs" % len(rows))

fig, ax = plt.subplots(figsize=(5.9, 4.5))
txt = []
for g in ("Uninfected", "dKO"):
    sub = [r for r in rows if r["geno"] == g]
    x = np.array([r["Rs"] for r in sub])
    y = np.array([r["dvdt"] for r in sub])
    ax.scatter(x, y, s=46 * SCALE, c=PALETTE[g], edgecolor=EDGE[g], linewidth=0.7,
               alpha=0.85, zorder=3, label="%s (n = %d)" % (LABEL[g], len(sub)))
    sl, ic, r_, p_, _ = stats.linregress(x, y)
    xx = np.linspace(x.min(), x.max(), 100)
    ax.plot(xx, sl * xx + ic, color=EDGE[g], lw=1.6, zorder=4)
    txt.append("%s: r = %+.3f, p = %s" %
               (g if g == "Uninfected" else "dKO",
                r_, ("%.3f" % p_ if p_ >= 0.001 else "%.1e" % p_)))
    print("   %-12s n=%2d  Rs %.1f +- %.1f  slope %+.2f mV/ms per MOhm  r = %+.3f, p = %.4g"
          % (g, len(sub), x.mean(), x.std(ddof=1) / np.sqrt(len(x)), sl, r_, p_))

X = np.array([r["Rs"] for r in rows])
Y = np.array([r["dvdt"] for r in rows])
G = np.array([1.0 if r["geno"] == "dKO" else 0.0 for r in rows])

sl, ic, r_all, p_all, _ = stats.linregress(X, Y)
print("\n   pooled: r = %+.3f, p = %.4g" % (r_all, p_all))

u = X[G == 0]
k = X[G == 1]
tt, pp = stats.ttest_ind(u, k, equal_var=False)
print("   Rs itself: uninfected %.1f vs dKO %.1f MOhm, Welch p = %.3g"
      % (u.mean(), k.mean(), pp))

des = sm.add_constant(np.column_stack([G, X]))
m = sm.OLS(Y, des).fit()
print("\n   peak dV/dt ~ genotype + Rs")
print("      genotype  %+8.1f mV/ms   p = %.4g" % (m.params[1], m.pvalues[1]))
print("      Rs        %+8.2f per MOhm p = %.4g" % (m.params[2], m.pvalues[2]))
mi = sm.OLS(Y, sm.add_constant(np.column_stack([G, X, G * X]))).fit()
print("      genotype x Rs interaction p = %.4g (slopes differ?)" % mi.pvalues[3])

raw = Y[G == 1].mean() - Y[G == 0].mean()
print("\n   unadjusted difference %+.1f mV/ms; adjusted for Rs %+.1f mV/ms"
      % (raw, m.params[1]))

ax.annotate("\n".join(txt), xy=(0.975, 0.955), xycoords="axes fraction",
            ha="right", va="top", fontsize=8.5 * SCALE, color="#333333")
ax.set_xlabel("Series resistance (M$\\Omega$)", fontsize=10.5 * SCALE, fontweight="bold")
ax.set_ylabel("Peak dV/dt (mV ms$^{-1}$)", fontsize=10.5 * SCALE, fontweight="bold")
ax.tick_params(labelsize=9.5 * SCALE)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_color("black")
ax.legend(fontsize=9 * SCALE, frameon=False, loc="lower left")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / ("Peak dVdt vs series resistance.%s" % ext), dpi=500, facecolor="white")
print("\nwrote 'Peak dVdt vs series resistance.png' and .pdf")
