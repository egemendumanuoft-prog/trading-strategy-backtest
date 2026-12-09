import io, numpy as np, pandas as pd, statsmodels.api as sm
from scipy.stats import norm, skew, kurtosis
import engine as E

import os
OUT = "output/momentum%s/" % os.environ.get("OUT_TAG", "")
pd.set_option("display.width", 220, "display.float_format", "{:,.4f}".format)

base_long, W_base = E.simulate(bt_start="2023-11-01")
base = base_long.loc[E.BT_START:E.BT_END]
spy = E.rets[E.PRIMARY_BM].reindex(base.index).fillna(0.0)
rf = E.rf_daily.reindex(base.index)
ew = E.rets[E.stocks].reindex(base.index).mean(axis=1)
print("base check:", E.metrics(base, spy, rf).round(4).to_dict())

def read_ff(fn):
    lines = open(fn, encoding="latin1").read().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith(","))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].strip() == "")
    df = pd.read_csv(io.StringIO("\n".join(lines[start:end])), index_col=0)
    df.index = pd.to_datetime(df.index.astype(str), format="%Y%m%d")
    return df / 100.0

ff3 = read_ff("output/F-F_Research_Data_Factors_daily.csv")
mom = read_ff("output/F-F_Momentum_Factor_daily.csv"); mom.columns = ["UMD"]
F = ff3.join(mom, how="inner")

def factor_regs(r, label):
    df = pd.DataFrame({"y": r}).join(F, how="inner")
    df["y"] = df["y"] - df["RF"]
    rows = {}
    for name, cols in [("CAPM", ["Mkt-RF"]), ("FF3", ["Mkt-RF", "SMB", "HML"]), ("Carhart", ["Mkt-RF", "SMB", "HML", "UMD"])]:
        m = sm.OLS(df["y"], sm.add_constant(df[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        row = {"alpha_ann": m.params["const"] * 252, "alpha_t": m.tvalues["const"], "R2": m.rsquared, "N": int(m.nobs)}
        for c in cols:
            row[f"b_{c}"] = m.params[c]; row[f"t_{c}"] = m.tvalues[c]
        rows[f"{label} / {name}"] = row
    return pd.DataFrame(rows).T

REG = pd.concat([factor_regs(base, "Strategy"), factor_regs(ew, "EW universe")])
print("\n=== Factor regressions (Nov 2024 - Sep 2026) ===\n", REG.to_string())

def vol_scale(r_long, target=0.20, window=126, cap=1.0, tc_bps=10):
    vol = r_long.rolling(window).std().shift(1) * np.sqrt(252)
    k = (target / vol).clip(upper=cap).reindex(r_long.index)
    rf_ = E.rf_daily.reindex(r_long.index)
    scaled = k * r_long + (1 - k) * rf_ - k.diff().abs().fillna(0) * tc_bps / 1e4
    return scaled, k

VS = {}
for cap in (1.0, 1.5):
    s, k = vol_scale(base_long, cap=cap)
    s, k = s.loc[E.BT_START:E.BT_END], k.loc[E.BT_START:E.BT_END]
    VS[f"vol-scaled (target 20%, cap {cap:.1f}x)"] = s
    print(f"\nvol-scaled cap {cap}: avg exposure {k.mean():.2f}, min {k.min():.2f}, max {k.max():.2f}")
    print(E.metrics(s, spy, rf).round(4).to_dict())
k_series = vol_scale(base_long, cap=1.5)[1].loc[E.BT_START:E.BT_END]

ls, W_ls = E.simulate(short=True)
short_only = pd.Series(index=ls.index, dtype=float)
for d in ls.index:
    pass
bottom_long, _ = E.simulate(selector=lambda sig, n=20: list(sig.sort_values().index[:n]))
print("\n=== Long-short ===")
print("WML:", E.metrics(ls, spy, rf).round(4).to_dict())
print("Loser portfolio (long):", E.metrics(bottom_long, spy, rf).round(4).to_dict())
mon = lambda s: (1 + s).groupby([s.index.year, s.index.month]).prod() - 1
LS_monthly = pd.DataFrame({"winners(long)": mon(base), "losers(long)": mon(bottom_long), "WML": mon(ls), "SPY": mon(spy)})
LS_monthly.index = [f"{y}-{m:02d}" for y, m in LS_monthly.index]
print(LS_monthly.loc[["2025-03", "2025-04", "2025-05", "2026-03", "2026-04", "2026-07"]].round(4))

sn, W_sn = E.simulate(selector=E.select_sector_neutral)
print("\n=== Sector-neutral ===", E.metrics(sn, spy, rf).round(4).to_dict())
n_names = pd.Series({d: int((w[0] > 0).sum()) for d, w in W_sn.items()})
print("names held:", n_names.min(), "-", n_names.max())

ex, exb = base - rf, spy - rf
roll_beta = ex.rolling(60).cov(exb) / exb.rolling(60).var()
roll_it = pd.Series({d: E.SECTOR.reindex(w[0][w[0] > 0].index).eq("Information Technology").mean() for d, w in W_base.items()}).loc[E.BT_START:]

rob = pd.read_excel(OUT + "robustness.xlsx", index_col=0)
trial_sr_daily = rob["sharpe"] / np.sqrt(252)
N = len(rob)
T = len(base)
sr = ex.mean() / base.std()
g3, g4 = skew(base), kurtosis(base, fisher=False)
euler = 0.5772156649
sr0 = np.sqrt(trial_sr_daily.var()) * ((1 - euler) * norm.ppf(1 - 1 / N) + euler * norm.ppf(1 - 1 / (N * np.e)))
dsr = norm.cdf((sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2))
psr0 = norm.cdf(sr * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2))
DSR = pd.Series({"observed SR (ann.)": sr * np.sqrt(252), "trials N": N, "T days": T, "skew": g3, "kurtosis": g4,
                 "SR0 hurdle (ann.)": sr0 * np.sqrt(252), "PSR vs 0": psr0, "DSR": dsr})
print("\n=== Deflated Sharpe ===\n", DSR.round(4).to_string())

variants = {"Base momentum (long-only)": base, **VS, "Long-short (WML)": ls, "Sector-neutral": sn,
            "Loser quintile (long)": bottom_long, "SPY": spy, "EW universe": ew}
SUMMARY = pd.DataFrame({k: E.metrics(v, spy, rf) for k, v in variants.items()}).T
print("\n=== Variants ===\n", SUMMARY.to_string())

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C = {"strategy": "#1f4e79", "spy": "#8c8c8c", "ew": "#c55a11", "alt": "#548235"}

fig, ax = plt.subplots(figsize=(8, 4))
for s, lab, c in [(base, "Momentum strategy", C["strategy"]), (spy, "SPY", C["spy"]), (ew, "Equal-weight universe", C["ew"])]:
    ax.plot((1 + s).cumprod() * 1e6 / 1e6, label=lab, color=c, lw=1.6)
ax.set_title("Growth of $1, Nov 2024 – Oct 2026"); ax.legend(frameon=False); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(OUT + "fig_cumulative.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(roll_beta, color=C["strategy"], lw=1.6, label="Rolling 60-day beta vs SPY")
ax.axhline(1, color=C["spy"], lw=1, ls="--"); fb = np.cov(ex, exb)[0, 1] / exb.var(); ax.axhline(fb, color=C["strategy"], lw=.8, ls=":", label=f"Full-period beta {fb:.2f}")
ax2 = ax.twinx(); ax2.step(roll_it.index, roll_it * 100, where="post", color=C["ew"], lw=1.2, label="IT weight (%)")
ax2.set_ylim(0, 100); ax2.set_ylabel("IT weight (%)"); ax2.spines["top"].set_visible(False)
ax.set_title("Rolling 60-day beta vs SPY and portfolio IT weight")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(OUT + "fig_rolling_beta.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.6))
dd = lambda s: (1 + s).cumprod() / (1 + s).cumprod().cummax() - 1
ax.fill_between(dd(base).index, dd(base) * 100, 0, color=C["strategy"], alpha=.35, label="Momentum strategy")
ax.plot(dd(spy) * 100, color=C["spy"], lw=1.2, label="SPY")
ax.plot(dd(VS["vol-scaled (target 20%, cap 1.0x)"]) * 100, color=C["alt"], lw=1.2, label="Vol-scaled (cap 1.0x)")
ax.set_ylabel("Drawdown (%)"); ax.set_title("Drawdowns"); ax.legend(frameon=False, loc="lower left"); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(OUT + "fig_drawdown.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot((1 + base).cumprod(), color=C["strategy"], lw=1.6, label="Winners (long)")
ax.plot((1 + bottom_long).cumprod(), color=C["ew"], lw=1.6, label="Losers (long)")
ax.plot((1 + ls).cumprod(), color=C["alt"], lw=1.6, label="Winners minus losers")
ax.plot((1 + spy).cumprod(), color=C["spy"], lw=1.2, label="SPY")
ax.set_title("Winner and loser quintiles"); ax.legend(frameon=False); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(OUT + "fig_long_short.png", dpi=200); plt.close(fig)

daily_ext = pd.DataFrame({k: v for k, v in variants.items()}).assign(rf=rf, rolling_beta_60=roll_beta, vol_scale_k=k_series)
with pd.ExcelWriter(OUT + "extensions.xlsx") as xw:
    REG.to_excel(xw, "Factor_regressions")
    SUMMARY.to_excel(xw, "Variants")
    DSR.to_frame("value").to_excel(xw, "Deflated_Sharpe")
    LS_monthly.to_excel(xw, "LongShort_monthly")
    daily_ext.to_excel(xw, "Daily_variants")
    F.loc[E.BT_START:].to_excel(xw, "FF_factors")
print("\nwritten", OUT + "extensions.xlsx")
