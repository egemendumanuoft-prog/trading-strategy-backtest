import sys, os, warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

SIGNAL        = sys.argv[1] if len(sys.argv) > 1 else "momentum"
BT_START      = "2024-11-01"
BT_END        = "2026-10-31"
DATA_START    = "2023-08-01"
INITIAL_CAP   = 1_000_000
N_HOLD        = 20
TC_BPS        = 10
PRIMARY_BM    = "SPY"
SECONDARY_BM  = "OEF"
RF_TICKER     = "^IRX"
TRADING_DAYS  = 252

MOM_LOOKBACK  = 252
MOM_SKIP      = 21
VOL_LOOKBACK  = 60

OUT = os.path.join("output", SIGNAL + os.environ.get("OUT_TAG", ""))
os.makedirs(OUT, exist_ok=True)

cons = pd.read_csv(os.environ.get("UNIVERSE_FILE", "sp100_constituents.csv"))
cons["Symbol"] = cons["Symbol"].str.replace(".", "-", regex=False).replace({"BK": "BNY"})
UNIVERSE = cons["Symbol"].tolist()
SECTOR   = cons.set_index("Symbol")["Sector"]

print(f"Downloading {len(UNIVERSE)} stocks + benchmarks ...")
raw = yf.download(UNIVERSE + [PRIMARY_BM, SECONDARY_BM], start=DATA_START,
                  end=pd.Timestamp(BT_END) + pd.Timedelta(days=1),
                  auto_adjust=True, progress=False)["Close"]
rf_raw = yf.download(RF_TICKER, start=DATA_START,
                     end=pd.Timestamp(BT_END) + pd.Timedelta(days=1),
                     auto_adjust=False, progress=False)["Close"]
if isinstance(rf_raw, pd.DataFrame):
    rf_raw = rf_raw.iloc[:, 0]

bad = raw.columns[raw.loc[:BT_START].isna().mean() > 0.05].tolist()
bad = [b for b in bad if b not in (PRIMARY_BM, SECONDARY_BM)]
if bad:
    print("Dropped (insufficient history):", bad)
prices = raw.drop(columns=bad).ffill().dropna(how="all")
stocks = [t for t in UNIVERSE if t in prices.columns]
rets   = prices.pct_change()

rf_daily = (rf_raw.reindex(prices.index).ffill() / 100.0 / TRADING_DAYS).fillna(0.0)

def signal_momentum(date):
    p = prices[stocks].loc[:date]
    if len(p) < MOM_LOOKBACK + 1:
        return None
    p_now  = p.iloc[-1 - MOM_SKIP]
    p_then = p.iloc[-1 - MOM_LOOKBACK]
    return (p_now / p_then - 1.0).rename("signal")

def signal_lowvol(date):
    r = rets[stocks].loc[:date].iloc[-VOL_LOOKBACK:]
    if len(r) < VOL_LOOKBACK:
        return None
    return (-r.std() * np.sqrt(TRADING_DAYS)).rename("signal")

SIGNAL_FN = {"momentum": signal_momentum, "lowvol": signal_lowvol}[SIGNAL]

idx = prices.index
month_ends = idx[idx.to_series().groupby([idx.year, idx.month]).transform("max") == idx]
form_dates = month_ends[(month_ends < BT_START)][-1:].append(
             month_ends[(month_ends >= BT_START) & (month_ends < BT_END)])
form_dates = form_dates[form_dates < pd.Timestamp(BT_END)]

bt_days = idx[(idx > form_dates[0]) & (idx <= BT_END)]
value   = pd.Series(index=bt_days, dtype=float)
port_r  = pd.Series(index=bt_days, dtype=float)
holdings_log, turnover_log, signal_log = [], [], []

w = pd.Series(0.0, index=stocks)
V = INITIAL_CAP
cost_total = 0.0
rebal_set = set(form_dates)

def rebalance(date, w_old, V):
    sig = SIGNAL_FN(date).dropna()
    top = sig.sort_values(ascending=False).index[:N_HOLD]
    w_new = pd.Series(0.0, index=stocks); w_new[top] = 1.0 / N_HOLD
    turnover = (w_new - w_old).abs().sum()
    cost = turnover * TC_BPS / 1e4 * V
    signal_log.append(sig.rename(date))
    holdings_log.append(pd.Series(1.0 / N_HOLD, index=top, name=date))
    turnover_log.append({"date": date, "turnover": turnover, "cost_$": cost,
                         "names_changed": int((w_new.gt(0) != w_old.gt(0)).sum() / 2)})
    return w_new, cost

w, c = rebalance(form_dates[0], w, V); V -= c; cost_total += c

for d in bt_days:
    r = rets.loc[d, stocks].fillna(0.0)
    gross = (w * (1 + r)).sum()
    V_new = V * gross
    w = (w * (1 + r)) / gross
    if d in rebal_set:
        w, c = rebalance(d, w, V_new)
        V_new -= c; cost_total += c
    port_r[d] = V_new / V - 1.0
    value[d]  = V_new
    V = V_new

bm1 = rets[PRIMARY_BM].reindex(bt_days).fillna(0.0)
bm2 = rets[SECONDARY_BM].reindex(bt_days).fillna(0.0)
ew  = rets[stocks].reindex(bt_days).mean(axis=1)
rf  = rf_daily.reindex(bt_days).fillna(0.0)

def ann_ret(r):  return (1 + r).prod() ** (TRADING_DAYS / len(r)) - 1
def ann_vol(r):  return r.std() * np.sqrt(TRADING_DAYS)
def max_dd(r):
    c = (1 + r).cumprod(); return (c / c.cummax() - 1).min()

def metrics(r, bm, label):
    ex, exb = r - rf, bm - rf
    beta  = np.cov(ex, exb)[0, 1] / exb.var()
    alpha_d = ex.mean() - beta * exb.mean()
    resid = ex - (alpha_d + beta * exb)
    te = (r - bm).std() * np.sqrt(TRADING_DAYS)
    return pd.Series({
        "Total return":        (1 + r).prod() - 1,
        "Annualized return":   ann_ret(r),
        "Annualized vol":      ann_vol(r),
        "Sharpe":              ex.mean() / r.std() * np.sqrt(TRADING_DAYS),
        "Beta":                beta,
        "Treynor (ann.)":      ex.mean() * TRADING_DAYS / beta,
        "Jensen alpha (ann.)": alpha_d * TRADING_DAYS,
        "R-squared":           1 - resid.var() / ex.var(),
        "Tracking error":      te,
        "Information ratio":   ann_ret(r) - ann_ret(bm) if te == 0 else (r - bm).mean() * TRADING_DAYS / te,
        "Max drawdown":        max_dd(r),
        "Avg rf (ann.)":       rf.mean() * TRADING_DAYS,
    }, name=label)

M = pd.concat([
    metrics(port_r, bm1, f"Strategy vs {PRIMARY_BM}"),
    metrics(port_r, bm2, f"Strategy vs {SECONDARY_BM}"),
    metrics(port_r, ew,  "Strategy vs EW universe"),
    metrics(bm1, bm1, PRIMARY_BM),
    metrics(bm2, bm1, f"{SECONDARY_BM} vs {PRIMARY_BM}"),
    metrics(ew,  bm1, f"EW universe vs {PRIMARY_BM}"),
], axis=1)

ex, exb = port_r - rf, bm1 - rf
beta = M.loc["Beta", f"Strategy vs {PRIMARY_BM}"]
decomp = pd.Series({
    "Risk-free":                     rf.mean() * TRADING_DAYS,
    "Market-driven  beta*(Rm-Rf)":   beta * exb.mean() * TRADING_DAYS,
    "Strategy-driven  alpha":        M.loc["Jensen alpha (ann.)", f"Strategy vs {PRIMARY_BM}"],
    "= Strategy arithmetic return":  port_r.mean() * TRADING_DAYS,
    f"{PRIMARY_BM} arithmetic return": bm1.mean() * TRADING_DAYS,
}, name="annualized")

sector_rows = []
H = pd.concat(holdings_log, axis=1).T.fillna(0.0)
for i, d in enumerate(form_dates):
    nxt = form_dates[i + 1] if i + 1 < len(form_dates) else pd.Timestamp(BT_END)
    per = rets[stocks].loc[(rets.index > d) & (rets.index <= nxt)]
    r_i = (1 + per).prod() - 1
    w_p = H.loc[d].reindex(stocks).fillna(0.0)
    w_b = pd.Series(1.0 / len(stocks), index=stocks)
    df = pd.DataFrame({"w_p": w_p, "w_b": w_b, "r": r_i, "sec": SECTOR.reindex(stocks)})
    g = df.groupby("sec")
    Wp, Wb = g["w_p"].sum(), g["w_b"].sum()
    Rp = (df["w_p"] * df["r"]).groupby(df["sec"]).sum() / Wp.replace(0, np.nan)
    Rb = (df["w_b"] * df["r"]).groupby(df["sec"]).sum() / Wb
    Rb_tot = (w_b * r_i).sum()
    alloc = (Wp - Wb) * (Rb - Rb_tot)
    selec = Wb * (Rp.fillna(Rb) - Rb)
    inter = (Wp - Wb) * (Rp.fillna(Rb) - Rb)
    sector_rows.append(pd.DataFrame({"period_end": nxt, "sector": alloc.index,
                                     "allocation": alloc.values, "selection": selec.values,
                                     "interaction": inter.values}))
attrib = pd.concat(sector_rows)
attrib_sum = attrib.groupby("sector")[["allocation", "selection", "interaction"]].sum()
attrib_sum.loc["TOTAL"] = attrib_sum.sum()

contrib = {}
for i, d in enumerate(form_dates):
    nxt = form_dates[i + 1] if i + 1 < len(form_dates) else pd.Timestamp(BT_END)
    per = rets[stocks].loc[(rets.index > d) & (rets.index <= nxt)]
    r_i = (1 + per).prod() - 1
    for t, wt in holdings_log[i].items():
        contrib[t] = contrib.get(t, 0.0) + wt * r_i[t]
contrib = pd.Series(contrib).sort_values(ascending=False).rename("contribution")
contrib = pd.concat([contrib, H.gt(0).sum().rename("months_held")], axis=1).dropna().sort_values("contribution", ascending=False)

daily = pd.DataFrame({"portfolio_value": value, "strategy": port_r, PRIMARY_BM: bm1,
                      SECONDARY_BM: bm2, "EW_universe": ew, "rf_daily": rf})
monthly = daily[["strategy", PRIMARY_BM, SECONDARY_BM, "EW_universe"]].add(1).groupby(
          [daily.index.year, daily.index.month]).prod().sub(1)
monthly.index = [f"{y}-{m:02d}" for y, m in monthly.index]
turn = pd.DataFrame(turnover_log).set_index("date")
holdings_table = H.apply(lambda r: ", ".join(r[r > 0].index), axis=1).rename("holdings")

with pd.ExcelWriter(os.path.join(OUT, "backtest_output.xlsx")) as xw:
    pd.DataFrame({"parameter": ["signal", "BT_START", "BT_END", "initial capital", "N_HOLD",
                                "TC_BPS one-way", "primary benchmark", "secondary benchmark",
                                "rf", "universe size", "dropped tickers"],
                  "value": [SIGNAL, BT_START, BT_END, INITIAL_CAP, N_HOLD, TC_BPS, PRIMARY_BM,
                            SECONDARY_BM, RF_TICKER, len(stocks), ", ".join(bad) or "none"]}
                 ).to_excel(xw, "Config", index=False)
    M.to_excel(xw, "Metrics")
    decomp.to_frame().to_excel(xw, "CAPM_decomp")
    attrib_sum.to_excel(xw, "Sector_attribution")
    contrib.to_excel(xw, "Stock_contribution")
    monthly.to_excel(xw, "Monthly_returns")
    daily.to_excel(xw, "Daily")
    holdings_table.to_frame().to_excel(xw, "Holdings")
    turn.to_excel(xw, "Turnover")
    pd.concat(signal_log, axis=1).to_excel(xw, "Signals")
    prices.loc[bt_days[0]:, stocks + [PRIMARY_BM, SECONDARY_BM]].to_excel(xw, "Prices")
    cons.to_excel(xw, "Universe", index=False)

daily.to_csv(os.path.join(OUT, "daily.csv"))

pd.set_option("display.width", 200, "display.float_format", "{:,.4f}".format)
print(f"\n=== {SIGNAL.upper()}  {bt_days[0].date()} -> {bt_days[-1].date()}  "
      f"({len(bt_days)} days, {len(form_dates)} formations) ===")
print(f"Final value ${value.iloc[-1]:,.0f}   total costs ${cost_total:,.0f}   "
      f"avg monthly turnover {turn['turnover'].iloc[1:].mean():.1%}")
print("\n", M.T.to_string())
print("\nCAPM decomposition vs", PRIMARY_BM, "\n", decomp.to_string())
print("\nSector attribution vs EW universe (cumulative, sum of monthly)\n", attrib_sum.to_string())
print("\nTop / bottom contributors\n", contrib.head(5).to_string(), "\n...\n", contrib.tail(5).to_string())
print("\nMonthly returns\n", monthly.to_string())
