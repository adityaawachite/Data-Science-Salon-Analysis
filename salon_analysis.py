# %% [markdown]
# # Salon Experiment & Causal Analysis
# **Data status:** everything below runs on SIMULATED data with the four known quirks
# (no-shows logged as cancels, messy service names, walk-ins without IDs, seasonality).
# To use real data, replace `simulate_transactions()` and `simulate_ab()` with your loaders.

# %%
import re, difflib
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize
from statsmodels.stats.multitest import multipletests

rng = np.random.default_rng(42)
pd.set_option("display.width", 140)

# %% [markdown]
# ## 0. Simulated data

# %%
outlets = pd.DataFrame({"outlet_id": range(1, 23)})
outlets["region"] = np.where(outlets.outlet_id <= 12, "Coimbatore", "Tiruppur_Pollachi")
outlets["tier"] = rng.choice(["A", "B", "C"], 22, p=[.3, .4, .3])

VARIANTS = {
    "haircut": ["Hair Cut", "Haircut", "HAIRCUT - Women", "Hair cut (F)"],
    "colour":  ["Hair Colour", "Hair Color", "Global colour", "HAIR COLOUR (global)"],
    "facial":  ["Facial", "Face Clean-up", "Deluxe Facial", "facial "],
    "massage": ["Head massage", "Head Massage ", "Body Massage", "Swedish massage"],
    "bridal":  ["Bridal Package", "Bridal pkg", "Bridal makeup"],
}
CATS = list(VARIANTS)
PRICE = {"haircut": 450, "colour": 2200, "facial": 1400, "massage": 1800, "bridal": 9000}
SEASON = {10: 1.08, 11: 1.10, 12: 1.05, 1: 1.12, 2: 1.10, 3: 1.0,
          4: 1.03, 5: 1.02, 6: 0.92, 7: 0.90, 8: 0.95, 9: 1.0}
LAUNCH = pd.Timestamp("2026-07-01")   # loyalty launch, Coimbatore outlets only

def simulate_transactions(n=300_000):
    start, end = pd.Timestamp("2025-10-01"), pd.Timestamp("2026-09-30")
    days = (end - start).days + 1
    df = pd.DataFrame({
        "appt_id": np.arange(n),
        "outlet_id": rng.integers(1, 23, n),
        "appt_date": start + pd.to_timedelta(rng.integers(0, days, n), unit="D"),
        "slot_hour": rng.integers(10, 20, n),
    }).merge(outlets, on="outlet_id", how="left")

    walkin = rng.random(n) < 0.22                          # quirk 3
    df["client_id"] = np.where(walkin, np.nan, rng.integers(1, 60_000, n))
    cat = rng.choice(CATS, n, p=[.5, .12, .2, .15, .03])
    # quirk 2: each outlet has its own naming habit
    df["service_raw"] = [VARIANTS[c][o % len(VARIANTS[c])] for c, o in zip(cat, df.outlet_id)]
    df["slot_start"] = df.appt_date + pd.to_timedelta(df.slot_hour, unit="h")

    # quirk 1: no-shows logged as cancellations
    cancelled = (~walkin) & (rng.random(n) < 0.16)
    true_noshow = cancelled & (rng.random(n) < 0.45)
    lag = np.where(true_noshow,
                   np.where(rng.random(n) < .7, -rng.uniform(0, 10, n), rng.uniform(0, .5, n)),
                   rng.uniform(2, 72, n))                  # hours before slot
    df["status"] = np.where(cancelled, "cancelled", "completed")
    df["cancel_ts"] = np.where(cancelled, df.slot_start - pd.to_timedelta(lag, unit="h"), pd.NaT)
    df["cancel_ts"] = pd.to_datetime(df["cancel_ts"])

    # quirk 4: seasonality (common) + true loyalty lift (+3%, treated after launch)
    rev = np.array([PRICE[c] for c in cat]) * rng.lognormal(0, .25, n)
    rev = rev * df.appt_date.dt.month.map(SEASON).values
    rev = rev * np.where((df.region == "Coimbatore") & (df.appt_date >= LAUNCH), 1.03, 1.0)
    df["revenue"] = np.where(cancelled, 0.0, rev)
    return df

tx = simulate_transactions()
print(tx.shape)

# %% [markdown]
# ## 1. Cleaning: the three data quirks

# %%
# --- Quirk 1: reclassify no-show vs genuine cancellation -----------------
NOSHOW_CUTOFF_MIN = 30   # judgement call; sensitivity-tested below

def classify(df, cutoff_min=NOSHOW_CUTOFF_MIN):
    lag_min = (df.slot_start - df.cancel_ts).dt.total_seconds() / 60
    out = df.copy()
    out["no_show"] = (out.status == "cancelled") & (lag_min <= cutoff_min)
    out["early_cancel"] = (out.status == "cancelled") & (lag_min > cutoff_min)
    return out

tx = classify(tx)
print("raw cancel rate (ID'd):", (tx.status[tx.client_id.notna()] == "cancelled").mean().round(3))
for c in (0, 30, 60):
    t = classify(tx, c)
    print(f"cutoff {c:>2} min -> no-show rate (ID'd): {t.no_show[t.client_id.notna()].mean():.3f}")

# --- Quirk 2: service-name mapping --------------------------------------
KEYS = {"hair cut": "haircut", "haircut": "haircut", "colour": "colour", "color": "colour",
        "facial": "facial", "face clean": "facial", "massage": "massage", "bridal": "bridal"}

def map_service(s):
    n = re.sub(r"[^a-z ]", "", str(s).lower()).strip()
    for k, v in KEYS.items():
        if k in n:
            return v
    close = difflib.get_close_matches(n, list(KEYS), n=1, cutoff=0.8)
    return KEYS[close[0]] if close else "UNMAPPED"

tx["service_cat"] = tx.service_raw.map(map_service)
unmapped = (tx.service_cat == "UNMAPPED").mean()
print("unmapped share:", round(unmapped, 4))
assert unmapped < 0.01, "Review unmapped service names by hand"
print(tx.groupby("service_cat").service_raw.nunique())   # eyeball mapping per outlet

# --- Quirk 3: walk-ins have no client_id --------------------------------
tx["is_walkin"] = tx.client_id.isna()
print("walk-in share:", tx.is_walkin.mean().round(3))
# Rule: walk-ins stay in visit-level revenue (DiD) but are dropped from
# client-level and no-show metrics (they cannot book, so cannot no-show).

# %% [markdown]
# ## 2. Experiment design: power analysis

# %%
p0, mde = 0.14, 0.02
h = proportion_effectsize(p0, p0 - mde)
n_arm = NormalIndPower().solve_power(effect_size=h, alpha=0.05, power=0.8, ratio=1.0)
deff = 1 + (2.2 - 1) * 0.05            # bookings per client ~2.2, ICC ~0.05
n_arm_adj = n_arm * deff
weekly_eligible = 2000
print(f"per arm: {n_arm:.0f}  (cluster-adjusted: {n_arm_adj:.0f})")
print(f"weeks needed: {2 * n_arm_adj / weekly_eligible:.1f}")
for m in (0.015, 0.02, 0.03):
    hh = proportion_effectsize(p0, p0 - m)
    nn = NormalIndPower().solve_power(effect_size=hh, alpha=.05, power=.8) * deff
    print(f"MDE {m*100:.1f}pp -> {nn:.0f}/arm, {2*nn/weekly_eligible:.1f} weeks")

# %% [markdown]
# ## 3. A/B analysis on simulated test data

# %%
def simulate_ab(n_clients=5200):
    c = pd.DataFrame({"client_id": np.arange(n_clients),
                      "outlet_id": rng.integers(1, 23, n_clients),
                      "is_new": rng.random(n_clients) < .30})
    c["k_pre"] = np.where(c.is_new, 0, rng.poisson(3, n_clients))
    u = rng.beta(1.4, 8.6, n_clients)                       # latent no-show propensity
    c["pre_ns"] = np.where(c.k_pre > 0,
                           rng.binomial(c.k_pre, u) / c.k_pre.clip(lower=1), np.nan)
    c["u"] = u
    c["arm"] = (rng.random(n_clients) < .5).astype(int)     # 1 = treatment
    c = c.merge(outlets[["outlet_id", "tier"]], on="outlet_id")

    k = 1 + rng.poisson(1.2, n_clients)
    b = c.loc[c.index.repeat(k)].reset_index(drop=True)
    nb = len(b)
    b["channel"] = rng.choice(["online", "phone"], nb, p=[.6, .4])
    b["service_cat"] = rng.choice(CATS, nb, p=[.5, .12, .2, .15, .03])
    b["weekend"] = rng.random(nb) < .35
    b["stylist_band"] = rng.choice(["<1y", "1-3y", "3y+"], nb)

    red = np.where(b.channel == "online", .25, .08)         # planted heterogeneity
    red = np.where(b.service_cat == "bridal", 0.0, red)
    p_ns = b.u * (1 - b.arm * red)
    b["noshow"] = (rng.random(nb) < p_ns).astype(int)
    p_ec = .08 * (1 + .25 * b.arm)
    b["early_cancel"] = ((b.noshow == 0) & (rng.random(nb) < p_ec)).astype(int)
    b["completed"] = 1 - b.noshow - b.early_cancel
    b["revenue"] = b.completed * np.array([PRICE[x] for x in b.service_cat]) * rng.lognormal(0, .25, nb)
    return b

ab = simulate_ab()
print(ab.shape, ab.client_id.nunique())

# %%
# --- SRM check -------------------------------------------------------------
counts = ab.groupby("arm").client_id.nunique()
chi2, p_srm = stats.chisquare(counts.values)                # H0: 50/50
print(counts.to_dict(), f"SRM p = {p_srm:.3f}", "-> OK" if p_srm > 0.001 else "-> SRM ALARM")

# --- Balance (standardised mean differences) ---------------------------
cl = ab.drop_duplicates("client_id")
def smd(x, a):
    m1, m0 = x[a == 1].mean(), x[a == 0].mean()
    s = np.sqrt((x[a == 1].var() + x[a == 0].var()) / 2)
    return (m1 - m0) / s
bal = {"is_new": smd(cl.is_new.astype(float), cl.arm),
       "pre_ns": smd(cl.pre_ns.dropna(), cl.arm[cl.pre_ns.notna()]),
       "k_pre": smd(cl.k_pre.astype(float), cl.arm)}
print(pd.Series(bal).round(3))          # want all |SMD| < 0.1

# %%
# --- Effect: LPM, cluster-robust by client ---------------------------------
m = smf.ols("noshow ~ arm", ab).fit(cov_type="cluster", cov_kwds={"groups": ab.client_id})
print(m.summary().tables[1])

# --- Welch t-test on client-level no-show rate ------------------------------
g = ab.groupby(["client_id", "arm"]).agg(ns=("noshow", "sum"), n=("noshow", "size")).reset_index()
g["rate"] = g.ns / g.n
t, pval = stats.ttest_ind(g.rate[g.arm == 1], g.rate[g.arm == 0], equal_var=False)
print(f"Welch t = {t:.2f}, p = {pval:.4f}")

# --- Client-level bootstrap of the booking-level risk difference ------------
def boot_rd(g, B=2000):
    tr, co = g[g.arm == 1], g[g.arm == 0]
    out = np.empty(B)
    for i in range(B):
        a = rng.integers(0, len(tr), len(tr)); b = rng.integers(0, len(co), len(co))
        out[i] = tr.ns.values[a].sum() / tr.n.values[a].sum() - co.ns.values[b].sum() / co.n.values[b].sum()
    return np.percentile(out, [2.5, 97.5])
print("bootstrap 95% CI for risk difference:", boot_rd(g).round(4))

# --- Guardrails -------------------------------------------------------------
for y in ("early_cancel", "revenue"):
    mm = smf.ols(f"{y} ~ arm", ab).fit(cov_type="cluster", cov_kwds={"groups": ab.client_id})
    print(y, round(mm.params["arm"], 4), mm.conf_int().loc["arm"].round(4).tolist())

# %% [markdown]
# ## 4. Difference-in-differences for last quarter's loyalty launch

# %%
vis = tx[(tx.status == "completed")].copy()        # walk-ins INCLUDED (visit-level)
vis["week"] = vis.appt_date.dt.to_period("W").dt.start_time
vis["treated"] = (vis.region == "Coimbatore").astype(int)
vis["post"] = (vis.week >= LAUNCH).astype(int)

panel = (vis.groupby(["outlet_id", "treated", "week", "post"])
            .agg(rev_pv=("revenue", "mean"), visits=("revenue", "size")).reset_index())
panel["log_rev"] = np.log(panel.rev_pv)
panel["t"] = (panel.week - panel.week.min()).dt.days // 7

# Naive before/after (Coimbatore only) -- shows why we need a control
q = panel[(panel.treated == 1) & (panel.week >= "2026-04-01")]
naive = q[q.post == 1].rev_pv.mean() - q[q.post == 0].rev_pv.mean()
print("naive before/after (treated only):", round(naive, 1))

# TWFE DiD, clustered by outlet
did = smf.ols("rev_pv ~ treated:post + C(outlet_id) + C(week)", panel).fit(
    cov_type="cluster", cov_kwds={"groups": panel.outlet_id})
print("DiD (Rs):", round(did.params["treated:post"], 1), did.conf_int().loc["treated:post"].round(1).tolist())
did_l = smf.ols("log_rev ~ treated:post + C(outlet_id) + C(week)", panel).fit(
    cov_type="cluster", cov_kwds={"groups": panel.outlet_id})
print("DiD (% effect):", round(100 * did_l.params["treated:post"], 2))

# Few clusters (22) -> outlet-level bootstrap on a collapsed 2x2 DiD
def did_2x2(p, B=2000):
    o = p.groupby(["outlet_id", "treated", "post"]).rev_pv.mean().unstack("post").reset_index()
    o["d"] = o[1] - o[0]
    tr, co = o.d[o.treated == 1].values, o.d[o.treated == 0].values
    est = tr.mean() - co.mean()
    bs = [rng.choice(tr, len(tr)).mean() - rng.choice(co, len(co)).mean() for _ in range(B)]
    return est, np.percentile(bs, [2.5, 97.5])
est, ci = did_2x2(panel)
print(f"outlet-bootstrap DiD: {est:.1f}, CI {ci.round(1)}")

# %%
# --- Parallel trends: event study + pre-period slope test ------------------
panel["rel_bin"] = ((panel.week - LAUNCH).dt.days // 7 // 4).astype(int)
es = smf.ols("rev_pv ~ treated:C(rel_bin, Treatment(reference=-1)) + C(outlet_id) + C(week)",
             panel).fit(cov_type="cluster", cov_kwds={"groups": panel.outlet_id})
es_coefs = es.params.filter(like="treated:")
print(es_coefs.round(1))        # pre-launch bins should hover near 0

pre = panel[panel.post == 0]
pt = smf.ols("rev_pv ~ treated:t + C(outlet_id) + C(week)", pre).fit(
    cov_type="cluster", cov_kwds={"groups": pre.outlet_id})
print("pre-trend slope (Rs/week):", round(pt.params["treated:t"], 2), "p =", round(pt.pvalues["treated:t"], 3))
# Low power with 22 outlets: passing is not proof.

# %% [markdown]
# ## 5. Segmentation

# %%
# A/B segments (risk difference, cluster-robust), BH-corrected
rows = []
for col in ["channel", "is_new", "service_cat", "tier", "weekend", "stylist_band"]:
    for lvl, d in ab.groupby(col):
        if d.arm.nunique() < 2 or len(d) < 300:
            continue
        r = smf.ols("noshow ~ arm", d).fit(cov_type="cluster", cov_kwds={"groups": d.client_id})
        lo, hi = r.conf_int().loc["arm"]
        rows.append((col, lvl, len(d), r.params["arm"], lo, hi, r.pvalues["arm"]))
seg = pd.DataFrame(rows, columns=["segment", "level", "n", "effect", "lo", "hi", "p"])
seg["p_bh"] = multipletests(seg.p, method="fdr_bh")[1]
print(seg.round(3).sort_values("effect"))

# DiD by service category (collapsed per outlet-week-cat)
cat_panel = (vis.groupby(["outlet_id", "treated", "week", "post", "service_cat"])
                .revenue.mean().rename("rev_pv").reset_index())
for c, d in cat_panel.groupby("service_cat"):
    e, ci_c = did_2x2(d, B=500)
    print(f"{c:8s} DiD {e:8.1f}  CI {ci_c.round(0)}")

# %% [markdown]
# ## 6. CUPED / regression adjustment: how much shorter could the test be?

# %%
cli = ab.groupby("client_id").agg(y=("noshow", "mean"), arm=("arm", "first"),
                                   x=("pre_ns", "first"), outlet=("outlet_id", "first")).reset_index()
cli["has_hist"] = cli.x.notna().astype(int)
cli["x_f"] = cli.x.fillna(cli.x.mean())          # no history -> mean (+ flag in regression)

theta = np.cov(cli.y, cli.x_f)[0, 1] / cli.x_f.var()
cli["y_cuped"] = cli.y - theta * (cli.x_f - cli.x_f.mean())

def se_diff(y, a):
    return np.sqrt(y[a == 1].var() / (a == 1).sum() + y[a == 0].var() / (a == 0).sum())

se_raw, se_cup = se_diff(cli.y, cli.arm), se_diff(cli.y_cuped, cli.arm)
var_ratio = (se_cup / se_raw) ** 2
base_weeks = 6.0
print(f"theta={theta:.3f}  variance ratio={var_ratio:.3f}")
print(f"test length: {base_weeks:.1f} wk -> {base_weeks * var_ratio:.1f} wk "
      f"(saves ~{(1 - var_ratio) * base_weeks * 7:.0f} days)")

# Regression adjustment (same idea, adds outlet + history flag)
ra = smf.ols("y ~ arm + x_f + has_hist + C(outlet)", cli).fit(cov_type="HC1")
print("RA effect:", round(ra.params["arm"], 4), ra.conf_int().loc["arm"].round(4).tolist())

# Revenue per visit, secondary metric: much stronger pre-period correlation in real data.
# Repeat the same steps with pre-period revenue per visit as x.