# %% [markdown]
# # Salon Experiment & Causal Analysis
# **Data status:** analyses below use simulated data with four known quirks:
# no-shows logged as cancellations, inconsistent service names, walk-ins without
# client IDs, and seasonality. Replace `simulate_transactions()` and
# `simulate_ab()` with data-loading functions to analyze real extracts.

# %%
import difflib
import re

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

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
    "colour": ["Hair Colour", "Hair Color", "Global colour", "HAIR COLOUR (global)"],
    "facial": ["Facial", "Face Clean-up", "Deluxe Facial", "facial "],
    "massage": ["Head massage", "Head Massage ", "Body Massage", "Swedish massage"],
    "bridal": ["Bridal Package", "Bridal pkg", "Bridal makeup"],
}
CATS = list(VARIANTS)
PRICE = {"haircut": 450, "colour": 2200, "facial": 1400, "massage": 1800, "bridal": 9000}
SEASON = {10: 1.08, 11: 1.10, 12: 1.05, 1: 1.12, 2: 1.10, 3: 1.0,
          4: 1.03, 5: 1.02, 6: 0.92, 7: 0.90, 8: 0.95, 9: 1.0}
LAUNCH = pd.Timestamp("2026-07-01")  # loyalty launch, Coimbatore outlets only


def _require_positive_int(value, name):
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def simulate_transactions(n=300_000):
    """Generate appointment-level data for the 22-outlet demonstration."""
    _require_positive_int(n, "n")
    start, end = pd.Timestamp("2025-10-01"), pd.Timestamp("2026-09-30")
    days = (end - start).days + 1
    df = pd.DataFrame({
        "appt_id": np.arange(n),
        "outlet_id": rng.integers(1, 23, n),
        "appt_date": start + pd.to_timedelta(rng.integers(0, days, n), unit="D"),
        "slot_hour": rng.integers(10, 20, n),
    }).merge(outlets, on="outlet_id", how="left")

    walkin = rng.random(n) < 0.22
    df["client_id"] = np.where(walkin, np.nan, rng.integers(1, 60_000, n))
    cat = rng.choice(CATS, n, p=[.5, .12, .2, .15, .03])
    # Each outlet has its own service-name convention.
    df["service_raw"] = [VARIANTS[c][o % len(VARIANTS[c])] for c, o in zip(cat, df.outlet_id)]
    df["slot_start"] = df.appt_date + pd.to_timedelta(df.slot_hour, unit="h")

    # Some no-shows are recorded as cancellations.
    cancelled = (~walkin) & (rng.random(n) < 0.16)
    true_noshow = cancelled & (rng.random(n) < 0.45)
    lag = np.where(true_noshow,
                   np.where(rng.random(n) < .7, -rng.uniform(0, 10, n), rng.uniform(0, .5, n)),
                   rng.uniform(2, 72, n))  # hours before appointment
    df["status"] = np.where(cancelled, "cancelled", "completed")
    df["cancel_ts"] = np.where(cancelled, df.slot_start - pd.to_timedelta(lag, unit="h"), pd.NaT)
    df["cancel_ts"] = pd.to_datetime(df["cancel_ts"])

    # Shared seasonality plus a simulated 3% loyalty lift after launch in treated outlets.
    revenue = np.array([PRICE[c] for c in cat]) * rng.lognormal(0, .25, n)
    revenue *= df.appt_date.dt.month.map(SEASON).to_numpy()
    revenue *= np.where((df.region == "Coimbatore") & (df.appt_date >= LAUNCH), 1.03, 1.0)
    df["revenue"] = np.where(cancelled, 0.0, revenue)
    return df


tx = simulate_transactions()
print("Transaction data:", tx.shape)

# %% [markdown]
# ## 1. Cleaning: the three data quirks

# %%
NOSHOW_CUTOFF_MIN = 30


def classify(df, cutoff_min=NOSHOW_CUTOFF_MIN):
    """Classify recorded cancellations by time relative to the appointment."""
    required = {"status", "slot_start", "cancel_ts"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"classify() requires columns: {', '.join(sorted(missing))}")
    if cutoff_min < 0:
        raise ValueError("cutoff_min must be non-negative")
    lag_min = (df.slot_start - df.cancel_ts).dt.total_seconds() / 60
    out = df.copy()
    out["no_show"] = (out.status == "cancelled") & (lag_min <= cutoff_min)
    out["early_cancel"] = (out.status == "cancelled") & (lag_min > cutoff_min)
    return out


tx = classify(tx)
identified = tx.client_id.notna()
print("raw cancel rate (identified clients):",
      (tx.loc[identified, "status"] == "cancelled").mean().round(3))
for cutoff in (0, 30, 60):
    classified = classify(tx, cutoff)
    print(f"cutoff {cutoff:>2} min -> no-show rate (identified clients): "
          f"{classified.loc[identified, 'no_show'].mean():.3f}")

KEYS = {"hair cut": "haircut", "haircut": "haircut", "colour": "colour", "color": "colour",
        "facial": "facial", "face clean": "facial", "massage": "massage", "bridal": "bridal"}


def map_service(service):
    """Map inconsistent raw service labels to the five analysis categories."""
    if pd.isna(service):
        return "UNMAPPED"
    normalized = re.sub(r"[^a-z ]", "", str(service).lower()).strip()
    for key, category in KEYS.items():
        if key in normalized:
            return category
    close = difflib.get_close_matches(normalized, list(KEYS), n=1, cutoff=0.8)
    return KEYS[close[0]] if close else "UNMAPPED"


tx["service_cat"] = tx.service_raw.map(map_service)
unmapped = (tx.service_cat == "UNMAPPED").mean()
print("unmapped service share:", round(unmapped, 4))
if unmapped >= 0.01:
    raise ValueError("Review unmapped service names before analysis")
print(tx.groupby("service_cat").service_raw.nunique())

tx["is_walkin"] = tx.client_id.isna()
print("walk-in share:", tx.is_walkin.mean().round(3))
# Walk-ins remain in visit-level revenue analyses but are excluded from
# client-level and no-show measures because they cannot make appointments.

# %% [markdown]
# ## 2. Experiment design: power analysis

# %%
p0, mde = 0.14, 0.02
h = proportion_effectsize(p0, p0 - mde)
n_arm = NormalIndPower().solve_power(effect_size=h, alpha=0.05, power=0.8, ratio=1.0)
deffect = 1 + (2.2 - 1) * 0.05  # design effect: ~2.2 bookings/client, ICC ~0.05
n_arm_adj = n_arm * deffect
weekly_eligible = 2000
print(f"per arm: {n_arm:.0f} (cluster-adjusted: {n_arm_adj:.0f})")
print(f"weeks needed: {2 * n_arm_adj / weekly_eligible:.1f}")
for minimum_effect in (0.015, 0.02, 0.03):
    effect_size = proportion_effectsize(p0, p0 - minimum_effect)
    required = NormalIndPower().solve_power(effect_size=effect_size, alpha=.05, power=.8) * deffect
    print(f"MDE {minimum_effect * 100:.1f}pp -> {required:.0f}/arm, "
          f"{2 * required / weekly_eligible:.1f} weeks")

# %% [markdown]
# ## 3. A/B analysis on simulated test data

# %%
def simulate_ab(n_clients=5200):
    """Generate client-randomized A/B bookings with known treatment effects."""
    _require_positive_int(n_clients, "n_clients")
    clients = pd.DataFrame({
        "client_id": np.arange(n_clients),
        "outlet_id": rng.integers(1, 23, n_clients),
        "is_new": rng.random(n_clients) < .30,
    })
    clients["k_pre"] = np.where(clients.is_new, 0, rng.poisson(3, n_clients))
    propensity = rng.beta(1.4, 8.6, n_clients)
    clients["pre_ns"] = np.where(
        clients.k_pre > 0,
        rng.binomial(clients.k_pre, propensity) / clients.k_pre.clip(lower=1),
        np.nan,
    )
    clients["u"] = propensity
    clients["arm"] = (rng.random(n_clients) < .5).astype(int)  # 1 = treatment
    clients = clients.merge(outlets[["outlet_id", "tier"]], on="outlet_id")

    bookings_per_client = 1 + rng.poisson(1.2, n_clients)
    bookings = clients.loc[clients.index.repeat(bookings_per_client)].reset_index(drop=True)
    n_bookings = len(bookings)
    bookings["channel"] = rng.choice(["online", "phone"], n_bookings, p=[.6, .4])
    bookings["service_cat"] = rng.choice(CATS, n_bookings, p=[.5, .12, .2, .15, .03])
    bookings["weekend"] = rng.random(n_bookings) < .35
    bookings["stylist_band"] = rng.choice(["<1y", "1-3y", "3y+"], n_bookings)

    reduction = np.where(bookings.channel == "online", .25, .08)
    reduction = np.where(bookings.service_cat == "bridal", 0.0, reduction)
    no_show_probability = bookings.u * (1 - bookings.arm * reduction)
    bookings["noshow"] = (rng.random(n_bookings) < no_show_probability).astype(int)
    early_cancel_probability = .08 * (1 + .25 * bookings.arm)
    bookings["early_cancel"] = ((bookings.noshow == 0) &
                                (rng.random(n_bookings) < early_cancel_probability)).astype(int)
    bookings["completed"] = 1 - bookings.noshow - bookings.early_cancel
    bookings["revenue"] = (bookings.completed *
                           np.array([PRICE[category] for category in bookings.service_cat]) *
                           rng.lognormal(0, .25, n_bookings))
    return bookings


ab = simulate_ab()
print("A/B data:", ab.shape, "clients:", ab.client_id.nunique())

# SRM check: compare client allocations with the expected 50/50 split.
counts = ab.groupby("arm").client_id.nunique().reindex([0, 1], fill_value=0)
if (counts == 0).any():
    raise ValueError("SRM check requires clients in both experiment arms")
chi2, p_srm = stats.chisquare(counts.to_numpy())
print(counts.to_dict(), f"SRM p = {p_srm:.3f}", "-> OK" if p_srm > 0.001 else "-> SRM ALARM")

# Balance diagnostics (standardized mean differences) at the client level.
cl = ab.drop_duplicates("client_id")


def smd(values, arm):
    treated = values[arm == 1]
    control = values[arm == 0]
    if treated.empty or control.empty:
        return np.nan
    pooled_sd = np.sqrt((treated.var() + control.var()) / 2)
    if not np.isfinite(pooled_sd) or pooled_sd == 0:
        return 0.0 if treated.mean() == control.mean() else np.nan
    return (treated.mean() - control.mean()) / pooled_sd


history = cl.pre_ns.notna()
balance = {
    "is_new": smd(cl.is_new.astype(float), cl.arm),
    "pre_ns": smd(cl.loc[history, "pre_ns"], cl.loc[history, "arm"]),
    "k_pre": smd(cl.k_pre.astype(float), cl.arm),
}
print(pd.Series(balance).round(3))  # target: absolute SMD below 0.1

# Cluster-robust linear probability model, with standard errors clustered by client.
model = smf.ols("noshow ~ arm", ab).fit(cov_type="cluster", cov_kwds={"groups": ab.client_id})
print(model.summary().tables[1])

# Welch test on client-level no-show rates.
client_rates = (ab.groupby(["client_id", "arm"])
                .agg(ns=("noshow", "sum"), n=("noshow", "size")).reset_index())
client_rates["rate"] = client_rates.ns / client_rates.n
t_stat, p_value = stats.ttest_ind(client_rates.loc[client_rates.arm == 1, "rate"],
                                  client_rates.loc[client_rates.arm == 0, "rate"],
                                  equal_var=False)
print(f"Welch t = {t_stat:.2f}, p = {p_value:.4f}")


def boot_rd(client_data, B=2000):
    """Client bootstrap CI for the booking-level risk difference."""
    _require_positive_int(B, "B")
    treated = client_data.loc[client_data.arm == 1]
    control = client_data.loc[client_data.arm == 0]
    if treated.empty or control.empty:
        raise ValueError("Bootstrap requires observations in both experiment arms")
    estimates = np.empty(B)
    for i in range(B):
        treated_idx = rng.integers(0, len(treated), len(treated))
        control_idx = rng.integers(0, len(control), len(control))
        estimates[i] = (treated.ns.to_numpy()[treated_idx].sum() /
                        treated.n.to_numpy()[treated_idx].sum() -
                        control.ns.to_numpy()[control_idx].sum() /
                        control.n.to_numpy()[control_idx].sum())
    return np.percentile(estimates, [2.5, 97.5])


print("bootstrap 95% CI for risk difference:", boot_rd(client_rates).round(4))

# Guardrails: early cancellation and revenue, with client-clustered standard errors.
for outcome in ("early_cancel", "revenue"):
    guardrail = smf.ols(f"{outcome} ~ arm", ab).fit(
        cov_type="cluster", cov_kwds={"groups": ab.client_id})
    print(outcome, round(guardrail.params["arm"], 4),
          guardrail.conf_int().loc["arm"].round(4).tolist())

# %% [markdown]
# ## 4. Difference-in-differences for the loyalty launch

# %%
vis = tx.loc[tx.status == "completed"].copy()  # walk-ins included for visit-level outcomes
vis["week"] = vis.appt_date.dt.to_period("W").dt.start_time
vis["treated"] = (vis.region == "Coimbatore").astype(int)
vis["post"] = (vis.week >= LAUNCH).astype(int)

panel = (vis.groupby(["outlet_id", "treated", "week", "post"])
         .agg(rev_pv=("revenue", "mean"), visits=("revenue", "size")).reset_index())
panel["log_rev"] = np.log(panel.rev_pv)
panel["t"] = (panel.week - panel.week.min()).dt.days // 7

# Naive before/after comparison in treated outlets, restricted to the recent quarter.
recent_treated = panel[(panel.treated == 1) & (panel.week >= "2026-04-01")]
naive = (recent_treated.loc[recent_treated.post == 1, "rev_pv"].mean() -
         recent_treated.loc[recent_treated.post == 0, "rev_pv"].mean())
print("naive before/after (treated only):", round(naive, 1))

# Two-way fixed-effects DiD, clustered by outlet.
did = smf.ols("rev_pv ~ treated:post + C(outlet_id) + C(week)", panel).fit(
    cov_type="cluster", cov_kwds={"groups": panel.outlet_id})
print("DiD (Rs):", round(did.params["treated:post"], 1),
      did.conf_int().loc["treated:post"].round(1).tolist())
did_log = smf.ols("log_rev ~ treated:post + C(outlet_id) + C(week)", panel).fit(
    cov_type="cluster", cov_kwds={"groups": panel.outlet_id})
print("DiD (% effect, log-point approximation):", round(100 * did_log.params["treated:post"], 2))


def did_2x2(panel_data, B=2000):
    """Outlet bootstrap CI for a collapsed two-period, two-group DiD."""
    _require_positive_int(B, "B")
    required = {"outlet_id", "treated", "post", "rev_pv"}
    missing = required.difference(panel_data.columns)
    if missing:
        raise ValueError(f"did_2x2() requires columns: {', '.join(sorted(missing))}")
    outlet_period = (panel_data.groupby(["outlet_id", "treated", "post"])
                     .rev_pv.mean().unstack("post"))
    if 0 not in outlet_period.columns or 1 not in outlet_period.columns:
        raise ValueError("DiD bootstrap requires observations in both pre and post periods")
    outlet_period = outlet_period.dropna(subset=[0, 1]).reset_index()
    outlet_period["change"] = outlet_period[1] - outlet_period[0]
    treated = outlet_period.loc[outlet_period.treated == 1, "change"].to_numpy()
    control = outlet_period.loc[outlet_period.treated == 0, "change"].to_numpy()
    if len(treated) == 0 or len(control) == 0:
        raise ValueError("DiD bootstrap requires outlets in both treatment groups")
    estimate = treated.mean() - control.mean()
    bootstrap = [rng.choice(treated, len(treated)).mean() -
                 rng.choice(control, len(control)).mean() for _ in range(B)]
    return estimate, np.percentile(bootstrap, [2.5, 97.5])


estimate, ci = did_2x2(panel)
print(f"outlet-bootstrap DiD: {estimate:.1f}, CI {ci.round(1)}")

# Parallel-trends diagnostics: event study and pre-period differential slope test.
panel["rel_bin"] = ((panel.week - LAUNCH).dt.days // 7 // 4).astype(int)
event_study = smf.ols(
    "rev_pv ~ treated:C(rel_bin, Treatment(reference=-1)) + C(outlet_id) + C(week)",
    panel,
).fit(cov_type="cluster", cov_kwds={"groups": panel.outlet_id})
event_coefs = event_study.params.filter(like="treated:")
print(event_coefs.round(1))  # pre-launch coefficients should be near zero

pre_period = panel.loc[panel.post == 0]
pretrend = smf.ols("rev_pv ~ treated:t + C(outlet_id) + C(week)", pre_period).fit(
    cov_type="cluster", cov_kwds={"groups": pre_period.outlet_id})
print("pre-trend slope (Rs/week):", round(pretrend.params["treated:t"], 2),
      "p =", round(pretrend.pvalues["treated:t"], 3))
# With only 22 outlets, failure to reject a pre-trend is not proof of parallel trends.

# %% [markdown]
# ## 5. Segmentation

# %%
# A/B segment risk differences with client-clustered standard errors and BH correction.
segment_rows = []
for column in ["channel", "is_new", "service_cat", "tier", "weekend", "stylist_band"]:
    for level, subset in ab.groupby(column):
        if subset.arm.nunique() < 2 or len(subset) < 300:
            continue
        result = smf.ols("noshow ~ arm", subset).fit(
            cov_type="cluster", cov_kwds={"groups": subset.client_id})
        low, high = result.conf_int().loc["arm"]
        segment_rows.append((column, level, len(subset), result.params["arm"],
                             low, high, result.pvalues["arm"]))
segments = pd.DataFrame(segment_rows,
                        columns=["segment", "level", "n", "effect", "lo", "hi", "p"])
if not segments.empty:
    segments["p_bh"] = multipletests(segments.p, method="fdr_bh")[1]
    print(segments.round(3).sort_values("effect"))
else:
    print("No segments met the minimum sample-size and arm-coverage requirements.")

# DiD by service category, collapsed to outlet-week-category means.
category_panel = (vis.groupby(["outlet_id", "treated", "week", "post", "service_cat"])
                  .revenue.mean().rename("rev_pv").reset_index())
for category, subset in category_panel.groupby("service_cat"):
    try:
        category_estimate, category_ci = did_2x2(subset, B=500)
    except ValueError as error:
        print(f"{category:8s} DiD unavailable: {error}")
        continue
    print(f"{category:8s} DiD {category_estimate:8.1f}  CI {category_ci.round(0)}")

# %% [markdown]
# ## 6. CUPED and regression adjustment

# %%
client = (ab.groupby("client_id")
          .agg(y=("noshow", "mean"), arm=("arm", "first"),
               x=("pre_ns", "first"), outlet=("outlet_id", "first")).reset_index())
client["has_hist"] = client.x.notna().astype(int)
pre_mean = client.x.mean()
if pd.isna(pre_mean):
    pre_mean = 0.0
client["x_f"] = client.x.fillna(pre_mean)

x_variance = client.x_f.var()
if not np.isfinite(x_variance) or x_variance == 0:
    theta = 0.0
else:
    theta = np.cov(client.y, client.x_f)[0, 1] / x_variance
client["y_cuped"] = client.y - theta * (client.x_f - client.x_f.mean())


def se_diff(outcome, arm):
    """Unadjusted independent-arm standard error for a client-level mean difference."""
    treated = outcome[arm == 1]
    control = outcome[arm == 0]
    if treated.empty or control.empty:
        raise ValueError("Standard error requires observations in both experiment arms")
    return np.sqrt(treated.var() / len(treated) + control.var() / len(control))


se_raw, se_cuped = se_diff(client.y, client.arm), se_diff(client.y_cuped, client.arm)
variance_ratio = (se_cuped / se_raw) ** 2 if se_raw > 0 else np.nan
base_weeks = 6.0
print(f"theta={theta:.3f}  variance ratio={variance_ratio:.3f}")
print(f"estimated test length: {base_weeks:.1f} wk -> {base_weeks * variance_ratio:.1f} wk "
      f"(saves ~{(1 - variance_ratio) * base_weeks * 7:.0f} days)")

# Regression adjustment: CUPED covariate, history indicator, and outlet fixed effects.
regression_adjusted = smf.ols("y ~ arm + x_f + has_hist + C(outlet)", client).fit(cov_type="HC1")
print("RA effect:", round(regression_adjusted.params["arm"], 4),
      regression_adjusted.conf_int().loc["arm"].round(4).tolist())

# Revenue per visit can be analyzed similarly when a pre-period revenue covariate is available.
