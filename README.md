# Salon Experiment & Causal Analysis

Experiment design, A/B analysis, and difference-in-differences for a
Coimbatore salon & spa chain (22 outlets, about 300k appointment rows).

> **Data status:** the notebook runs on **simulated data** that mimics the
> real schema and its known mess. The numbers in the report are from that
> simulation, to show the pipeline works. Plug in the real extracts via
> the two loader functions before quoting any result.

## What's in here
- `report/Salon_Experiment_Report.docx`: design doc, findings, memo
- `salon_analysis.py` (jupytext notebook): runs top to bottom
- `data/` (gitignored): put real extracts here

## Setup
    python -m venv .venv && source .venv/bin/activate
    pip install pandas numpy scipy statsmodels jupytext
    jupytext --to ipynb salon_analysis.py   # optional

## What it covers
1. Power analysis (14% baseline no-show, 2pp MDE, about 4,700/arm)
2. SRM and balance checks, then t-test, clustered LPM, and bootstrap CIs
3. DiD for last quarter's loyalty launch vs Tiruppur-Pollachi, with
   event-study and pre-trend checks
4. Segment effects (BH-corrected) and CUPED variance reduction

## Data caveats
- **No-shows are logged as cancellations.** I reclassify using cancel
  time vs slot start (30 min cut-off; 0/60 tested).
- **Service names vary by outlet.** Keyword + fuzzy mapping to 5
  categories; "Face Clean-up" is lumped with Facial, which may be wrong.
- **Walk-ins have no client ID** (about 22%). Kept in visit-level
  revenue, excluded from client/no-show metrics.
- **Seasonality** is large; that is why the DiD uses a control region.
- Only 22 outlets, so DiD uses outlet-level bootstrap CIs and the
  parallel-trends test has low power.

## Key takeaways (simulated run)
- Confirmation flow cuts no-shows about 2.3pp; guardrails fine -> **GO**, staged
- Loyalty launch: naive before/after says negative, DiD says about +3% -> **EXTEND**
- CUPED helps little on a binary no-show metric, a lot on revenue per visit
