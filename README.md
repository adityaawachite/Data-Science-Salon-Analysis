# Salon Experiment & Causal Analysis

A reproducible data science and causal inference portfolio project covering experiment design, A/B testing, and difference-in-differences for a simulated Coimbatore salon and spa chain with **22 outlets** and approximately **300,000 appointment rows**.

## Data and scope

The script generates synthetic data locally; it does not read or require private customer data. The simulation includes four realistic data issues: no-shows recorded as cancellations, inconsistent service names, walk-ins without client IDs, and seasonality. The planted A/B and loyalty-program effects are illustrative, so results from this simulation are not empirical findings about a real business.

## Files

- `salon_analysis.py` — end-to-end Python analysis script, with notebook-style cell markers.
- `README.md` — project overview and run instructions.
- `.gitignore` and `LICENSE` — repository configuration and license.

## Requirements and run

Python 3.9 or later and the standard scientific Python packages are sufficient:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install numpy pandas scipy statsmodels
python salon_analysis.py
```

The script has no command-line options and runs the full simulation and analysis when invoked with `python salon_analysis.py`. It uses a fixed random seed (`42`) for reproducibility. Jupytext is optional if you want to convert the cell-marked script to a notebook; it is not required to run the script.

## Analysis workflow

1. Estimate sample size for a 14% baseline no-show rate and a 2 percentage-point minimum detectable effect, with a design-effect adjustment.
2. Simulate appointment transactions, classify cancellation timing, normalize service labels, and report walk-in prevalence.
3. Simulate a client-randomized A/B test and check sample-ratio mismatch (SRM) and baseline balance.
4. Estimate the no-show effect with a client-clustered linear probability model, a Welch test on client-level rates, and a client bootstrap confidence interval; report early cancellation and revenue guardrails.
5. Estimate the loyalty launch effect with two-way fixed-effects difference-in-differences (DiD), outlet-bootstrap intervals, an event study, and a pre-period slope diagnostic.
6. Explore A/B segments with Benjamini–Hochberg correction and estimate CUPED variance reduction and indicative test-duration savings.

## Interpretation and limitations

- The cancellation-to-no-show classification uses a 30-minute threshold; the script also reports sensitivity at 0- and 60-minute thresholds. This is a modeling assumption, not ground truth.
- Walk-ins remain in visit-level revenue analyses but are excluded from client-level and no-show measures because they have no client ID.
- Service-label mapping is rule-based and should be reviewed before applying it to real data.
- Only 22 outlets are simulated. Outlet-clustered inference and bootstrap intervals can be imprecise with few clusters; the pre-trend diagnostic has limited power and cannot prove the parallel-trends assumption.
- Segment estimates are exploratory. Multiple-testing correction does not replace adequate segment-level power or a prespecified analysis plan.
- CUPED duration savings are an illustrative variance-ratio calculation based on this simulated sample, not a forecast for a production experiment.

To analyze real data, adapt `simulate_transactions()` and `simulate_ab()` in `salon_analysis.py` to load and validate the relevant extracts. Preserve appropriate consent, privacy, and access controls; the repository contains no real customer data.
