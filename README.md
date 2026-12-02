# When Does Machine Learning Add Value?

[Read the paper (PDF): *When Does Machine Learning Add Value? A Leakage-Aware Ablation of Momentum and Mean-Reversion Equity Strategies*](paper/AI4TS_AAAI27_Revised.pdf).

The six portfolios are evaluated on the same 417 weekly decisions in 2018–2025. Within each family, ML-only and hybrid reuse the same predictions; the hybrid restricts the eligible set to the economic top 50 before choosing 10 stocks.

| File | Role in the paper |
| --- | --- |
| `acquisition/reconstruct_sp100.py` | Reconstructs the annual candidate lists from the historical LSEG snapshots and changes journal and runs the membership checks. |
| `acquisition/yahoo_price_snapshot.ipynb` | Collects Yahoo price histories and the five follow-up requests that went into the frozen stage-two snapshot. It reads the author's local audit ZIP instead of embedding vendor data in the notebook. |
| `src/backtest.py` | Constructs the 27 momentum and 45 mean-reversion features, fits the three-model ensembles, runs six portfolios and SPY, and exports holdings, weekly returns, diagnostics, cost sensitivity, charts and coverage. |
| `src/final_table2.py` | Computes the nine paired net-return comparisons in the final article using four Newey–West lags, pointwise 95% intervals and one Holm adjustment over all nine tests. |

## Reproduce the final results

Use Python 3.12. From the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/backtest.py data/sp100_yahoo_stage2.zip --output results/full
python src/final_table2.py results/sp100_full_backtest_results.zip --output results/table2_nine_tests.csv
```

Supply the locally held `sp100_yahoo_stage2.zip` in `data/`. The original results bundle also contains that snapshot at `input/sp100_yahoo_stage2.zip`. Its SHA-256 is `5bcb036622b4f3e1e9eb7a60c2078eaea2f4e57b0a2542405106dd1eb300da58`. Use a clean output directory. The saved ZIP, rather than new requests to a vendor, reproduces the historical inputs.

If you already have the paper's original `sp100_full_backtest_results.zip`, pass it directly to `src/final_table2.py` to reproduce Table 2 without retraining the models. The script verifies the seven hybrid comparisons against the backtest and adds two direct comparisons of ML-only and rule-only. It adjusts all nine p-values together. Means, standard errors and confidence bounds in the output are decimal weekly returns; multiply by 100 for the paper's percentage-point units.

For the other tables, the backtest writes `ablation_comparison_metrics.csv` (1), `ablation_ml_diagnostics.csv` (3), `ablation_cost_sensitivity.csv` (4), `calendar_year_metrics.csv` (5), `annual_coverage_and_eligibility.csv` (6) and `stock_selection_frequency.csv` (7). The cumulative return and trading-cost plots use the same weekly series and holdings.

## Inputs and scope

The data-preparation files are optional when starting from the frozen snapshot. For LSEG reconstruction, copy `reconstruct_sp100.py` into a private working folder containing the original audit's `input/` directory and `primary_checks_spec.csv`, then run `python reconstruct_sp100.py` there. For the price notebook, place `sp100_lseg_audit.zip` in the Colab working directory and run the six cells in order. The last cell adds five price queries and saves the backtest input. The historical vendor files are not distributed in this repository. The final sample contains 122 available price histories out of 145 candidate securities. Missing histories are retained in the coverage audit and do not enter the model or the portfolios.
