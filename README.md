# SSE 50 ETF Volatility Forecasting and Options Trading

This project first forecasts the realized volatility of the SSE 50 ETF (510050) over the next ten valid one-minute returns. The trading strategy then compares the annualized forecast with the implied volatility of near-month ETF options to generate trading signals and uses the underlying ETF to dynamically hedge the resulting option positions’ delta exposure. The backtest compares strategy performance with and without ETF short selling.

## Data

All four CSVs contain one-minute market data and sit alongside the notebooks and Python modules.

| File | Description |
| --- | --- |
| [50ETF_510050_1min_202501.csv](50ETF_510050_1min_202501.csv) | January 2025 SSE 50 ETF one-minute market data for model training and validation. |
| [50ETF_510050_1min_202502.csv](50ETF_510050_1min_202502.csv) | February 2025 SSE 50 ETF one-minute market data for forecasting and hedging. |
| [50ETF_options_1min_202501.csv](50ETF_options_1min_202501.csv) | January 2025 SSE 50 ETF option one-minute market data for pricing analysis. |
| [50ETF_options_1min_202502.csv](50ETF_options_1min_202502.csv) | February 2025 SSE 50 ETF option one-minute market data for the backtest. |

## Code files

The notebooks contain the research, implementation, and reporting workflow. The three Python modules package reusable functions that are imported by `backtesting.ipynb`.

| File | Purpose |
| --- | --- |
| [volatility_forcasting_model.ipynb](volatility_forcasting_model.ipynb) | Trains and evaluates realized volatility models and selects the final ensemble. |
| [volatility_forcasting.ipynb](volatility_forcasting.ipynb) | Implements and tests the ensemble forecasting pipeline. |
| [option_pricing.ipynb](option_pricing.ipynb) | Estimates implied volatility (IV) and computes option Greeks using Black–Scholes. |
| [volatility_trading.ipynb](volatility_trading.ipynb) | Implements the volatility trading strategy, including contract selection, entry and exit signals, position sizing, and delta hedging. |
| [backtesting.ipynb](backtesting.ipynb) | Imports the Python modules, runs the minute-by-minute backtest, and reports performance and P&L attribution. |

## 1. Realized-volatility forecasting

The forecast target is realized volatility over the next ten valid one-minute log returns. Returns across lunch breaks, overnight gaps, or other gaps longer than one minute are excluded. The persistence baseline uses realized volatility over the latest ten valid one-minute returns as its forecast.

The research notebook compares AR(1)-GARCH and Student-t AR(1)-GJR-GARCH with BiLSTM variants, KNN-based features, LightGBM, MLPs, CNNs, and weighted ensembles. Models were evaluated using validation RMSE and RMSPE. The Weighted GJR + Tuned BiLSTM ensemble was selected because it achieved the lowest validation RMSE (0.086061), with a validation RMSPE of 44.15%. Selection prioritized RMSE and used RMSPE as a complementary measure.

## 2. Trading logic

1. **Forecast and select contracts.** Update the volatility forecast at the first valid minute of each trading day and every ten valid minutes thereafter. Annualize it so it can be compared with option IV. Select standard near-month contracts with a multiplier of 10,000 and consider the closest-to-the-money call and put.
2. **Trade the volatility spread.** Define the spread as annualized forecast volatility minus the option's IV. Buy the option at a spread of at least **+2 percentage points** and sell it at a spread of at most **−2 percentage points**. Among eligible candidates, choose the largest absolute spread. Position sizing accounts for available capital and margin requirements.
3. **Manage Delta with the ETF.** Check the hedge on each eligible minute. The strategy aims to bring normalized net Delta toward zero and rebalances when its absolute value exceeds **0.05**. Orders are subject to ETF lot size, available cash, T+1 sellability, and the short-selling setting. With ETF short selling disabled, initial hedges that require a short ETF position are screened out during contract selection.
4. **Exit or reverse.** Close a long-volatility position when the spread falls to **+0.5 percentage points** or below, and a short-volatility position when it rises to **−0.5 percentage points** or above. Capital and expiry checks can force an exit. The backtest also tests a same-minute reversal on an eligible opposite signal after closing the old option. If the new position passes the funding and Delta checks, it reuses any remaining ETF and trades only the hedge difference. Otherwise, the backtest closes as much of the old hedge as the trading constraints allow.
5. **Record costs and P&L.** Track option and ETF commissions, ETF borrow interest, margin, and cash flows. Report portfolio equity, cumulative returns, and P&L attribution by Delta, Gamma, Theta, and Vega.

## 3. Backtesting results

Both reported runs started with **CNY 1,000,000**. Account-level P&L marks any remaining holdings to the final market prices. The completed-trade count uses the fully closed trade records.

| Metric | ETF short selling not allowed | ETF short selling allowed |
| --- | ---: | ---: |
| Completed trades | 35 | 65 |
| Final equity (CNY) | 997,186.76 | 992,422.86 |
| Gross P&L (CNY) | 1,625.60 | 4,641.50 |
| Total trading cost (CNY) | 4,438.84 | 12,218.64 |
| **Net P&L (CNY)** | **−2,813.24** | **−7,577.14** |
| Cumulative return | −0.28% | −0.76% |
| Maximum drawdown | 0.62% | 0.80% |

Allowing ETF short selling expanded the eligible option universe and changed the hedge execution. The run completed 30 more trades and earned CNY 3,015.90 more before costs, while costs increased by CNY 7,779.80. This left the account with **CNY 4,763.90 more in net losses**. Short puts were the largest loss-making group in the short-enabled run, with a net loss of CNY 4,831.45 across 25 completed trades.

### Running the notebooks

Use the repository root as the working directory. If the backtest uses a machine-specific `data_dir`, update it to point to the CSVs. For these files, the model notebook's February cutoff should match the 2025 data year (`2025-02-01`). The forecasting module expects `models/bilstm.keras` and `models/lstm_scaler.pkl`. Run `python volatility_forcasting.py` from the project directory to generate them from the January ETF data.

Use `trading.allow_etf_short = False` or `True` before running the backtest. Export each run to its own directory to populate the scenario comparison tables.
