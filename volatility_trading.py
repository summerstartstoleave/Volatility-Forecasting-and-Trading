# %%
import akshare as ak
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
from copy import deepcopy

from volatility_forcasting import (load_etf_data, forecast_ensemble)
from option_pricing import (load_option_data, prepare_option_data, integrate_option_data)

# %% [markdown]
# # 1. Parameters

# %%
# Trading frequency parameters
forecast_interval = 10
signal_interval = 10
hedge_interval = 1

# Volatility annualization parameters
trading_days = 252
trading_minutes = 240

# Trading signal parameters
entry_threshold = 0.02
exit_threshold = 0.005

# Option selection parameters
multiplier = 10000

# ETF trading constraint
allow_etf_short = False

# Delta hedging parameters
delta_threshold = 0.05
delta_adj_ratio = 0.0 # Fraction of net delta retained after hedging

# Option pricing parameters
rf = 0.02  # Annualized risk-free interest rate
q = 0.0    # Annualized continuous dividend yield

# Capital allocation parameters
initial_capital = 1000000
capital_ratio = 0.2

# Option margin parameters
margin_ratio = 0.12
min_margin_ratio = 0.07

# ETF short-selling margin parameter
etf_margin_ratio = 1.0

# Transaction cost parameters
option_commission = 3.0
etf_commission_rate = 0.00025
etf_min_commission = 5.0
borrow_rate = 0.08

# Cash management parameters
restrict_option_premium = False
restrict_etf_short_proceeds = False

# ETF trading constraints
allow_etf_short = False
enforce_t_plus_one = True
etf_lot_size = 100

# Trading time constraints
entry_cutoff = "14:45"
expiry_cutoff = "14:55"

# %%
# Load trading calendar
def load_trading_dates():
    calendar = ak.tool_trade_date_hist_sina()
    trading_dates = pd.DatetimeIndex(pd.to_datetime(calendar["trade_date"])).sort_values().unique()
    return trading_dates

# %% [markdown]
# # 2. Vol Trading Signal

# %%
########################################
# 2.1 Volatility Forecasting and Alignment
########################################
# Forecast timing
def prepare_forecast_schedule(etf_data):
    data = etf_data.copy()
    data = data.sort_values("trade_time").reset_index(drop=True)

    # Identify valid one-minute observations
    data["is_valid_minute"] = (data["trade_time"].diff() == pd.Timedelta(minutes=1))
    valid_data = data.loc[data["is_valid_minute"]].copy()

    # Identify valid trading dates and minutes within each date
    valid_data["trade_date"] = valid_data["trade_time"].dt.date
    valid_data["minute_count"] = (valid_data.groupby("trade_date").cumcount())

    # Forecast at the first valid minute and every 10 valid minutes
    valid_data["is_forecast_time"] = (valid_data["minute_count"] % forecast_interval == 0)
    forecast_times = valid_data.loc[valid_data["is_forecast_time"], "trade_time"].tolist()

    return forecast_times

# Volatility alignment
def annualize_predicted_vol(predicted_vol):
    # Convert percentage volatility to decimal volatility
    predicted_vol_decimal = predicted_vol / 100

    # Annualize predicted realized volatility
    annualization_factor = np.sqrt(trading_days * trading_minutes / 10)
    annualized_vol = (predicted_vol_decimal * annualization_factor)

    return annualized_vol

# %%
############################
# 2.2. Option Selection
############################
# Check whether the strategy-defined entry or exit cutoff has been reached
def expiry_limit(maturity_date, current_time, trading_dates, cutoff_time):
    current_date = current_time.normalize()
    maturity_date = pd.Timestamp(maturity_date).normalize()

    # Check trading calendar coverage
    if trading_dates.empty or trading_dates.max() < maturity_date:
        warnings.warn("Incomplete trading calendar")
        return True

    # Identify the last holding date
    previous_dates = trading_dates[trading_dates < maturity_date]
    if previous_dates.empty:
        warnings.warn("No trading date before maturity")
        return True

    last_holding_date = previous_dates.max()

    # Check expiry limit
    expiry_limit = (
        (current_date > last_holding_date)
        or (current_date == last_holding_date and current_time.time() >= pd.Timestamp(cutoff_time).time())
    )

    return expiry_limit

# Select Near-month option contracts
def select_near_month_options(option_data, current_time, trading_dates):
    current_date = current_time.normalize()

    # Filter eligible option contracts
    options = option_data.loc[
        (option_data["trade_time"] == current_time) &
        (option_data["list_date"] <= current_date) &
        (option_data["delist_date"] >= current_date) &
        (option_data["maturity_date"] > current_date) &
        (option_data["opt_multiplier"] == multiplier)
    ].copy()

    # Exclude contracts that have reached the entry cutoff
    for maturity_date in options["maturity_date"].unique():
        if expiry_limit(maturity_date, current_time, trading_dates, entry_cutoff):
            options = options.loc[options["maturity_date"] != maturity_date].copy()

    # Select near-month contracts
    near_month_options = options.loc[options["maturity_date"] == options["maturity_date"].min()].copy()

    return near_month_options

# Select ATM call and put options
def select_atm_options(near_options, spot_price):
    options = near_options.copy()
    # Calculate the distance between strike and spot price
    options["strike_distance"] = (options["exercise_price"] - spot_price).abs().round(8)

    # Sort options by strike distance, volume and open interest
    options = options.sort_values(
        ["strike_distance", "vol", "oi"],
        ascending=[True, False, False]
    )

    # Select ATM call and put
    atm_call = options.loc[options["call_put"] == "C"].head(1)
    atm_put = options.loc[options["call_put"] == "P"].head(1)
    atm_options = pd.concat([atm_call, atm_put], ignore_index=True)

    return atm_options

# Calculate IV and Greeks
def option_metrics(options, etf_data, rf, q):
    # Prepare option pricing inputs
    options = prepare_option_data(options, etf_data)
    # Calculate IV and Greeks
    if not options.empty:
        options = integrate_option_data(options, rf, q)

    return options

# Calculate volatility spread
def vol_spread(options, annualized_vol):
    options = options.copy()
    # Calculate volatility spread
    options["vol_spread"] = annualized_vol - options["iv"]

    return options

# %%
###################
# 2.3 Entry signal
###################
def entry_signal(options):
    candidates = options.copy()
    # Remove invalid pricing observations
    candidates = candidates.dropna(subset=["vol_spread", "delta"])

    # Identify long and short volatility signals
    candidates["signal"] = np.select(
        [
            candidates["vol_spread"] >= entry_threshold,
            candidates["vol_spread"] <= -entry_threshold
        ],
        [1, -1],
        default=0
    )

    # Keep valid entry signals
    candidates = candidates.loc[candidates["signal"] != 0].copy()
    # Apply ETF short-selling constraint
    hedge_direction = -candidates["signal"] * candidates["delta"]
    if not allow_etf_short:
        candidates = candidates.loc[hedge_direction >= 0].copy()

    # Select the option with the largest absolute spread
    candidates["abs_spread"] = candidates["vol_spread"].abs()
    entry_option = candidates.sort_values("abs_spread", ascending=False).head(1)

    return entry_option

###################
# 2.4 Exit signal
###################
def exit_signal(spread, signal):
    # Hold the position if the spread is unavailable
    if pd.isna(spread):
        should_exit = False

    # Exit a long volatility position
    elif signal == 1:
        should_exit = spread <= exit_threshold

    # Exit a short volatility position
    elif signal == -1:
        should_exit = spread >= -exit_threshold

    else:
        should_exit = False

    return should_exit

# %% [markdown]
# # 3.Position Management

# %%
####################
# 3.1 Option margin
####################
def initial_margin(option):
    P = option["close"]
    S = option["spot_price"]
    K = option["exercise_price"]
    M = option["opt_multiplier"]
    option_type = option["call_put"]

    # Calculate call option margin
    if option_type == "C":
        otm = max(K - S, 0)
        initial_margin = (P + max(margin_ratio * S - otm, min_margin_ratio * S)) * M

    # Calculate put option margin
    elif option_type == "P":
        otm = max(S - K, 0)
        initial_margin = min(P + max(margin_ratio * S - otm, min_margin_ratio * K), K) * M

    else:
        raise ValueError("Invalid option type")

    return initial_margin

# Round ETF trading quantity toward zero to match the trading lot size.
def round_etf_quantity(etf_quantity):
    rounded_quantity = (int(etf_quantity / etf_lot_size) * etf_lot_size)
    return rounded_quantity

# Limit ETF trading quantity based on short-selling and T+1 constraints.
def limit_etf_quantity(position, etf_adjustment):
    etf_quantity = position["etf_quantity"]
    if etf_adjustment < 0:
        if enforce_t_plus_one:
            sellable_quantity = position["etf_sellable_quantity"]
        else:
            sellable_quantity = max(etf_quantity, 0)

        if not allow_etf_short:
            etf_adjustment = max(etf_adjustment, -sellable_quantity)

    etf_adjustment = round_etf_quantity(etf_adjustment)

    return etf_adjustment

####################
# 3.2 ETF capital
####################
def etf_capital(option):
    S = option["spot_price"]
    M = option["opt_multiplier"]
    delta = option["delta"]
    signal = option["signal"]

    # ETF hedge quantity per option contract
    etf_quantity = -signal * delta * M

    # capital required for a long/short ETF position
    if etf_quantity >= 0:
        capital = etf_quantity * S
    else:
        capital = abs(etf_quantity) * S * etf_margin_ratio

    return capital

# %%
#######################
# 3.3 Transaction cost
#######################
# Option commission
def option_fee(quantity):
    option_comm = abs(quantity) * option_commission
    return option_comm

# ETF commission
def etf_fee(quantity, price):
    # No commission if no trade occurs
    if quantity == 0:
        etf_comm = 0.0
    else:
        trade_value = abs(quantity) * price
        etf_comm = max(trade_value * etf_commission_rate, etf_min_commission)

    return etf_comm

# ETF short-selling borrow cost
def borrow_cost(short_quantity, price, days):
    borrow_interest = (short_quantity * price * borrow_rate * days / 365)

    return borrow_interest

# %%
#####################
# 3.4 Position sizing
#####################
def position_size(option, available_capital):
    P = option["close"]
    S = option["spot_price"]
    M = option["opt_multiplier"]
    delta = option["delta"]
    signal = option["signal"]

    # Calculate capital allocation
    budget = available_capital * capital_ratio

    # Calculate option capital per contract
    if signal == 1:
        option_capital = P * M
    elif signal == -1:
        option_capital = initial_margin(option)
    else:
        raise ValueError("Invalid trading signal")

    # Calculate ETF capital per option contract
    hedge_capital = etf_capital(option)

    # Calculate total capital per option contract
    unit_capital = option_capital + hedge_capital
    # Estimate maximum option quantity before transaction costs
    quantity = max(0, int(budget // unit_capital))

    # Adjust position size for opening transaction costs
    while quantity > 0:
        etf_quantity = -quantity * signal * delta * M
        etf_quantity = round_etf_quantity(etf_quantity)
        option_comm = option_fee(quantity)
        etf_comm = etf_fee(etf_quantity, S)
        total_capital = (quantity * unit_capital + option_comm + etf_comm)
        if total_capital <= budget:
            break

        quantity -= 1

    return quantity


# %%
####################
# 3.5 Open position
####################
def open_position(option, quantity):
    signal = option["signal"]
    M = option["opt_multiplier"]
    S = option["spot_price"]
    delta = option["delta"]

    # Calculate the initial ETF hedge quantity
    etf_quantity = -quantity * signal * delta * M
    etf_quantity = round_etf_quantity(etf_quantity)

    # Initialize separate ETF long and short positions
    etf_long_quantity = max(etf_quantity, 0)
    etf_short_quantity = max(-etf_quantity, 0)

    # Initialize average holding prices
    etf_long_avg_price = S if etf_long_quantity > 0 else 0.0
    etf_short_avg_price = S if etf_short_quantity > 0 else 0.0

    # Initialize ETF sellable and coverable quantities
    etf_sellable_quantity = 0
    etf_today_quantity = 0
    etf_coverable_quantity = 0
    etf_short_today_quantity = 0

    if enforce_t_plus_one:
        etf_today_quantity = etf_long_quantity
        etf_short_today_quantity = etf_short_quantity
    else:
        etf_sellable_quantity = etf_long_quantity
        etf_coverable_quantity = etf_short_quantity

    # pay margin for short option positions and ETF short-selling
    option_margin = (quantity * initial_margin(option) if signal == -1 else 0.0)
    etf_margin = (abs(etf_quantity) * S * etf_margin_ratio if etf_quantity < 0 else 0.0)

    # Calculate opening transaction costs
    option_comm = option_fee(quantity)
    etf_comm = etf_fee(etf_quantity, S)

    # Record position information
    opened_position = {
        "ts_code": option["ts_code"],
        "call_put": option["call_put"],
        "signal": signal,
        "quantity": quantity,
        "multiplier": M,
        "exercise_price": option["exercise_price"],
        "maturity_date": option["maturity_date"],
        "spot_price": S,

        "entry_time": option["trade_time"],
        "entry_price": option["close"],
        "entry_iv": option["iv"],
        "entry_spread": option["vol_spread"],
        "pending_close": False,
        "option_closed": False,
        "option_realized_pnl": 0.0,

        "etf_quantity": etf_quantity,
        "etf_long_quantity": etf_long_quantity,
        "etf_short_quantity": etf_short_quantity,

        "etf_sellable_quantity": etf_sellable_quantity,
        "etf_today_quantity": etf_today_quantity,

        "etf_coverable_quantity": etf_coverable_quantity,
        "etf_short_today_quantity": etf_short_today_quantity,

        "etf_long_avg_price": etf_long_avg_price,
        "etf_short_avg_price": etf_short_avg_price,

        "option_margin": option_margin,
        "etf_margin": etf_margin,
        "last_borrow_time": option["trade_time"],

        "option_comm": option_comm,
        "etf_comm": etf_comm,
        "borrow_interest": 0.0,
        "etf_realized_pnl": 0.0
    }

    return opened_position

# Position Entry
def try_open_position(
    current_time,
    annualized_vol,
    cash,
    etf_data,
    option_data,
    trading_dates,
    direction=None,
    carried_etf_value=0.0,
):
    # Get the ETF price at the signal time
    etf_quote = etf_data.loc[etf_data["trade_time"] == current_time]
    if etf_quote.empty:
        return None

    spot_price = etf_quote.iloc[0]["close"]
    if not np.isfinite(spot_price) or spot_price <= 0:
        return None

    # Select near-month ATM contracts and calculate their option metrics
    near_options = select_near_month_options(option_data, current_time, trading_dates)
    atm_options = select_atm_options(near_options, spot_price)
    candidates = option_metrics(atm_options, etf_data, rf, q)
    if candidates.empty:
        return None

    candidates = vol_spread(candidates, annualized_vol)

    # Restrict reversal candidates to the requested direction
    if direction is not None:
        candidates = candidates.loc[direction * candidates["vol_spread"] >= entry_threshold]

    # Select the entry contract
    entry_option = entry_signal(candidates)
    if entry_option.empty:
        return None

    # Size the position using available cash
    option = entry_option.iloc[0]
    sizing_capital = available_cash(cash, None) + carried_etf_value
    quantity = position_size(option, sizing_capital)
    if quantity <= 0:
        return None

    return open_position(option, quantity)

# Unlock ETF quantities purchased on previous trading days.
def unlock_etf(position):
    if position is not None:
        # Unlock long positions
        position["etf_sellable_quantity"] += position["etf_today_quantity"]
        position["etf_today_quantity"] = 0

        # Unlock short positions
        position["etf_coverable_quantity"] += position["etf_short_today_quantity"]
        position["etf_short_today_quantity"] = 0

    return position

# %%
#####################
# 3.6 Update Position
#####################
# Update current ETF and option market information
def update_position(position, option_data, etf_data,
                    current_time, annualized_vol):

    # Reset quote validity
    position["etf_quote_valid"] = False
    position["quote_valid"] = False
    position["iv_valid"] = False
    position["delta_valid"] = False
    position["current_time"] = current_time

    # Update ETF market price
    etf = etf_data.loc[etf_data["trade_time"] == current_time]

    if not etf.empty:
        S = etf.iloc[0]["close"]
        if np.isfinite(S) and S > 0:
            position["spot_price"] = S
            position["etf_quote_valid"] = True

    # Skip option updates after option closing
    if position["option_closed"]:
        return position

    # Retrieve current option quote
    option = option_data.loc[
        (option_data["ts_code"] == position["ts_code"])
        & (option_data["trade_time"] == current_time)
    ].copy()

    if option.empty:
        return position

    # Update option price independently
    P = option.iloc[0]["close"]
    if not np.isfinite(P) or P <= 0:
        return position

    position["current_price"] = P
    position["quote_valid"] = True

    # Calculate option metrics using valid ETF quotes
    if not position["etf_quote_valid"]:
        return position

    option = option_metrics(option, etf_data, rf, q)

    if option.empty:
        return position

    option = vol_spread(option, annualized_vol).iloc[0]

    # Update IV, Greeks and volatility spread
    position.update({
        "current_iv": option["iv"],
        "current_spread": option["vol_spread"],
        "time_to_maturity": option["time_to_maturity"],

        "delta": option["delta"],
        "gamma": option["gamma"],
        "vega": option["vega"],
        "theta": option["theta"],
        "rho": option["rho"],

        "iv_valid": np.isfinite(option["iv"]),
        "delta_valid": np.isfinite(option["delta"])
    })

    return position

# %% [markdown]
# # 4. Dynamic Delta Hedging

# %%
#####################
# 4.1 Portfolio Delta
#####################
#####################
# 4.1 Portfolio Delta
#####################
def portfolio_delta(position):
    quantity = position["quantity"]
    M = position["multiplier"]
    # Option delta exposure
    option_delta = 0.0
    if not position["option_closed"]:
        option_delta = (position["signal"] * quantity * M * position["delta"])


    etf_delta = position["etf_quantity"]
    net_delta = option_delta + etf_delta
    normalized_delta = net_delta / (quantity * M)

    return net_delta, normalized_delta

# Entry Delta Check
def entry_delta_check(position):
    if not position["delta_valid"]:
        return False

    _, normalized_delta = portfolio_delta(position)
    return (
        np.isfinite(normalized_delta)
        and abs(normalized_delta) <= delta_threshold
    )

####################
# 4.2 Delta Hedging
####################
def delta_hedge(position):
    etf_adjustment = 0.0
    # Skip hedging during the closing process
    if position["pending_close"] or position["option_closed"]:
        return etf_adjustment

    # Check market data validity
    if (
        not position["etf_quote_valid"]
        or not position["quote_valid"]
        or not position["delta_valid"]
    ):
        return etf_adjustment

    net_delta, normalized_delta = portfolio_delta(position)
    if abs(normalized_delta) > delta_threshold:
        target_delta = net_delta * delta_adj_ratio
        etf_adjustment = target_delta - net_delta
        etf_adjustment = limit_etf_quantity(position, etf_adjustment)

    return etf_adjustment

###########################
# 4.3 ETF Position Update
###########################
# Update ETF long and short positions after each hedge adjustment.
def update_etf_position(position, etf_adjustment):
    if etf_adjustment == 0:
        return position

    S = position["spot_price"]

    # Retrieve existing long and short positions
    long_quantity = position["etf_long_quantity"]
    short_quantity = position["etf_short_quantity"]
    long_avg_price = position["etf_long_avg_price"]
    short_avg_price = position["etf_short_avg_price"]

    # Retrieve sellable and locked long quantities
    sellable_quantity = position["etf_sellable_quantity"]
    today_quantity = position["etf_today_quantity"]

    # Retrieve coverable and locked short quantities
    coverable_quantity = position["etf_coverable_quantity"]
    short_today_quantity = position["etf_short_today_quantity"]

    # Initialize realized PnL
    realized_pnl = 0.0

    # Buy ETF
    if etf_adjustment > 0:
        # Cover existing eligible short positions
        cover_quantity = min(etf_adjustment, coverable_quantity)
        realized_pnl += cover_quantity * (short_avg_price - S)
        short_quantity -= cover_quantity
        coverable_quantity -= cover_quantity

        if short_quantity == 0:
            short_avg_price = 0.0

        # Open or increase long positions
        buy_quantity = etf_adjustment - cover_quantity

        if buy_quantity > 0:
            long_avg_price = (long_quantity * long_avg_price + buy_quantity * S) / (long_quantity + buy_quantity)
            long_quantity += buy_quantity

            if enforce_t_plus_one:
                today_quantity += buy_quantity
            else:
                sellable_quantity += buy_quantity

    # Sell ETF
    elif etf_adjustment < 0:
        # Sell existing eligible long positions
        sell_quantity = min(abs(etf_adjustment), sellable_quantity)
        # Calculate additional short-selling quantity
        new_short_quantity = abs(etf_adjustment) - sell_quantity

        if new_short_quantity > 0 and not allow_etf_short:
            raise ValueError("ETF short selling is not allowed.")

        realized_pnl += sell_quantity * (S - long_avg_price)
        long_quantity -= sell_quantity
        sellable_quantity -= sell_quantity

        if long_quantity == 0:
            long_avg_price = 0.0

        # Open or increase short positions
        if new_short_quantity > 0:
            short_avg_price = (short_quantity * short_avg_price + new_short_quantity * S) / (short_quantity + new_short_quantity)
            short_quantity += new_short_quantity

            if enforce_t_plus_one:
                short_today_quantity += new_short_quantity
            else:
                coverable_quantity += new_short_quantity

    # net ETF quantity
    etf_quantity = long_quantity - short_quantity
    # transaction cost
    etf_comm = etf_fee(etf_adjustment, S)

    # Update ETF position
    position.update({
        "etf_quantity": etf_quantity,
        "etf_long_quantity": long_quantity,
        "etf_short_quantity": short_quantity,

        "etf_sellable_quantity": sellable_quantity,
        "etf_today_quantity": today_quantity,

        "etf_coverable_quantity": coverable_quantity,
        "etf_short_today_quantity": short_today_quantity,

        "etf_long_avg_price": long_avg_price,
        "etf_short_avg_price": short_avg_price,

        "etf_realized_pnl": (position["etf_realized_pnl"] + realized_pnl),
        "etf_comm": position["etf_comm"] + etf_comm
    })

    return position

# %% [markdown]
# # 5. Close Position

# %%
# Close all eligible option and ETF positions
def close_position(position, close_etf=True):
    position["pending_close"] = True
    S = position["spot_price"]

    # Close the entire option position
    if not position["option_closed"] and position["quote_valid"]:
        signal = position["signal"]
        quantity = position["quantity"]
        M = position["multiplier"]
        P = position["current_price"]
        option_realized_pnl = (signal * quantity * M * (P - position["entry_price"]))
        position.update({
            "option_realized_pnl": option_realized_pnl,
            "option_comm": position["option_comm"] + option_fee(quantity),
            "option_margin": 0.0,
            "option_closed": True,
            "option_exit_time": position["current_time"],
            "exit_price": P,
            "exit_iv": position["current_iv"] if position["iv_valid"] else np.nan,
            "exit_spread": position["current_spread"] if position["iv_valid"] else np.nan
        })

    if not close_etf:
        return position

    # Skip ETF closing if the current ETF quote is invalid
    if not position["etf_quote_valid"]:
        return position
    # Retrieve eligible ETF closing quantities
    sell_quantity = position["etf_sellable_quantity"]
    cover_quantity = position["etf_coverable_quantity"]

    # realized ETF PnL
    long_pnl = (sell_quantity * (S - position["etf_long_avg_price"]))
    short_pnl = (cover_quantity * (position["etf_short_avg_price"] - S))
    realized_pnl = long_pnl + short_pnl

    # ETF closing commissions
    long_comm = etf_fee(-sell_quantity, S)
    short_comm = etf_fee(cover_quantity, S)

    # Update remaining ETF positions
    position["etf_long_quantity"] -= sell_quantity
    position["etf_short_quantity"] -= cover_quantity
    position["etf_sellable_quantity"] = 0
    position["etf_coverable_quantity"] = 0

    # Reset average prices when positions are fully closed
    if position["etf_long_quantity"] == 0:
        position["etf_long_avg_price"] = 0.0
    if position["etf_short_quantity"] == 0:
        position["etf_short_avg_price"] = 0.0

    # Update net ETF quantity
    position["etf_quantity"] = (position["etf_long_quantity"] - position["etf_short_quantity"])

    # Update realized PnL and transaction costs
    position["etf_realized_pnl"] += realized_pnl
    position["etf_comm"] += long_comm + short_comm

    # Update remaining ETF short margin
    position["etf_margin"] = (position["etf_short_quantity"] * S * etf_margin_ratio)

    return position


# Reverse or Reopen with Existing ETF Inventory
def reverse_position(
    position,
    cash,
    current_time,
    annualized_vol,
    etf_data,
    option_data,
    trading_dates,
    direction=None,
):
    # Require a current ETF quote to value and adjust the hedge
    if not position["etf_quote_valid"]:
        return None

    # Simulate closing the old option while retaining the ETF inventory
    exit_position = deepcopy(position)
    cash_after_exit = cash

    if not position["option_closed"]:
        if not position["quote_valid"]:
            return None
        
        exit_position = close_position(exit_position, close_etf=False)
        if not exit_position["option_closed"]:
            return None

        cash_after_exit += closing_cash_flow(position, exit_position)

    # Use the retained ETF market value for sizing, without adding it to cash
    carried_etf_value = (max(exit_position["etf_quantity"], 0) * exit_position["spot_price"])
    new_position = try_open_position(
        current_time,
        annualized_vol,
        cash_after_exit,
        etf_data,
        option_data,
        trading_dates,
        direction=direction,
        carried_etf_value=carried_etf_value,
    )
    if new_position is None:
        return None

    # Save the new hedge target and calculate the option-only opening cash flow
    target_etf_quantity = new_position["etf_quantity"]
    new_position["etf_quantity"] = 0
    new_position["etf_comm"] = 0.0
    option_cash_flow = opening_cash_flow(new_position)

    # Carry forward the actual ETF inventory, cost basis, and T+1 status
    for field in (
        "etf_quantity",
        "etf_long_quantity",
        "etf_short_quantity",
        "etf_sellable_quantity",
        "etf_today_quantity",
        "etf_coverable_quantity",
        "etf_short_today_quantity",
        "etf_long_avg_price",
        "etf_short_avg_price",
    ):
        new_position[field] = exit_position[field]

    # Allocate ETF PnL accrued before the transfer to the old trade
    _, carried_etf_pnl = unrealized_pnl(exit_position)
    new_position["etf_pnl_at_entry"] = carried_etf_pnl

    # Simulate only the ETF trade needed to reach the new hedge target
    etf_adjustment = target_etf_quantity - new_position["etf_quantity"]
    etf_adjustment = limit_etf_quantity(new_position, etf_adjustment)

    position_before_hedge = deepcopy(new_position)
    new_position = update_etf_position(new_position, etf_adjustment)
    etf_cash_flow = hedging_cash_flow(position_before_hedge, new_position)

    # Check Delta and available cash after the simulated fills
    new_position = update_position(
        new_position,
        option_data,
        etf_data,
        current_time,
        annualized_vol,
    )
    new_position = update_margin(new_position)
    cash_after_entry = cash_after_exit + option_cash_flow + etf_cash_flow

    if not entry_delta_check(new_position):
        return None

    if available_cash(cash_after_entry, new_position) < 0:
        return None

    return exit_position, new_position, cash_after_entry

# Check whether the entire portfolio has been closed
def is_closed(position):
    is_closed = (
        position["option_closed"]
        and position["etf_long_quantity"] == 0
        and position["etf_short_quantity"] == 0
    )

    return is_closed

# Record the final results of a fully closed portfolio
def closed_position(position):
    # Retrieve final portfolio PnL
    gross_pnl, total_cost, net_pnl = portfolio_pnl(position)

    closed_position = {
        "ts_code": position["ts_code"],
        "call_put": position["call_put"],
        "signal": position["signal"],
        "quantity": position["quantity"],
        "multiplier": position["multiplier"],

        "entry_time": position["entry_time"],
        "option_exit_time": position["option_exit_time"],
        "exit_time": position["current_time"],

        "entry_price": position["entry_price"],
        "exit_price": position["exit_price"],

        "entry_iv": position["entry_iv"],
        "exit_iv": position["exit_iv"],

        "entry_spread": position["entry_spread"],
        "exit_spread": position["exit_spread"],

        "option_pnl": position["option_realized_pnl"],
        "etf_pnl": gross_pnl - position["option_realized_pnl"],
        "gross_pnl": gross_pnl,

        "option_comm": position["option_comm"],
        "etf_comm": position["etf_comm"],
        "borrow_interest": position["borrow_interest"],

        "total_cost": total_cost,
        "net_pnl": net_pnl
    }

    return closed_position

# %% [markdown]
# # 6. Risk Management

# %%
########################
# 6.1 Maintenance Margin
########################
# Estimate maintenance margin using current minute prices
# Calculate option maintenance margin
def maintenance_margin(position):
    maintenance_margin = 0.0
    if position["signal"] == -1 and not position["option_closed"]:
        P = position["current_price"]
        S = position["spot_price"]
        K = position["exercise_price"]
        M = position["multiplier"]
        quantity = position["quantity"]
        option_type = position["call_put"]

        if option_type == "C":
            otm = max(K - S, 0)
            maintenance_margin = (P + max(margin_ratio * S - otm, min_margin_ratio * S)) * M * quantity
        elif option_type == "P":
            otm = max(S - K, 0)
            maintenance_margin = min(P + max(margin_ratio * S - otm, min_margin_ratio * K),K) * M * quantity
        else:
            raise ValueError("Invalid option type")

    return maintenance_margin

########################
# 6.2 Margin Update
########################
def update_margin(position):
    # Update option maintenance margin
    if position["option_closed"]:
        option_margin = 0.0
    elif position["quote_valid"] and position["etf_quote_valid"]:
        option_margin = maintenance_margin(position)
    else:
        option_margin = position["option_margin"]

    # Update ETF short margin
    S = position["spot_price"]
    etf_margin = (position["etf_short_quantity"] * S * etf_margin_ratio)

    # Update margin information
    position.update({
        "option_margin": option_margin,
        "etf_margin": etf_margin
    })

    return position

###########################
# 6.3 Borrowing Cost Update
###########################
def update_borrow_cost(position, current_time):
    # Calculate elapsed calendar days
    elapsed_days = (current_time - position["last_borrow_time"]).total_seconds() / 86400

    # Calculate borrowing costs for actual short positions
    borrow_interest = borrow_cost(position["etf_short_quantity"],position["spot_price"],elapsed_days)

    # Accumulate borrowing costs
    position["borrow_interest"] += borrow_interest

    # Update the borrowing cost calculation time
    position["last_borrow_time"] = current_time

    return position

######################
# 6.4 Capital Check
######################
# Check whether available cash is sufficient
def check_capital(position, cash):
    available_capital = available_cash(cash, position)
    capital_sufficient = available_capital >= 0

    return capital_sufficient, available_capital

##################
# 6.5 Expiry Check
##################
def check_expiry(position, current_time, trading_dates):
    expiry_exit = False
    if not position["option_closed"]:
        expiry_exit = expiry_limit(
            position["maturity_date"],
            current_time,
            trading_dates,
            expiry_cutoff
        )

    return expiry_exit

#################
# 6.6 Risk Check
#################
# Check portfolio capital and option expiry risks
def risk_check(position, cash, current_time, trading_dates):
    # Check capital sufficiency
    capital_sufficient, available_capital = check_capital(position, cash)
    
    # Check option expiry risk
    expiry_exit = check_expiry(position, current_time, trading_dates)

    # Determine whether forced closing is required
    force_exit = not capital_sufficient or expiry_exit

    return force_exit, available_capital

# %% [markdown]
# # 7. PnL Calculation and Attribution

# %%
####################
# 7.1 Unrealized PnL
####################
# Calculate unrealized PnL of option and ETF positions
def unrealized_pnl(position):
    option_pnl = 0.0

    if not position["option_closed"]:
        option_pnl = (
            position["signal"]
            * position["quantity"]
            * position["multiplier"]
            * (position["current_price"] - position["entry_price"])
        )

    # ETF long unrealized PnL
    S = position["spot_price"]
    long_pnl = (position["etf_long_quantity"] * (S - position["etf_long_avg_price"]))
    # ETF short unrealized PnL
    short_pnl = (position["etf_short_quantity"] * (position["etf_short_avg_price"] - S))
    etf_pnl = long_pnl + short_pnl

    return option_pnl, etf_pnl

###################
# 7.2 Portfolio PnL
###################
def portfolio_pnl(position):
    option_unrealized_pnl, etf_unrealized_pnl = unrealized_pnl(position)
    option_pnl = position["option_realized_pnl"] + option_unrealized_pnl
    etf_pnl = (position["etf_realized_pnl"] + etf_unrealized_pnl - position.get("etf_pnl_at_entry", 0.0))
    
    gross_pnl = option_pnl + etf_pnl
    total_cost = (position["option_comm"] + position["etf_comm"] + position["borrow_interest"])
    net_pnl = gross_pnl - total_cost

    return gross_pnl, total_cost, net_pnl

####################
# 7.3 Account Equity
####################
# Calculate total account equity at the current time, including net PnL from previously closed positions and the current holding period.
def account_equity(position, trade_history):
    # cumulative net PnL from closed positions
    closed_pnl = sum(trade["net_pnl"] for trade in trade_history)
    # net PnL of the current position
    if position is not None:
        _, _, current_pnl = portfolio_pnl(position)
    else:
        current_pnl = 0.0

    # total account equity
    equity = initial_capital + closed_pnl + current_pnl

    return equity

# %%
########################
# 7.4 PnL Attribution
########################
# Decompose portfolio PnL into Greek exposures and trading costs
def pnl_attribution(previous_position, position):

    # Calculate changes in spot price and time
    dS = position["spot_price"] - previous_position["spot_price"]
    dt = (position["current_time"] - previous_position["current_time"]).total_seconds() / (365 * 24 * 60 * 60)

    # Check ETF quote validity
    spot_valid = (previous_position["etf_quote_valid"] and position["etf_quote_valid"])

    # Initialize Greek PnL components
    delta_pnl = 0.0
    gamma_pnl = 0.0
    theta_pnl = 0.0
    vega_pnl = 0.0

    # ETF delta PnL
    if previous_position["etf_quantity"] != 0:
        if spot_valid:
            delta_pnl = previous_position["etf_quantity"] * dS
        else:
            delta_pnl = np.nan

    # option Greek PnL if the option was still open
    if not previous_position["option_closed"]:
        signal = previous_position["signal"]
        quantity = previous_position["quantity"]
        M = previous_position["multiplier"]
        option_exposure = signal * quantity * M

        # Retrieve previous Greeks
        delta = previous_position.get("delta", np.nan)
        gamma = previous_position.get("gamma", np.nan)
        theta = previous_position.get("theta", np.nan)
        vega = previous_position.get("vega", np.nan)

        # Option delta PnL
        if spot_valid and previous_position["delta_valid"]:
            delta_pnl += option_exposure * delta * dS
        else:
            delta_pnl = np.nan

        # Gamma PnL
        if (
            spot_valid
            and previous_position["iv_valid"]
            and np.isfinite(gamma)
        ):
            gamma_pnl = 0.5 * option_exposure * gamma * dS ** 2
        else:
            gamma_pnl = np.nan

        # Theta PnL
        if previous_position["iv_valid"] and np.isfinite(theta):
            theta_pnl = option_exposure * theta * dt
        else:
            theta_pnl = np.nan

        # Vega PnL
        if (
            previous_position["iv_valid"]
            and position["iv_valid"]
            and np.isfinite(vega)
        ):
            dIV = position["current_iv"] - previous_position["current_iv"]
            vega_pnl = option_exposure * vega * dIV
        else:
            vega_pnl = np.nan

    # actual portfolio PnL
    previous_gross, previous_cost, previous_net = portfolio_pnl(previous_position)
    current_gross, current_cost, current_net = portfolio_pnl(position)

    actual_gross_pnl = current_gross - previous_gross
    actual_net_pnl = current_net - previous_net
    trading_cost = current_cost - previous_cost
    explained_pnl = delta_pnl + gamma_pnl + theta_pnl + vega_pnl
    residual_pnl = actual_gross_pnl - explained_pnl

    # Record PnL attribution
    attribution = {
        "trade_time": position["current_time"],
        "delta_pnl": delta_pnl,
        "gamma_pnl": gamma_pnl,
        "theta_pnl": theta_pnl,
        "vega_pnl": vega_pnl,
        "explained_pnl": explained_pnl,
        "trading_cost": trading_cost,
        "residual_pnl": residual_pnl,
        "actual_gross_pnl": actual_gross_pnl,
        "actual_net_pnl": actual_net_pnl
    }

    return attribution

# %% [markdown]
# # 8. Cash Management

# %%
#######################
# 8.2 Opening Cash Flow
#######################
# Calculate the net cash flow generated by opening option and ETF positions,
# including option premiums, ETF trade value, and opening commissions.
def opening_cash_flow(position):
    signal = position["signal"]
    quantity = position["quantity"]
    M = position["multiplier"]
    P = position["entry_price"]
    S = position["spot_price"]
    etf_quantity = position["etf_quantity"]

    # option cash flow
    option_cf = -signal * quantity * M * P
    # ETF cash flow
    etf_cf = -etf_quantity * S
    # opening transaction costs
    opening_cost = (position["option_comm"] + position["etf_comm"])
    # net opening cash flow
    opening_cf = option_cf + etf_cf - opening_cost

    return opening_cf

###########################
# 8.3 ETF Hedging Cash Flow
###########################
# Calculate cash flow from ETF hedging transactions
def hedging_cash_flow(previous_position, position):
    S = position["spot_price"]

    # actual ETF quantity adjustment
    etf_adjustment = (position["etf_quantity"] - previous_position["etf_quantity"])
    # ETF trading cash flow
    etf_cf = -etf_adjustment * S
    # incremental ETF commissions
    etf_comm = (position["etf_comm"] - previous_position["etf_comm"])

    hedging_cf = etf_cf - etf_comm

    return hedging_cf

#######################
# 8.4 Closing Cash Flow
#######################
# Calculate cash flow from closing transactions
def closing_cash_flow(previous_position, position):
    # option closing cash flow
    option_cf = 0.0

    if previous_position["option_closed"] == False and position["option_closed"] == True:
        signal = previous_position["signal"]
        quantity = previous_position["quantity"]
        M = previous_position["multiplier"]
        P = position["exit_price"]
        option_cf = signal * quantity * M * P

    # ETF closing cash flow
    S = position["spot_price"]
    etf_adjustment = (position["etf_quantity"] - previous_position["etf_quantity"])
    etf_cf = -etf_adjustment * S

    # incremental closing commissions
    option_comm = (position["option_comm"] - previous_position["option_comm"])
    etf_comm = (position["etf_comm"] - previous_position["etf_comm"])
    closing_cost = option_comm + etf_comm
    closing_cf = option_cf + etf_cf - closing_cost

    return closing_cf

##############################
# 8.5 Borrowing Cost Cash Flow
##############################
# Calculate the cash outflow from newly accrued ETF borrowing interest.
def borrowing_cash_flow(previous_position, position):
    borrow_interest = (position["borrow_interest"] - previous_position["borrow_interest"])
    borrowing_cf = -borrow_interest
    
    return borrowing_cf

#####################
# 8.6 Restricted Cash
#####################
# Calculate restricted cash
def restricted_cash(position):
    option_restricted = 0.0
    etf_restricted = 0.0
    if position is not None:
        # Restricted option premium
        if restrict_option_premium:
            if position["signal"] == -1 and not position["option_closed"]:
                option_restricted = (position["quantity"] * position["multiplier"] * position["entry_price"])

        # Restricted ETF short sale proceeds
        if restrict_etf_short_proceeds:
            etf_restricted = (position["etf_short_quantity"] * position["etf_short_avg_price"])

    restricted_cash = option_restricted + etf_restricted

    return restricted_cash

#####################
# 8.7 Available Cash
#####################
def available_cash(cash, position):
    restricted = restricted_cash(position)
    option_margin = 0.0
    etf_margin = 0.0

    if position is not None:
        option_margin = position["option_margin"]
        etf_margin = position["etf_margin"]

    total_margin = option_margin + etf_margin
    available_cash = cash - restricted - total_margin

    return available_cash

################################
# 8.8 Cash-based Account Equity
################################
# Calculate account equity based on cash and market value
def cash_equity(cash, position):
    option_value = 0.0
    etf_value = 0.0
    if position is not None:
        # market value of open option positions
        if not position["option_closed"]:
            option_value = (
                position["signal"]
                * position["quantity"]
                * position["multiplier"]
                * position["current_price"]
            )

        # net market value of ETF positions
        etf_value = (position["etf_quantity"] * position["spot_price"])
        
    cash_equity = cash + option_value + etf_value

    return cash_equity

# %%
#############################
# 8.9 Account Reconciliation
#############################
# Verify the consistency between cash-based and PnL-based account equity.
# Account reconciliation tolerance
equity_tolerance = 1e-6
def reconcile_equity(cash, position, trade_history):
    equity_cash = cash_equity(cash, position)
    equity_pnl = account_equity(position, trade_history)
    equity_difference = equity_cash - equity_pnl
    reconciled = abs(equity_difference) <= equity_tolerance

    return reconciled, equity_difference


