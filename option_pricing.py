# %%
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import norm
from scipy.optimize import brentq

# %%
########################
# 1. Option Data Loading
########################
def load_option_data(data, as_of=None):
    # Load option data from DataFrame, CSV file, or multiple CSV files
    if isinstance(data, pd.DataFrame):
        option_data = data.copy()
    elif isinstance(data, (str, Path)):
        option_data = pd.read_csv(data)
    elif isinstance(data, (list, tuple)):
        option_data = pd.concat([pd.read_csv(file) for file in data], ignore_index=True)
    else:
        raise TypeError("data must be a DataFrame, CSV path, or list of CSV paths.")

    # Validate required columns
    required_columns = ["ts_code", "trade_time", "open", "close", "high", "low", "vol", "amount", "oi", "call_put", "exercise_price", "opt_multiplier", "maturity_date"]
    missing_columns = [col for col in required_columns if col not in option_data.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Convert date columns
    for col in ["trade_time", "list_date", "delist_date", "maturity_date"]:
        if col in option_data.columns:
            option_data[col] = pd.to_datetime(option_data[col])

    # Filter data up to the current forecast time
    if as_of is not None:
        option_data = option_data.loc[option_data["trade_time"] <= pd.Timestamp(as_of)]

    # Sort and remove duplicate contract-time observations
    option_data = option_data.sort_values(["trade_time", "ts_code"])
    option_data = option_data.drop_duplicates(subset=["ts_code", "trade_time"], keep="last").reset_index(drop=True)

    return option_data

# %%
#############################
# 2. Option Data Preparation
#############################
def prepare_option_data(option_data, etf_data, expiry_time="15:00:00"):
    # Copy input data
    option_data = option_data.copy()
    etf_data = etf_data.copy()

    # Validate required columns
    required_option_columns = ["ts_code", "trade_time", "close", "call_put", "exercise_price", "opt_multiplier", "maturity_date"]
    required_etf_columns = ["trade_time", "close"]

    if not set(required_option_columns).issubset(option_data.columns):
        raise ValueError(f"Missing option columns: {set(required_option_columns) - set(option_data.columns)}")
    if not set(required_etf_columns).issubset(etf_data.columns):
        raise ValueError(f"Missing ETF columns: {set(required_etf_columns) - set(etf_data.columns)}")

    # Convert timestamps
    option_data["trade_time"] = pd.to_datetime(option_data["trade_time"])
    option_data["maturity_date"] = pd.to_datetime(option_data["maturity_date"])
    etf_data["trade_time"] = pd.to_datetime(etf_data["trade_time"])

    # Merge ETF spot prices at matching timestamps
    etf_prices = etf_data[["trade_time", "close"]].rename(columns={"close": "spot_price"})
    option_data = option_data.merge(etf_prices, on="trade_time", how="left", validate="many_to_one")

    # Calculate time to maturity in years (ACT/365)
    expiry_datetime = option_data["maturity_date"].dt.normalize() + pd.to_timedelta(expiry_time)
    option_data["time_to_maturity"] = (expiry_datetime - option_data["trade_time"]) / pd.Timedelta(days=365)

    # Remove observations with invalid pricing inputs
    option_data = option_data.dropna(subset=["spot_price", "time_to_maturity", "exercise_price", "close"])
    option_data = option_data.loc[(option_data["spot_price"] > 0) & (option_data["exercise_price"] > 0) & (option_data["time_to_maturity"] > 0) & (option_data["close"] > 0)]

    # Sort by timestamp and contract
    option_data = option_data.sort_values(["trade_time", "ts_code"]).reset_index(drop=True)

    return option_data

# %%
#####################
# 3. Implied Volatility
#####################
def bs_price(S, K, T, sigma, rf, q, option_type):
    # Calculate BSM option price
    d1 = (np.log(S / K) + (rf - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "C":
        option_price = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-rf * T) * norm.cdf(d2)
    elif option_type == "P":
        option_price = K * np.exp(-rf * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
    else:
        raise ValueError("option_type must be 'C' or 'P'.")

    return option_price

def calculate_iv(option_price, S, K, T, option_type, rf, q):
    # Return NaN for invalid inputs
    if not np.all(np.isfinite([option_price, S, K, T, rf, q])):
        return np.nan
    if option_price <= 0 or S <= 0 or K <= 0 or T <= 0:
        return np.nan
    if option_type not in ("C", "P"):
        return np.nan

    # Check no-arbitrage price bounds
    discounted_spot = S * np.exp(-q * T)
    discounted_strike = K * np.exp(-rf * T)
    lower_bound = max(0.0, discounted_spot - discounted_strike) if option_type == "C" else max(0.0, discounted_strike - discounted_spot)
    upper_bound = discounted_spot if option_type == "C" else discounted_strike

    if not lower_bound < option_price < upper_bound:
        return np.nan

    # Solve for implied volatility
    def price_difference(sigma):
        theoretical_price = bs_price(S, K, T, sigma, rf, q, option_type)
        price_diff = theoretical_price - option_price
        return price_diff

    try:
        iv = brentq(price_difference, 1e-6, 5.0)
    except ValueError:
        return np.nan

    return iv

# %%
#####################
# 4. Option Greeks
#####################
def calculate_greeks(S, K, T, sigma, rf, q, option_type):
    # Return NaN for invalid inputs
    invalid_greeks = dict.fromkeys(["delta", "gamma", "vega", "theta", "rho"], np.nan)
    if not np.all(np.isfinite([S, K, T, sigma, rf, q])):
        return invalid_greeks
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        return invalid_greeks
    if option_type not in ("C", "P"):
        return invalid_greeks

    # Calculate d1 and d2
    d1 = (np.log(S / K) + (rf - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    # Calculate Gamma and Vega
    gamma = np.exp(-q * T) * norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega = S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)

    # Common component of Theta
    theta_common = -S * np.exp(-q * T) * norm.pdf(d1) * sigma / (2 * np.sqrt(T))

    # Calculate Delta, Theta and Rho
    if option_type == "C":
        delta = np.exp(-q * T) * norm.cdf(d1)
        theta = theta_common - rf * K * np.exp(-rf * T) * norm.cdf(d2) + q * S * np.exp(-q * T) * norm.cdf(d1)
        rho = K * T * np.exp(-rf * T) * norm.cdf(d2)

    elif option_type == "P":
        delta = np.exp(-q * T) * (norm.cdf(d1) - 1)
        theta = theta_common + rf * K * np.exp(-rf * T) * norm.cdf(-d2) - q * S * np.exp(-q * T) * norm.cdf(-d1)
        rho = -K * T * np.exp(-rf * T) * norm.cdf(-d2)

    # Combine Greeks
    greeks = {
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho": rho
    }

    return greeks

# %%
############################
# 5. Option Data Integration
############################
def integrate_option_data(option_data, rf, q):
    option_data = option_data.copy()

    # Calculate implied volatility
    option_data["iv"] = option_data.apply(
        lambda row: calculate_iv(
            option_price=row["close"],
            S=row["spot_price"],
            K=row["exercise_price"],
            T=row["time_to_maturity"],
            option_type=row["call_put"],
            rf=rf,
            q=q
        ), axis=1
    )

    # Calculate Greeks using implied volatility
    greeks = option_data.apply(
        lambda row: calculate_greeks(
            S=row["spot_price"],
            K=row["exercise_price"],
            T=row["time_to_maturity"],
            sigma=row["iv"],
            rf=rf,
            q=q,
            option_type=row["call_put"]
        ), axis=1, result_type="expand"
    )
    option_data[greeks.columns] = greeks

    return option_data


