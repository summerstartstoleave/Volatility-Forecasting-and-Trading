# %%
import numpy as np
import pandas as pd
from pathlib import Path

import joblib
from arch import arch_model
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, LSTM, Bidirectional, Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.regularizers import l2


# %%
#####################
# 1. Data Input
#####################
def load_etf_data(data, as_of=None):
    """Load and prepare historical 1-minute ETF data."""
    # 1. Load data
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    elif isinstance(data, (str, Path)):
        df = pd.read_csv(data)
    elif isinstance(data, (list, tuple)):
        if len(data) == 0:
            raise ValueError("The input file list is empty.")
        df = pd.concat(
            [pd.read_csv(path) for path in data],
            ignore_index=True
        )
    else:
        raise TypeError("Unsupported input data type.")

    # 2. Validate required columns
    required_cols = ["trade_time", "open", "high", "low", "close", "vol"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")

    # 3. Convert trade_time to datetime
    df["trade_time"] = pd.to_datetime(df["trade_time"])

    # 4. Sort chronologically
    df = df.sort_values("trade_time")

    # 5. Remove duplicate timestamps
    df = df.drop_duplicates(subset="trade_time",keep="last")

    # 6. Restrict data to current time t
    if as_of is not None:
        as_of = pd.Timestamp(as_of)
        df = df[df["trade_time"] <= as_of]

    # 7. Reset index
    raw_data = df.reset_index(drop=True)
    if raw_data.empty:
        raise ValueError("No ETF observations available.")

    return raw_data


# %%
#####################
# 2. Data Preparation
#####################
def prepare_data(raw_data, horizon=10):
    """
    Prepare ETF returns, BiLSTM features, and volatility targets.
    Parameters:
        raw_data : 
            Historical 1-minute ETF data from load_raw_data().
        horizon : 
            Number of valid one-minute returns in the forecast horizon.
    Returns: pd.DataFrame: ETF data with returns, features, and volatility targets.
    """
    etf_data = raw_data.copy()

    # 1. Identify consecutive one-minute observations
    is_one_minute = etf_data["trade_time"].diff().eq(pd.Timedelta(minutes=1))

    # 2. Calculate percentage log returns
    # Exclude returns across session boundaries
    etf_data["returns"] = (100 * np.log(etf_data["close"]).diff()).where(is_one_minute)
    squared_returns = etf_data["returns"].pow(2)

    # 3. Calculate Current RV
    # Use the latest ten valid one-minute returns
    current_vol = np.sqrt(squared_returns.dropna().rolling(horizon).sum())
    etf_data["current_vol"] = current_vol.reindex(etf_data.index)

    # 4. Calculate Future RV
    # Use the next ten valid one-minute returns
    valid_squared_returns = squared_returns.dropna()
    future_vol = np.sqrt(valid_squared_returns.shift(-1).rolling(horizon).sum().shift(-(horizon - 1)))
    etf_data["future_vol"] = future_vol.reindex(etf_data.index)

    # 5. Record the end time of each future RV window
    future_end_time = (etf_data.loc[valid_squared_returns.index, "trade_time"].shift(-horizon))
    etf_data["future_end_time"] = (future_end_time.reindex(etf_data.index))

    # 6. Feature engineering
    etf_data["hl_sprd"] = np.log(((etf_data["high"] - etf_data["low"]) / etf_data["close"]).replace(0, np.nan))
    etf_data["co_sprd"] = ((etf_data["close"] - etf_data["open"]) / etf_data["open"])
    etf_data["log_volume"] = np.log1p(etf_data["vol"])

    # 7. Define BiLSTM input features
    features = ["hl_sprd", "co_sprd", "log_volume", "current_vol"]

    return etf_data


# %%
####################
# 3. GJR-GARCH-t Model
####################
def forecast_gjr_garch(etf_data, horizon=10):
    # Use only observed valid returns
    returns = etf_data["returns"].dropna() * 10

    if len(returns) < 30:
        raise ValueError("Not enough valid returns for GJR-GARCH.")

    # Fit AR(1)-GJR-GARCH(1,1,1) with Student-t errors
    model = arch_model(
        returns,
        mean="AR",
        lags=1,
        vol="GARCH",
        p=1,
        o=1,
        q=1,
        dist="t",
        rescale=False
    )

    result = model.fit(disp="off")

    if result.convergence_flag != 0:
        raise RuntimeError(
            "GJR-GARCH optimization failed: "
            f"{result.optimization_result.message}"
        )

    # Forecast the next horizon one-minute returns
    forecast = result.forecast(
        horizon=horizon,
        method="analytic",
        reindex=False
    )

    # Aggregate forecast variance and squared mean
    predicted_vol_garch = np.sqrt((forecast.variance.iloc[-1]+ forecast.mean.iloc[-1].pow(2)).sum()) / 10

    return float(predicted_vol_garch)

# %%

#################
# 4. BiLSTM Data Preparation
#################
# Data for BiLSTM training and validation
def prepare_lstm_train_data(
    etf_data,
    train_end,
    lookback=10,
    train_ratio=0.8
):
    features = ["hl_sprd", "co_sprd", "log_volume", "current_vol"]
    train_end = pd.Timestamp(train_end)
    if lookback < 1:
        raise ValueError("lookback must be at least 1.")
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1.")

    # Restrict observations to the training cutoff
    train_data = (
        etf_data.loc[etf_data["trade_time"] <= train_end]
        .sort_values("trade_time")
        .reset_index(drop=True)
    )

    # Keep observations with finite input features
    valid_features = np.isfinite(train_data[features].to_numpy(dtype=float)).all(axis=1)
    input_data = (train_data.loc[valid_features].reset_index(drop=True))

    # Construct input windows and future RV targets
    x, y, times, target_end_times = [], [], [], []

    for i in range(lookback - 1, len(input_data)):
        window = input_data[features].iloc[
            i - lookback + 1:i + 1
        ]

        target = input_data["future_vol"].iloc[i]
        end_time = input_data["future_end_time"].iloc[i]
        prediction_time = input_data["trade_time"].iloc[i]

        # Exclude unavailable or incomplete targets
        if (
            not np.isfinite(target)
            or pd.isna(end_time)
            or end_time > train_end
        ):
            continue

        x.append(window.to_numpy())
        y.append(target)
        times.append(prediction_time)
        target_end_times.append(end_time)

    if len(x) < 2:
        raise ValueError("Not enough valid BiLSTM samples.")

    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    times = pd.DatetimeIndex(times)
    target_end_times = pd.DatetimeIndex(target_end_times)

    # Split chronologically by prediction time
    split_index = int(len(times) * train_ratio)
    if split_index == 0 or split_index >= len(times):
        raise ValueError("Invalid training/validation split.")
    val_start = times[split_index]

    # Prevent training targets from entering validation
    train_mask = target_end_times < val_start

    # Keep validation targets available by train_end
    val_mask = ((times >= val_start) & (target_end_times <= train_end))

    x_train, y_train = x[train_mask], y[train_mask]
    x_val, y_val = x[val_mask], y[val_mask]

    if len(x_train) == 0 or len(x_val) == 0:
        raise ValueError("Training or validation set is empty.")

    # Fit scaler on training inputs only
    scaler = StandardScaler()
    scaler.fit(x_train.reshape(-1, len(features)))

    # Scale training and validation inputs
    def scale_inputs(x):
        return scaler.transform(x.reshape(-1, len(features))).reshape(x.shape).astype(np.float32)

    x_train = scale_inputs(x_train)
    x_val = scale_inputs(x_val)

    return x_train, y_train, x_val, y_val, scaler


# Data for BiLSTM forecasting
def prepare_lstm_input(
    etf_data,
    scaler,
    lookback=10
):
    features = ["hl_sprd", "co_sprd", "log_volume", "current_vol"]

    # Sort observations chronologically
    input_data = (etf_data.sort_values("trade_time").reset_index(drop=True))

    # Keep observations with finite input features
    valid_features = np.isfinite(input_data[features].to_numpy(dtype=float)).all(axis=1)

    # Require valid features at the latest observation
    if len(input_data) == 0 or not valid_features[-1]:
        raise ValueError("Latest observation has invalid BiLSTM features.")
    valid_data = input_data.loc[valid_features]

    # Select the latest lookback observations
    x = valid_data[features].tail(lookback)

    if len(x) < lookback:
        raise ValueError("Not enough valid observations for BiLSTM.")

    # Apply the fitted training scaler
    x_scaled = scaler.transform(x)

    # Reshape to (samples, timesteps, features)
    x_lstm = x_scaled.reshape(1, lookback, len(features)).astype(np.float32)

    return x_lstm


# %%
##########################################
# 5. BiLSTM Training and Forecasting
##########################################
def train_bilstm(
    x_train,
    y_train,
    x_val,
    y_val,
    scaler,
    units=16,
    dropout=0.0,
    epochs=50,
    batch_size=32
):
    # Create output directory
    model_dir = Path(__file__).resolve().parent / "models" if "__file__" in globals() else Path.cwd() / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    # Reset Keras state and random seed
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)

    # Build BiLSTM model
    model = Sequential([
        Input(shape=(x_train.shape[1], x_train.shape[2])),
        Bidirectional(LSTM(units,kernel_regularizer=l2(1e-5))),
        Dropout(dropout),
        Dense(1,kernel_regularizer=l2(1e-5))
    ])

    # Compile model
    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=[tf.keras.metrics.MeanSquaredError(name="prediction_mse")]
    )

    # Select the best epoch using validation MSE
    callbacks = [
        EarlyStopping(
            monitor="val_prediction_mse",
            mode="min",
            patience=10,
            restore_best_weights=True
        ),
        ModelCheckpoint(
            filepath=str(model_dir / "bilstm.keras"),
            monitor="val_prediction_mse",
            mode="min",
            save_best_only=True
        )
    ]

    # Train with separate validation data
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        callbacks=callbacks,
        verbose=1
    )

    # Save the fitted scaler
    joblib.dump(scaler,model_dir / "lstm_scaler.pkl")

    # Report the best epoch and validation performance
    best_epoch = (np.argmin(history.history["val_prediction_mse"]) + 1)
    best_val_mse = min(history.history["val_prediction_mse"])

    print(f"Best epoch: {best_epoch}")
    print(f"Best validation mse: {best_val_mse:.6f}")
    print(f"Best validation rmse: {np.sqrt(best_val_mse):.6f}")

    return model, history


# Load the saved model and forecast volatility
def forecast_bilstm(etf_data, lookback=10):
    model_dir = Path(__file__).resolve().parent / "models" if "__file__" in globals() else Path.cwd() / "models"

    # Load the best model and its fitted scaler
    model = tf.keras.models.load_model(model_dir / "bilstm.keras")
    scaler = joblib.load(model_dir / "lstm_scaler.pkl")

    # Prepare forecasting input
    x_lstm = prepare_lstm_input(etf_data, scaler, lookback=lookback)

    # Forecast future realized volatility
    predicted_vol_lstm = float(model.predict(x_lstm, verbose=0)[0, 0])

    return predicted_vol_lstm


# %%
#####################
# 6. Ensemble Model
#####################
def forecast_ensemble(data, as_of=None, horizon=10, lookback=10, weight_garch=0.2):
    # etf_data should only contain market data up to the current forecast time to avoid look-ahead bias.
    if not 0 <= weight_garch <= 1:
        raise ValueError("weight_garch must be between 0 and 1.")

    # Load and prepare ETF data
    etf_data = load_etf_data(data, as_of=as_of)
    etf_data = prepare_data(etf_data, horizon=horizon)

    # Forecast realized volatility
    predicted_vol_garch = forecast_gjr_garch(etf_data, horizon=horizon)
    predicted_vol_lstm = forecast_bilstm(etf_data, lookback=lookback)

    # Calculate ensemble forecast
    predicted_vol_ensemble = weight_garch * predicted_vol_garch + (1 - weight_garch) * predicted_vol_lstm

    return predicted_vol_ensemble

# %%
################
# 7. Testing
################
if __name__ == "__main__":
    # Prepare training data
    etf_data = load_etf_data("50ETF_510050_1min_202501.csv")
    etf_data = prepare_data(etf_data)
    train_end = etf_data["trade_time"].max()

    # Train BiLSTM
    x_train, y_train, x_val, y_val, scaler = prepare_lstm_train_data(etf_data, train_end=train_end)
    model, history = train_bilstm(x_train, y_train, x_val, y_val, scaler)

    # Forecast using ensemble model
    predicted_vol_ensemble = forecast_ensemble(etf_data)

    print(f"Ensemble: {predicted_vol_ensemble:.6f}")


