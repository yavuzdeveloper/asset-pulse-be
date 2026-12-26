from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet


ROOT_DIR = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = (
    ROOT_DIR
    / "models"
    / "tft_relative"
    / "best-tft-relative-epoch=08-val_loss=0.009582.ckpt"
)

FEATURES = [
    "high_rel",
    "low_rel",
    "return_1d",
    "return_5d",
    "ma_7_rel",
    "ma_14_rel",
    "ma_30_rel",
    "volatility_7",
    "rsi_14",
    "macd_rel",
    "macd_signal_rel",
    "macd_histogram_rel",
    "bb_upper_rel",
    "bb_lower_rel",
    "bb_width",
    "momentum_3",
    "momentum_5",
    "momentum_10",
    "daily_range_percent",
    "atr_14_rel",
]

_encoder_model = None
_dataset_parameters = None


def _load_model():
    global _encoder_model, _dataset_parameters

    if _encoder_model is None:
        if not CHECKPOINT_PATH.exists():
            raise FileNotFoundError(
                f"TFT checkpoint bulunamadı: {CHECKPOINT_PATH}"
            )

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=False,
        )

        _dataset_parameters = checkpoint["dataset_parameters"]

        _encoder_model = TemporalFusionTransformer.load_from_checkpoint(
            str(CHECKPOINT_PATH),
            map_location="cpu",
        )
        _encoder_model.eval()

    return _encoder_model, _dataset_parameters


def _prepare_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()

    required = {"date", "close", "high", "low"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Altın verisinde eksik kolonlar: {sorted(missing)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for column in ["close", "high", "low"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = (
        df.dropna(subset=["date", "close", "high", "low"])
        .sort_values("date")
        .drop_duplicates(subset=["date"], keep="last")
        .reset_index(drop=True)
    )

    close = df["close"]
    high = df["high"]
    low = df["low"]

    df["return_1d"] = close.pct_change()
    df["return_5d"] = close.pct_change(5)

    ma_7 = close.rolling(7).mean()
    ma_14 = close.rolling(14).mean()
    ma_30 = close.rolling(30).mean()

    df["volatility_7"] = df["return_1d"].rolling(7).std()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(
        alpha=1 / 14, min_periods=14, adjust=False
    ).mean()
    avg_loss = loss.ewm(
        alpha=1 / 14, min_periods=14, adjust=False
    ).mean()
    rs = avg_gain / avg_loss
    df["rsi_14"] = 100 - (100 / (1 + rs))

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26
    macd_signal = macd.ewm(span=9, adjust=False).mean()

    middle = close.rolling(20).mean()
    std = close.rolling(20).std()
    bb_upper = middle + 2 * std
    bb_lower = middle - 2 * std

    df["high_rel"] = high / close - 1
    df["low_rel"] = low / close - 1
    df["ma_7_rel"] = close / ma_7 - 1
    df["ma_14_rel"] = close / ma_14 - 1
    df["ma_30_rel"] = close / ma_30 - 1
    df["macd_rel"] = macd / close
    df["macd_signal_rel"] = macd_signal / close
    df["macd_histogram_rel"] = (macd - macd_signal) / close
    df["bb_upper_rel"] = bb_upper / close - 1
    df["bb_lower_rel"] = bb_lower / close - 1
    df["bb_width"] = (bb_upper - bb_lower) / middle

    df["momentum_3"] = close.pct_change(3)
    df["momentum_5"] = close.pct_change(5)
    df["momentum_10"] = close.pct_change(10)
    df["daily_range_percent"] = (high - low) / close

    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_14 = true_range.rolling(14).mean()
    df["atr_14_rel"] = atr_14 / close

    df["target"] = close.pct_change()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=FEATURES + ["target"]).copy()

    # Eğitim veri setindeki gibi sıfırdan başlayan kesintisiz indeks.
    df["time_idx"] = np.arange(len(df), dtype=np.int64)
    df["series_id"] = "gold"

    return df.reset_index(drop=True)


def predict_tft(raw_df: pd.DataFrame, forecast_dates) -> list[float]:
    """
    Son tarihsel veriden sonraki 7 işlem günü için TFT kapanış tahmini üretir.
    Dönen liste, forecast_dates sırasıyla 7 kapanış fiyatı içerir.
    """
    if len(forecast_dates) != 7:
        raise ValueError("TFT tahmini için tam olarak 7 tarih gerekli.")

    model, dataset_parameters = _load_model()
    historical = _prepare_features(raw_df)

    if len(historical) < 60:
        raise ValueError(
            f"TFT için en az 60 geçerli tarihsel satır gerekli; "
            f"mevcut: {len(historical)}"
        )

    history = historical.tail(60).copy()
    last_close = float(history.iloc[-1]["close"])
    last_time_idx = int(history.iloc[-1]["time_idx"])

    future_rows = []
    for offset, forecast_date in enumerate(forecast_dates, start=1):
        row = {
            "date": pd.Timestamp(forecast_date),
            "time_idx": last_time_idx + offset,
            "series_id": "gold",
            "close": last_close,
            "target": float(history.iloc[-1]["target"]),
        }
        # Gelecek d?nem ?zellikleri bilinmedi?inden son g?zlemi ta??.
        # TFT'nin decoder girdisinde NaN olu?mas?n? ?nler.
        for feature in FEATURES:
            row[feature] = float(history.iloc[-1][feature])
        future_rows.append(row)

    prediction_data = pd.concat(
        [history, pd.DataFrame(future_rows)],
        ignore_index=True,
    )

    prediction_dataset = TimeSeriesDataSet.from_parameters(
        dataset_parameters,
        prediction_data,
        predict=True,
        stop_randomization=True,
    )

    prediction_loader = prediction_dataset.to_dataloader(
        train=False,
        batch_size=1,
        num_workers=0,
    )

    with torch.no_grad():
        prediction = model.predict(
            prediction_loader,
            mode="prediction",
        )

    if hasattr(prediction, "output"):
        prediction = prediction.output

    predicted_returns = (
        prediction.detach().cpu().numpy().reshape(-1)
    )

    if len(predicted_returns) != 7:
        raise ValueError(
            f"TFT 7 yerine {len(predicted_returns)} tahmin döndürdü."
        )

    if not np.isfinite(predicted_returns).all():
        raise ValueError("TFT tahminlerinde geçersiz sayısal değer var.")

    predicted_prices = last_close * np.cumprod(1 + predicted_returns)

    return [round(float(price), 2) for price in predicted_prices]
