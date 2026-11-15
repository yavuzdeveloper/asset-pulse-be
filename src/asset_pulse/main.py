import joblib
import pandas as pd
import csv
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from asset_pulse.forecast import generate_forecast


app = FastAPI(
    title="AssetPulse API",
    description="Real-time Asset Intelligence Platform",
    version="1.0.0"
)


# Next.js frontend will run on http://localhost:3000, so we allow CORS for that origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "Welcome to AssetPulse API",
        "status": "running"
    }


# Metals endpoint
@app.get("/metals")
def get_metals():
    return {
        "metals": [
            {
                "symbol": "XAU",
                "name": "Gold",
                "price": 3985.50,
                "currency": "USD",
                "change_percent": 1.25
            },
            {
                "symbol": "XAG",
                "name": "Silver",
                "price": 48.75,
                "currency": "USD",
                "change_percent": -0.65
            }
        ]
    }


# XAUS API gold and silver spot prices
@app.get("/metals/spot")
def get_metals_spot():
    try:
        response = httpx.get(
            "https://xaus.com/api/v1/spot",
            timeout=10
        )
        response.raise_for_status()

        data = response.json()

        return {
            "gold": {
                "price": data["spot_usd_oz"],
                "currency": "USD",
                "unit": "troy_oz"
            },
            "silver": {
                "price": data["silver_usd_oz"],
                "currency": "USD",
                "unit": "troy_oz"
            },
            "updated_at": data["updated_at"]
        }

    except (httpx.HTTPError, KeyError, TypeError) as error:
        raise HTTPException(
            status_code=502,
            detail=f"Could not retrieve metal prices: {error}"
        )


# Gold 5 years data
@app.get("/metals/gold/history")
def get_gold_history():
    project_root = Path(__file__).resolve().parents[2]
    csv_file = project_root / "data" / "raw" / "gold_daily.csv"

    if not csv_file.exists():
        raise HTTPException(
            status_code=404,
            detail="Gold historical data not found"
        )

    with csv_file.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        prices = [
            {
                "date": row["date"],
                "close": float(row["close"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
            }
            for row in reader
        ]

    if not prices:
        raise HTTPException(
            status_code=404,
            detail="Gold historical data is empty"
        )

    return {
        "symbol": "XAU",
        "currency": "USD",
        "unit": "troy_oz",
        "prices": prices
    }


# Experimental ML gold OHLC forecast
@app.get("/ml/forecast")
def get_gold_forecast():
    project_root = Path(__file__).resolve().parents[2]

    data_path = project_root / "data" / "raw" / "gold_daily.csv"
    model_dir = project_root / "models"

    model_files = {
        "high": model_dir / "xgboost_high.joblib",
        "low": model_dir / "xgboost_low.joblib",
        "close": model_dir / "xgboost_close.joblib",
    }

    if not data_path.exists():
        raise HTTPException(status_code=404, detail="Gold data not found")

    for name, path in model_files.items():
        if not path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"{name.capitalize()} model not found: {path.name}"
            )

    try:
        df = pd.read_csv(data_path)

        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)

        # Feature engineering (must match training features)
        df["return_1d"] = df["close"].pct_change()
        df["return_5d"] = df["close"].pct_change(5)

        df["ma_7"] = df["close"].rolling(7).mean()
        df["ma_14"] = df["close"].rolling(14).mean()
        df["ma_30"] = df["close"].rolling(30).mean()

        df["volatility_7"] = df["return_1d"].rolling(7).std()

        features = [
            "close",
            "high",
            "low",
            "return_1d",
            "return_5d",
            "ma_7",
            "ma_14",
            "ma_30",
            "volatility_7",
        ]

        latest = df.dropna(subset=features).tail(1)

        if latest.empty:
            raise HTTPException(
                status_code=422,
                detail="Not enough historical data for prediction"
            )

        X_latest = latest[features]

        last_close = float(latest["close"].iloc[0])
        last_high = float(latest["high"].iloc[0])
        last_low = float(latest["low"].iloc[0])

        # Load all three models
        models = {
            name: joblib.load(path)
            for name, path in model_files.items()
        }

        # Predict percentage changes and convert them to prices
        forecasts = {}

        for name, model in models.items():
            predicted_return = float(model.predict(X_latest)[0])
            predicted_price = last_close * (1 + predicted_return)

            baseline_prices = {
                "high": last_high,
                "low": last_low,
                "close": last_close,
            }

            baseline_price = baseline_prices[name]

            forecasts[name] = {
                "predicted_price": predicted_price,
                "predicted_return_percent": predicted_return * 100,
                "baseline_price": baseline_price,
                "difference_vs_baseline": predicted_price - baseline_price,
            }

        return {
            "symbol": "XAU",
            "currency": "USD",
            "unit": "troy_oz",
            "model": "XGBoost",
            "status": "experimental",
            "horizon": "next_trading_day",
            "last_date": latest["date"].iloc[0].strftime("%Y-%m-%d"),
            "last_close": last_close,
            "forecasts": forecasts,
            "warning": (
                "Experimental model predictions. "
                "Low and Close models currently underperform the baseline. "
                "Not financial advice."
            ),
        }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Forecast generation failed: {error}"
        )
    
# Experimental 7-day gold forecast
@app.get("/ml/forecast/7-days")
def get_gold_7_day_forecast():
    try:
        return generate_forecast()

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"7-day forecast generation failed: {error}"
        )
