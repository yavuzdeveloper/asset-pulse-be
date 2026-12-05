import joblib
import pandas as pd
import csv
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from asset_pulse.forecast import generate_forecast
from sqlalchemy import text
from asset_pulse.db.session import engine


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
    

# Historical gold prices and saved forecasts
@app.get("/ml/forecasts/history")
def get_forecast_history():
    try:
        with engine.connect() as connection:
            price_rows = connection.execute(
                text("""
                    SELECT
                        p.price_date,
                        p.open,
                        p.high,
                        p.low,
                        p.close
                    FROM price_history p
                    JOIN assets a ON a.id = p.asset_id
                    WHERE a.symbol = 'XAU'
                    ORDER BY p.price_date ASC
                """)
            ).mappings().all()

            forecast_rows = connection.execute(
                text("""
                    SELECT
                        f.target_date,
                        f.horizon_days,
                        f.target_metric,
                        f.predicted_value,
                        f.generated_at,
                        mv.model_name,
                        mv.version
                    FROM forecasts f
                    JOIN assets a ON a.id = f.asset_id
                    JOIN model_versions mv
                        ON mv.id = f.model_version_id
                    WHERE a.symbol = 'XAU'
                    ORDER BY f.generated_at ASC, f.target_date ASC
                """)
            ).mappings().all()

            historical_forecast_rows = connection.execute(
                text("""
                    SELECT DISTINCT ON (
                        f.target_date,
                        f.target_metric
                    )
                        f.target_date,
                        f.horizon_days,
                        f.target_metric,
                        f.predicted_value,
                        f.generated_at,
                        p.close AS actual_close,
                        mv.model_name,
                        mv.version
                    FROM forecasts f
                    JOIN assets a ON a.id = f.asset_id
                    JOIN price_history p
                        ON p.asset_id = f.asset_id
                        AND p.price_date = f.target_date
                    JOIN model_versions mv
                        ON mv.id = f.model_version_id
                    WHERE a.symbol = 'XAU'
                      AND f.target_metric = 'close'
                      AND f.generated_at::date < f.target_date
                    ORDER BY
                        f.target_date,
                        f.target_metric,
                        f.generated_at DESC
                """)
            ).mappings().all()

        prices = [
            {
                "date": row["price_date"].isoformat(),
                "open": float(row["open"]) if row["open"] is not None else None,
                "high": float(row["high"]) if row["high"] is not None else None,
                "low": float(row["low"]) if row["low"] is not None else None,
                "close": float(row["close"]),
            }
            for row in price_rows
        ]

        forecasts = [
            {
                "target_date": row["target_date"].isoformat(),
                "horizon_days": row["horizon_days"],
                "target_metric": row["target_metric"],
                "predicted_value": float(row["predicted_value"]),
                "generated_at": row["generated_at"].isoformat(),
                "model_name": row["model_name"],
                "model_version": row["version"],
            }
            for row in forecast_rows
        ]

        historical_forecasts = [
            {
                "target_date": row["target_date"].isoformat(),
                "horizon_days": row["horizon_days"],
                "target_metric": row["target_metric"],
                "predicted_value": float(row["predicted_value"]),
                "actual_close": float(row["actual_close"]),
                "generated_at": row["generated_at"].isoformat(),
                "model_name": row["model_name"],
                "model_version": row["version"],
            }
            for row in historical_forecast_rows
        ]

        return {
            "symbol": "XAU",
            "currency": "USD",
            "unit": "troy_oz",
            "prices": prices,
            "forecasts": forecasts,
            "historical_forecasts": historical_forecasts,
            "total_price_records": len(prices),
            "total_forecast_records": len(forecasts),
            "total_historical_forecast_records": len(historical_forecasts),
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve forecast history: {error}"
        )
