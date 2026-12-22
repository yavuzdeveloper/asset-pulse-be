import csv
import logging
import math
import os
from pathlib import Path

import httpx
import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from asset_pulse.db.session import get_db
from asset_pulse.forecast import generate_forecast, refresh_forecast
from .scheduler import scheduler
import asyncio


# -------------------------------------------------------------------
# Logging configuration
# -------------------------------------------------------------------
# Keep detailed error information in server logs instead of exposing
# internal implementation details through API responses.
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)

# Keep the latest successful spot prices available during provider outages.
_spot_cache = None
_spot_cache_lock = asyncio.Lock()


# -------------------------------------------------------------------
# Application configuration
# -------------------------------------------------------------------
app = FastAPI(
    title="AssetPulse API",
    description="Real-time Asset Intelligence Platform",
    version="1.0.0",
)


@app.on_event("startup")
def start_scheduler():
    if not scheduler.running:
        scheduler.start()
        logger.info("Background scheduler started")

    try:
        logger.info("Checking gold forecast snapshot...")
        refresh_forecast()
    except Exception:
        logger.exception("Initial forecast refresh failed")


@app.on_event("shutdown")
def stop_scheduler():
    if scheduler.running:
        scheduler.shutdown()
        logger.info("Background scheduler stopped")


# -------------------------------------------------------------------
# CORS configuration
# -------------------------------------------------------------------
# Configure allowed frontend origins through the FRONTEND_ORIGINS
# environment variable. Multiple origins can be comma-separated.
# Example: FRONTEND_ORIGINS=http://localhost:3000,https://assetpulse.com
frontend_origins = [
    origin.strip()
    for origin in os.getenv(
        "FRONTEND_ORIGINS",
        "http://localhost:3000",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=frontend_origins,
    allow_credentials=True,
    allow_methods=["GET"],
    allow_headers=["*"],
)


# -------------------------------------------------------------------
# Global exception handler
# -------------------------------------------------------------------
# Catch unexpected server errors, log the full exception internally,
# and return a generic response to prevent leaking sensitive details.
@app.exception_handler(Exception)
async def handle_unexpected_exception(
    request: Request,
    exc: Exception,
):
    logger.exception(
        "Unhandled exception while processing %s %s",
        request.method,
        request.url.path,
    )

    return JSONResponse(
        status_code=500,
        content={
            "detail": "An unexpected server error occurred."
        },
    )


# -------------------------------------------------------------------
# Shared project paths
# -------------------------------------------------------------------
# Resolve paths relative to the project root so the application does
# not depend on the directory from which the server is started.
def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def get_gold_data_path() -> Path:
    return get_project_root() / "data" / "raw" / "gold_daily.csv"


def get_model_directory() -> Path:
    return get_project_root() / "models"


# -------------------------------------------------------------------
# Root endpoint
# -------------------------------------------------------------------
# Provide a simple response to confirm that the API is running.
@app.get("/")
def home():
    return {
        "message": "Welcome to AssetPulse API",
        "status": "running",
    }


# -------------------------------------------------------------------
# Metals endpoint
# -------------------------------------------------------------------
# NOTE: These are static placeholder values, not live market prices.
# Replace this endpoint with real provider data before production use.
@app.get("/metals")
def get_metals():
    return {
        "metals": [
            {
                "symbol": "XAU",
                "name": "Gold",
                "price": 3985.50,
                "currency": "USD",
                "change_percent": 1.25,
            },
            {
                "symbol": "XAG",
                "name": "Silver",
                "price": 48.75,
                "currency": "USD",
                "change_percent": -0.65,
            },
        ]
    }


# -------------------------------------------------------------------
# Live metal spot prices
# -------------------------------------------------------------------
# Fetch live prices with a retry and fall back to the latest
# successful response when the external provider is unavailable.

@app.get("/metals/spot")
async def get_metals_spot():
    global _spot_cache

    async with _spot_cache_lock:
        last_error = None

        for attempt in range(2):
            try:
                timeout = httpx.Timeout(20.0, connect=10.0)

                async with httpx.AsyncClient(timeout=timeout) as client:
                    response = await client.get(
                        "https://xaus.com/api/v1/spot"
                    )
                    response.raise_for_status()

                data = response.json()

                gold_price = float(data["spot_usd_oz"])
                silver_price = float(data["silver_usd_oz"])
                updated_at = data["updated_at"]

                if (
                    not math.isfinite(gold_price)
                    or not math.isfinite(silver_price)
                ):
                    raise ValueError(
                        "Provider returned a non-finite price."
                    )

                result = {
                    "gold": {
                        "price": gold_price,
                        "currency": "USD",
                        "unit": "troy_oz",
                    },
                    "silver": {
                        "price": silver_price,
                        "currency": "USD",
                        "unit": "troy_oz",
                    },
                    "updated_at": updated_at,
                    "is_stale": False,
                }

                # Update the cache only after a successful response.
                _spot_cache = result

                return result

            except (
                httpx.HTTPError,
                KeyError,
                TypeError,
                ValueError,
            ) as exc:
                last_error = exc

                logger.warning(
                    "Spot price request failed (attempt %s/2): %s",
                    attempt + 1,
                    exc,
                )

                if attempt == 0:
                    await asyncio.sleep(1)

        # Return the last successful prices if the provider is down.
        if _spot_cache is not None:
            logger.warning(
                "Returning cached spot prices because the provider is unavailable."
            )

            return {
                **_spot_cache,
                "is_stale": True,
            }

        logger.error(
            "Spot price provider unavailable and no cached prices exist: %s",
            last_error,
        )

        raise HTTPException(
            status_code=502,
            detail="Metal price provider is currently unavailable and no cached prices exist.",
        )





# -------------------------------------------------------------------
# Historical gold prices
# -------------------------------------------------------------------
# Read historical OHLC data from the raw CSV dataset.
# Validate the file structure before processing its records.
@app.get("/metals/gold/history")
def get_gold_history():
    csv_file = get_gold_data_path()

    if not csv_file.exists():
        raise HTTPException(
            status_code=404,
            detail="Gold historical data not found.",
        )

    required_columns = {"date", "close", "high", "low"}

    try:
        with csv_file.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)

            # Ensure the CSV contains all columns required by the API.
            if not reader.fieldnames or not required_columns.issubset(
                reader.fieldnames
            ):
                logger.error("Gold historical CSV has an invalid structure")

                raise HTTPException(
                    status_code=500,
                    detail="Historical price data has an invalid format.",
                )

            prices = []

            for row in reader:
                close = float(row["close"])
                high = float(row["high"])
                low = float(row["low"])

                # Ignore invalid numeric values instead of returning
                # corrupted price records to the frontend.
                if not all(
                    math.isfinite(value)
                    for value in (close, high, low)
                ):
                    continue

                prices.append(
                    {
                        "date": row["date"],
                        "close": close,
                        "high": high,
                        "low": low,
                    }
                )

        if not prices:
            raise HTTPException(
                status_code=404,
                detail="Gold historical data is empty.",
            )

        return {
            "symbol": "XAU",
            "currency": "USD",
            "unit": "troy_oz",
            "prices": prices,
        }

    except HTTPException:
        raise

    except (OSError, csv.Error, ValueError, TypeError, KeyError):
        logger.exception("Failed to read gold historical data")

        raise HTTPException(
            status_code=500,
            detail="Could not process historical price data.",
        )


# -------------------------------------------------------------------
# Experimental next-day gold forecast
# -------------------------------------------------------------------
# Generate next-day high, low, and close predictions using the
# existing XGBoost models and their original training features.
@app.get("/ml/forecast")
def get_gold_forecast():
    data_path = get_gold_data_path()
    model_dir = get_model_directory()

    model_files = {
        "high": model_dir / "xgboost_high.joblib",
        "low": model_dir / "xgboost_low.joblib",
        "close": model_dir / "xgboost_close.joblib",
    }

    if not data_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Gold historical data not found.",
        )

    # Check model availability before attempting to load model files.
    for name, path in model_files.items():
        if not path.exists():
            logger.error(
                "Required forecast model is missing: %s",
                path.name,
            )
            raise HTTPException(
                status_code=503,
                detail=f"The {name} forecast model is unavailable.",
            )

    try:
        df = pd.read_csv(data_path)

        required_columns = {"date", "close", "high", "low"}

        if not required_columns.issubset(df.columns):
            raise ValueError(
                "Historical dataset is missing required columns."
            )

        # Normalize dates and prices before calculating model features.
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

        for column in ("close", "high", "low"):
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

        df = (
            df.dropna(subset=["date", "close", "high", "low"])
            .sort_values("date")
            .reset_index(drop=True)
        )

        # Feature engineering must remain consistent with model training.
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

        # Use the most recent row with all required features available.
        latest = df.dropna(subset=features).tail(1)

        if latest.empty:
            raise HTTPException(
                status_code=422,
                detail="Not enough valid historical data for prediction.",
            )

        X_latest = latest[features]

        last_close = float(latest["close"].iloc[0])
        last_date = latest["date"].iloc[0]

        forecast_date = (
            last_date + pd.offsets.BDay(1)
        ).strftime("%Y-%m-%d")

        last_high = float(latest["high"].iloc[0])
        last_low = float(latest["low"].iloc[0])

        # Load the three trained XGBoost models.
        models = {
            name: joblib.load(path)
            for name, path in model_files.items()
        }

        baseline_prices = {
            "high": last_high,
            "low": last_low,
            "close": last_close,
        }

        forecasts = {}

        # Generate predictions for all three target metrics.
        for name, model in models.items():
            predicted_return = float(
                model.predict(X_latest)[0]
            )

            if not math.isfinite(predicted_return):
                raise ValueError(
                    f"The {name} model returned an invalid prediction."
                )

            predicted_price = last_close * (1 + predicted_return)

            if not math.isfinite(predicted_price):
                raise ValueError(
                    f"The {name} model produced an invalid price."
                )

            baseline_price = baseline_prices[name]

            forecasts[name] = {
                "predicted_price": round(predicted_price, 2),
                "predicted_return_percent": round(
                    predicted_return * 100,
                    4,
                ),
                "baseline_price": round(baseline_price, 2),
                "difference_vs_baseline": round(
                    predicted_price - baseline_price,
                    2,
                ),
            }

        # Return only after all three predictions have been generated.
        return {
            "symbol": "XAU",
            "currency": "USD",
            "unit": "troy_oz",
            "model": "XGBoost",
            "status": "experimental",
            "horizon": "next_trading_day",
            "forecast_date": forecast_date,
            "last_date": last_date.strftime("%Y-%m-%d"),
            "last_close": last_close,
            "forecasts": forecasts,
            "warning": (
                "Experimental model predictions. "
                "Not financial advice."
            ),
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception(
            "Next-day gold forecast generation failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Could not generate the gold forecast.",
        )



# -------------------------------------------------------------------
# Experimental seven-day gold forecast
# -------------------------------------------------------------------
# Delegate forecast generation to the dedicated forecast service.
# Unexpected errors are handled by the global exception handler.
@app.get("/ml/forecast/7-days")
def get_gold_7_day_forecast():
    return generate_forecast()


# -------------------------------------------------------------------
# Historical gold prices and saved forecasts
# -------------------------------------------------------------------
# Retrieve actual historical prices, all saved forecasts, and the
# latest available historical forecast for each target date.

@app.get("/ml/forecasts/history")
def get_forecast_history(db: Session = Depends(get_db)):
    try:
        # Retrieve actual historical prices.
        price_rows = db.execute(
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
                    AND EXTRACT(ISODOW FROM p.price_date) BETWEEN 1 AND 5
                ORDER BY p.price_date ASC
            """)
        ).mappings().all()

        # Retrieve all saved forecasts.
        forecast_rows = db.execute(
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

        # Retrieve historical XGBoost close forecasts only.
        # Exclude weekends and forecasts targeting dates without actual prices.
        historical_forecast_rows = db.execute(
            text("""
                SELECT DISTINCT ON (f.target_date)
                    f.target_date,
                    f.horizon_days,
                    f.target_metric,
                    f.predicted_value,
                    f.generated_at,
                    p.close AS actual_close,
                    mv.model_name,
                    mv.version
                FROM forecasts f
                JOIN assets a
                    ON a.id = f.asset_id
                JOIN price_history p
                    ON p.asset_id = f.asset_id
                    AND p.price_date = f.target_date
                JOIN model_versions mv
                    ON mv.id = f.model_version_id
                WHERE a.symbol = 'XAU'
                    AND f.target_metric = 'close'
                    AND mv.model_name LIKE 'XGBoost_close_d%'
                    AND f.target_date <= (
                        SELECT MAX(ph.price_date)
                        FROM price_history ph
                        WHERE ph.asset_id = f.asset_id
                    )
                    AND EXTRACT(ISODOW FROM f.target_date) BETWEEN 1 AND 5
                    AND f.generated_at < (
                        f.target_date::timestamp AT TIME ZONE 'UTC'
                    )
                ORDER BY
                    f.target_date,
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

    except SQLAlchemyError:
        logger.exception("Failed to retrieve forecast history from database")

        raise HTTPException(
            status_code=503,
            detail="Database service is currently unavailable.",
        )
