
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pandas as pd

from sqlalchemy import text
from asset_pulse.db.session import engine


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT_DIR / "data" / "raw" / "gold_daily.csv"

API_URL = "https://api.goldprice.dev/v1/bars"


def update_gold_history():
    today = datetime.now(timezone.utc).date()
    start_date = today - timedelta(days=29)

    response = httpx.get(
        API_URL,
        params={
            "symbol": "XAU-USD-SPOT",
            "interval": "1d",
            "from": start_date.isoformat(),
            "to": today.isoformat(),
            "limit": 30,
        },
        timeout=20,
    )

    response.raise_for_status()

    bars = response.json()["bars"]

    new_data = pd.DataFrame([
        {
            "date": pd.to_datetime(bar["bar_start"]).strftime("%Y-%m-%d"),
            "open": bar["open"],
            "high": bar["high"],
            "low": bar["low"],
            "close": bar["close"],
        }
        for bar in bars
        if bar.get("is_closed") is True
    ])

    if new_data.empty:
        return

    if DATA_FILE.exists():
        old_data = pd.read_csv(DATA_FILE)
        combined = pd.concat(
            [old_data, new_data],
            ignore_index=True,
        )
    else:
        combined = new_data

    combined["date"] = pd.to_datetime(
        combined["date"],
        errors="coerce",
    )

    combined = (
        combined.dropna(subset=["date"])
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
    )

    combined["date"] = combined["date"].dt.strftime("%Y-%m-%d")

    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(DATA_FILE, index=False)

def import_gold_prices():
    df = pd.read_csv(DATA_FILE)

    with engine.begin() as connection:
        asset_id = connection.execute(
            text("SELECT id FROM assets WHERE symbol = 'XAU'")
        ).scalar_one()

        records = []

        for row in df.to_dict(orient="records"):
            records.append({
                "asset_id": asset_id,
                "price_date": row["date"],
                "open": None if pd.isna(row["open"]) else row["open"],
                "high": None if pd.isna(row["high"]) else row["high"],
                "low": None if pd.isna(row["low"]) else row["low"],
                "close": row["close"],
                "currency": "USD",
                "unit": "troy_ounce",
                "source": "XAUS",
            })

        connection.execute(
            text("""
                INSERT INTO price_history (
                    asset_id, price_date, open, high, low,
                    close, currency, unit, source
                )
                VALUES (
                    :asset_id, :price_date, :open, :high, :low,
                    :close, :currency, :unit, :source
                )
                ON CONFLICT (asset_id, price_date)
                DO UPDATE SET
                    open = EXCLUDED.open,
                    high = EXCLUDED.high,
                    low = EXCLUDED.low,
                    close = EXCLUDED.close,
                    source = EXCLUDED.source
            """),
            records,
        )

    print(f"{len(records)} price records imported.")