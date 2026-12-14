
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

    status_response = httpx.get(
        "https://api.goldprice.dev/v1/status",
        timeout=20,
    )
    status_response.raise_for_status()

    bars = response.json()["bars"]
    xau_status = status_response.json()["checks"]["xau_bars"]

    market_closed = xau_status.get("market_session") == "closed"
    latest_bar_date = pd.to_datetime(
        xau_status["latest_bar_start"], utc=True
    ).date()

    eligible_bars = []

    for bar in bars:
        bar_date = pd.to_datetime(
            bar["bar_start"], utc=True
        ).date()

        is_closed = bar.get("is_closed") is True

        is_final_session_bar = (
            market_closed
            and bar_date < today
            and bar_date == latest_bar_date
        )

        if is_closed or is_final_session_bar:
            eligible_bars.append({
                "date": bar_date.strftime("%Y-%m-%d"),
                "open": bar["open"],
                "high": bar["high"],
                "low": bar["low"],
                "close": bar["close"],
            })

    new_data = pd.DataFrame(eligible_bars)

    if new_data.empty:
        print("No eligible price bars returned by API.")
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

    print(f"Latest CSV date: {combined['date'].iloc[-1]}")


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


def update_gold_data():
    update_gold_history()
    import_gold_prices()

   
