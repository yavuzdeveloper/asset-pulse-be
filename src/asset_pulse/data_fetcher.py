
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pandas as pd

from sqlalchemy import text
from asset_pulse.db.session import engine


ROOT_DIR = Path(__file__).resolve().parents[2]

GOLD_DATA_FILE = ROOT_DIR / "data" / "raw" / "gold_daily.csv"
SILVER_DATA_FILE = ROOT_DIR / "data" / "raw" / "silver_daily.csv"

API_URL = "https://api.goldprice.dev/v1/bars"
STATUS_URL = "https://api.goldprice.dev/v1/status"


def update_gold_history():
    today = datetime.now(timezone.utc).date()
    start_date = today - timedelta(days=29)

    with httpx.Client(timeout=30) as client:
        response = client.get(
            API_URL,
            params={
                "symbol": "XAU-USD-SPOT",
                "interval": "1d",
                "from": start_date.isoformat(),
                "to": today.isoformat(),
                "limit": 30,
            },
        )
        response.raise_for_status()

        status_response = client.get(STATUS_URL)
        status_response.raise_for_status()

    bars = response.json().get("bars", [])
    status = status_response.json().get("checks", {}).get(
        "xau_bars", {}
    )

    market_closed = status.get("market_session") == "closed"

    latest_bar_start = status.get("latest_bar_start")
    latest_bar_date = (
        pd.to_datetime(latest_bar_start, utc=True).date()
        if latest_bar_start
        else None
    )

    eligible_bars = []

    for bar in bars:
        bar_start = bar.get("bar_start")

        if not bar_start:
            continue

        bar_date = pd.to_datetime(
            bar_start, utc=True
        ).date()

        is_closed = bar.get("is_closed") is True

        is_final_session_bar = (
            market_closed
            and latest_bar_date is not None
            and bar_date == latest_bar_date
        )

        if not (is_closed or is_final_session_bar):
            continue

        if bar.get("close") is None:
            continue

        eligible_bars.append({
            "date": bar_date.strftime("%Y-%m-%d"),
            "open": bar.get("open"),
            "high": bar.get("high"),
            "low": bar.get("low"),
            "close": bar["close"],
        })

    if not eligible_bars:
        print("No eligible gold price bars returned by API.")
        return

    new_data = pd.DataFrame(eligible_bars)

    if GOLD_DATA_FILE.exists():
        old_data = pd.read_csv(GOLD_DATA_FILE)
        combined = pd.concat(
            [old_data, new_data],
            ignore_index=True,
        )
    else:
        combined = new_data

    combined["date"] = pd.to_datetime(
        combined["date"],
        errors="coerce",
        utc=True,
    ).dt.tz_localize(None)

    price_columns = ["open", "high", "low", "close"]

    for column in price_columns:
        combined[column] = pd.to_numeric(
            combined[column],
            errors="coerce",
        )

    combined = (
        combined.dropna(subset=["date", "close"])
        .sort_values("date")
        .drop_duplicates(subset=["date"], keep="last")
    )

    combined["date"] = combined["date"].dt.strftime("%Y-%m-%d")

    GOLD_DATA_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    combined.to_csv(GOLD_DATA_FILE, index=False)

    print(f"Latest gold CSV date: {combined['date'].iloc[-1]}")
    print(f"Total gold CSV records: {len(combined)}")


def import_gold_prices():
    if not GOLD_DATA_FILE.exists():
        raise FileNotFoundError(
            f"Gold history CSV not found: {GOLD_DATA_FILE}"
        )

    df = pd.read_csv(GOLD_DATA_FILE)

    if df.empty:
        print("Gold history CSV is empty.")
        return

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
    ).dt.strftime("%Y-%m-%d")

    df = df.dropna(subset=["date", "close"])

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

    print(f"{len(records)} gold price records imported.")


def update_gold_data():
    update_gold_history()
    import_gold_prices()


def update_silver_history():
    today = datetime.now(timezone.utc).date()
    start_date = today - timedelta(days=29)

    with httpx.Client(timeout=30) as client:
        response = client.get(
            API_URL,
            params={
                "symbol": "XAG-USD-SPOT",
                "interval": "1d",
                "from": start_date.isoformat(),
                "to": today.isoformat(),
                "limit": 30,
            },
        )
        response.raise_for_status()

        status_response = client.get(STATUS_URL)
        status_response.raise_for_status()

    bars = response.json().get("bars", [])
    status = status_response.json().get("checks", {}).get(
        "xag_bars", {}
    )

    market_closed = status.get("market_session") == "closed"

    latest_bar_start = status.get("latest_bar_start")
    latest_bar_date = (
        pd.to_datetime(latest_bar_start, utc=True).date()
        if latest_bar_start
        else None
    )

    eligible_bars = []

    for bar in bars:
        bar_start = bar.get("bar_start")

        if not bar_start:
            continue

        bar_date = pd.to_datetime(
            bar_start, utc=True
        ).date()

        is_closed = bar.get("is_closed") is True

        is_final_session_bar = (
            market_closed
            and latest_bar_date is not None
            and bar_date == latest_bar_date
        )

        if not (is_closed or is_final_session_bar):
            continue

        if bar.get("close") is None:
            continue

        eligible_bars.append({
            "date": bar_date.strftime("%Y-%m-%d"),
            "open": bar.get("open"),
            "high": bar.get("high"),
            "low": bar.get("low"),
            "close": bar["close"],
        })

    if not eligible_bars:
        print("No eligible silver price bars returned by API.")
        return

    new_data = pd.DataFrame(eligible_bars)

    if SILVER_DATA_FILE.exists():
        old_data = pd.read_csv(SILVER_DATA_FILE)
        combined = pd.concat(
            [old_data, new_data],
            ignore_index=True,
        )
    else:
        combined = new_data

    combined["date"] = pd.to_datetime(
        combined["date"],
        errors="coerce",
        utc=True,
    ).dt.tz_localize(None)

    price_columns = ["open", "high", "low", "close"]

    for column in price_columns:
        combined[column] = pd.to_numeric(
            combined[column],
            errors="coerce",
        )

    combined = (
        combined.dropna(subset=["date", "close"])
        .sort_values("date")
        .drop_duplicates(subset=["date"], keep="last")
    )

    combined["date"] = combined["date"].dt.strftime("%Y-%m-%d")

    SILVER_DATA_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    combined.to_csv(SILVER_DATA_FILE, index=False)

    print(f"Latest silver CSV date: {combined['date'].iloc[-1]}")
    print(f"Total silver CSV records: {len(combined)}")


def import_silver_prices():
    if not SILVER_DATA_FILE.exists():
        raise FileNotFoundError(
            f"Silver history CSV not found: {SILVER_DATA_FILE}"
        )

    df = pd.read_csv(SILVER_DATA_FILE)

    if df.empty:
        print("Silver history CSV is empty.")
        return

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
    ).dt.strftime("%Y-%m-%d")

    df = df.dropna(subset=["date", "close"])

    with engine.begin() as connection:
        asset_id = connection.execute(
            text("SELECT id FROM assets WHERE symbol = 'XAG'")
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
                "source": "XAGS",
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

    print(f"{len(records)} silver price records imported.")


def update_silver_data():
    update_silver_history()
    import_silver_prices()
