
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from asset_pulse.db.session import engine

ROOT_DIR = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT_DIR / "data" / "raw" / "gold_daily.csv"


def import_gold_prices():
    df = pd.read_csv(CSV_PATH)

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


if __name__ == "__main__":
    import_gold_prices()
    engine.dispose()
