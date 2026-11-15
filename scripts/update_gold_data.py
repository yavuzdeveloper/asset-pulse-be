
from pathlib import Path

import httpx
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT_DIR / "data" / "raw" / "gold_daily.csv"

API_URL = "https://xaus.com/api/v1/history"


def update_gold_data():
    print("XAUS API'den altın verileri indiriliyor...")

    response = httpx.get(API_URL, timeout=30)
    response.raise_for_status()

    data = response.json()
    points = data.get("points", [])

    if not points:
        raise ValueError("API'den veri alınamadı.")

    new_data = pd.DataFrame(points).rename(
        columns={
            "d": "date",
            "c": "close",
            "h": "high",
            "l": "low",
        }
    )

    new_data = new_data[["date", "close", "high", "low"]]

    if CSV_PATH.exists():
        old_data = pd.read_csv(CSV_PATH)
        combined = pd.concat([old_data, new_data], ignore_index=True)
    else:
        combined = new_data

    combined["date"] = pd.to_datetime(combined["date"])

    combined = (
        combined
        .drop_duplicates(subset="date", keep="last")
        .sort_values("date")
    )

    combined["date"] = combined["date"].dt.strftime("%Y-%m-%d")

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(CSV_PATH, index=False)

    print(f"Toplam kayıt: {len(combined)}")
    print(f"Son veri tarihi: {combined.iloc[-1]['date']}")
    print("CSV başarıyla güncellendi.")


if __name__ == "__main__":
    update_gold_data()
