
import json
from pathlib import Path

import joblib
from sqlalchemy import text

from asset_pulse.db.session import engine


ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "models"


def register_models():
    model_files = sorted(
        MODEL_DIR.glob("xgboost_*_d[1-7].joblib")
    )

    if len(model_files) != 21:
        raise ValueError(
            f"Expected 21 XGBoost models, found {len(model_files)}."
        )

    with engine.begin() as connection:
        asset_id = connection.execute(
            text("SELECT id FROM assets WHERE symbol = 'XAU'")
        ).scalar_one()

        registered_count = 0

        for model_path in model_files:
            model = joblib.load(model_path)

            model_name = model_path.stem.replace(
                "xgboost_", "XGBoost_"
            )

            parameters = {
                key: value
                for key, value in model.get_params().items()
                if value is not None
                and isinstance(value, (str, int, float, bool))
                and not (
                    isinstance(value, float)
                    and value != value
                )
            }

            features = getattr(model, "feature_names_in_", None)
            if features is not None:
                parameters["features"] = list(features)

            result = connection.execute(
                text("""
                    INSERT INTO model_versions (
                        model_name,
                        version,
                        asset_id,
                        artifact_path,
                        parameters,
                        metrics
                    )
                    VALUES (
                        :model_name,
                        'v1',
                        :asset_id,
                        :artifact_path,
                        CAST(:parameters AS JSONB),
                        NULL
                    )
                    ON CONFLICT (model_name, version, asset_id)
                    DO NOTHING
                """),
                {
                    "model_name": model_name,
                    "asset_id": asset_id,
                    "artifact_path": model_path.relative_to(
                        ROOT_DIR
                    ).as_posix(),
                    "parameters": json.dumps(parameters),
                },
            )

            registered_count += result.rowcount

    print(f"{registered_count} model records registered.")


if __name__ == "__main__":
    try:
        register_models()
    finally:
        engine.dispose()
