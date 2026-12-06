
import pandas as pd
from unittest.mock import MagicMock

from asset_pulse import evaluation


def create_test_dataframe():
    # Create a small dataset with all required features.
    return pd.DataFrame({
        "close": [4000, 4010, 4020, 4030, 4040],
        "high": [4050, 4060, 4070, 4080, 4090],
        "low": [3950, 3960, 3970, 3980, 3990],
        "return_1d": [0.01, 0.02, 0.01, -0.01, 0.02],
        "return_5d": [0.02, 0.03, 0.02, 0.01, 0.04],
        "ma_7": [3980, 3990, 4000, 4010, 4020],
        "ma_14": [3970, 3980, 3990, 4000, 4010],
        "ma_30": [3960, 3970, 3980, 3990, 4000],
        "volatility_7": [0.01, 0.02, 0.01, 0.03, 0.02],
        "target_close_d1_return": [
            0.01, -0.02, 0.03, -0.01, 0.02
        ],
    })


def test_evaluate_naive(capsys):
    # Evaluate the naive baseline using the final two rows.
    df = create_test_dataframe()

    evaluation.evaluate_naive(df, split_index=3)

    output = capsys.readouterr().out

    assert "Naive Model Evaluation" in output
    assert "MAE:" in output
    assert "RMSE:" in output


def test_evaluate_random_forest(monkeypatch, capsys):
    # Simulate a Random Forest model with known predictions.
    df = create_test_dataframe()

    mock_model = MagicMock()
    mock_model.predict.return_value = [0.01, 0.02]

    monkeypatch.setattr(
        evaluation.joblib,
        "load",
        lambda path: mock_model,
    )

    evaluation.evaluate_random_forest(df, split_index=3)

    output = capsys.readouterr().out

    assert "Random Forest Evaluation" in output
    assert "MAE:" in output
    assert "RMSE:" in output

    # Verify that the model receives the expected feature columns.
    predicted_data = mock_model.predict.call_args[0][0]
    assert list(predicted_data.columns) == evaluation.FEATURES
    assert len(predicted_data) == 2


def test_evaluate_naive_with_perfect_predictions(capsys):
    # A zero-return test set should produce zero MAE and RMSE.
    df = create_test_dataframe()
    df["target_close_d1_return"] = 0.0

    evaluation.evaluate_naive(df, split_index=3)

    output = capsys.readouterr().out

    assert "MAE:  0.000000" in output
    assert "RMSE: 0.000000" in output

