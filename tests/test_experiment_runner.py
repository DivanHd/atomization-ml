"""Автоматические тесты ключевых функций проекта."""

import numpy as np
import pandas as pd
import pytest

from src.experiment_runner import (
    build_model,
    calculate_metrics,
    load_dataset,
    remove_outliers_iqr,
)


def test_load_dataset_reads_target_and_numeric_features(tmp_path):
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame({"feature_1": [1, 2, 3], "feature_2": [4, 5, 6], "Eat": [7, 8, 9]}).to_csv(
        csv_path, index=False
    )
    X, y = load_dataset(csv_path, "Eat")
    assert X.shape == (3, 2)
    assert y.tolist() == [7, 8, 9]


def test_iqr_removes_outlier():
    X = pd.DataFrame({"x": [1, 2, 3, 4, 100]})
    y = pd.Series([1, 2, 3, 4, 100])
    filtered_X, filtered_y = remove_outliers_iqr(X, y)
    assert len(filtered_X) == 4
    assert 100 not in filtered_y.tolist()


def test_prediction_shape_and_metrics():
    model = build_model("Ridge", {"alpha": 1.0}, 42)
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0, 1.0, 4.0, 3.0]})
    y = pd.Series([2.0, 3.0, 4.0, 5.0])
    model.fit(X, y)
    predictions = model.predict(X)
    assert predictions.shape == (4,)
    metrics = calculate_metrics(y, predictions)
    assert set(metrics) == {"MAE", "RMSE", "R2"}
    assert all(np.isfinite(value) for value in metrics.values())


def test_missing_dataset_raises_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.csv", "Eat")
