"""Воспроизводимые эксперименты для прогнозирования энергии атомизации."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

LOGGER = logging.getLogger("atomization_ml")


def configure_logging() -> None:
    """Настраивает вывод сообщений в консоль и файл."""
    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("logs/experiments.log", encoding="utf-8"),
        ],
        force=True,
    )


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Загружает YAML-конфигурацию и проверяет обязательные поля."""
    path = Path(config_path)
    if not path.is_file():
        LOGGER.error("Файл конфигурации не найден: %s", path)
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    required = {
        "random_seed",
        "test_size",
        "data_path",
        "target_column",
        "experiment_name",
        "tracking_uri",
        "output_dir",
        "experiments",
    }
    missing = required.difference(config or {})
    if missing:
        raise ValueError(f"В конфигурации отсутствуют поля: {sorted(missing)}")
    if not config["experiments"]:
        raise ValueError("Список experiments не должен быть пустым")
    return config


def load_dataset(data_path: str | Path, target_column: str) -> tuple[pd.DataFrame, pd.Series]:
    """Загружает CSV, проверяет целевую переменную и числовые признаки."""
    path = Path(data_path)
    if not path.is_file():
        LOGGER.error("Датасет не найден: %s", path)
        raise FileNotFoundError(path)
    data = pd.read_csv(path)
    if target_column not in data.columns:
        raise ValueError(f"В датасете отсутствует целевая колонка {target_column!r}")
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=[target_column])
    y = pd.to_numeric(data[target_column], errors="coerce")
    valid = y.notna()
    X = data.drop(columns=[target_column]).loc[valid]
    y = y.loc[valid]
    X = X.select_dtypes(include=[np.number])
    if X.empty or y.empty:
        raise ValueError("После проверки датасет не содержит пригодных данных")
    if X.isna().any().any():
        LOGGER.warning("В признаках обнаружены пропуски; строки с пропусками будут удалены")
        valid_rows = ~X.isna().any(axis=1)
        X, y = X.loc[valid_rows], y.loc[valid_rows]
    LOGGER.info("Датасет загружен: %d строк, %d признаков", len(X), X.shape[1])
    return X, y


def remove_outliers_iqr(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Удаляет выбросы целевой переменной методом IQR, как в ПР1."""
    q1 = y.quantile(0.25)
    q3 = y.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = y.between(lower, upper)
    removed = int((~mask).sum())
    if removed:
        LOGGER.warning("Метод IQR удалил %d выбросов целевой переменной", removed)
    LOGGER.info("После фильтрации IQR осталось %d наблюдений", int(mask.sum()))
    return X.loc[mask], y.loc[mask]


def build_model(model_name: str, params: dict[str, Any], seed: int) -> Pipeline:
    """Создаёт модель и конвейер стандартизации признаков."""
    if model_name != "Ridge":
        raise ValueError(f"Пока поддерживается только Ridge, получено: {model_name}")
    model = Ridge(**params)
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def calculate_metrics(y_true: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    """Вычисляет основные регрессионные метрики."""
    return {
        "MAE": float(mean_absolute_error(y_true, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "R2": float(r2_score(y_true, predictions)),
    }


def run_experiment(
    config: dict[str, Any], experiment: dict[str, Any], X: pd.DataFrame, y: pd.Series
) -> dict[str, Any]:
    """Обучает одну конфигурацию, логирует параметры и метрики в MLflow."""
    seed = int(config["random_seed"])
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=float(config["test_size"]),
        random_state=seed,
    )
    model = build_model(experiment["model"], experiment["params"], seed)
    with mlflow.start_run(run_name=experiment["name"]):
        mlflow.log_param("model", experiment["model"])
        mlflow.log_param("random_seed", seed)
        mlflow.log_param("test_size", config["test_size"])
        mlflow.log_param("data_path", config["data_path"])
        mlflow.log_params(experiment["params"])
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        metrics = calculate_metrics(y_test, predictions)
        mlflow.log_metrics(metrics)
        signature = infer_signature(X_train, model.predict(X_train))
        mlflow.sklearn.log_model(model, name="model", signature=signature)

        output_dir = Path(config["output_dir"]) / experiment["name"]
        output_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, output_dir / "model.joblib")
        pd.DataFrame([metrics]).to_csv(output_dir / "metrics.csv", index=False)
        LOGGER.info("Эксперимент %s завершён: %s", experiment["name"], metrics)
    return {"experiment": experiment["name"], **experiment["params"], **metrics}


def run_all(config: dict[str, Any]) -> pd.DataFrame:
    """Выполняет все эксперименты и сохраняет общую таблицу сравнения."""
    mlflow.set_tracking_uri(config["tracking_uri"])
    mlflow.set_experiment(config["experiment_name"])
    X, y = load_dataset(config["data_path"], config["target_column"])
    X, y = remove_outliers_iqr(X, y)
    results = [run_experiment(config, item, X, y) for item in config["experiments"]]
    results_frame = pd.DataFrame(results).sort_values("MAE", ascending=True)
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    results_frame.to_csv(output_dir / "comparison.csv", index=False)
    best = results_frame.iloc[0]
    LOGGER.info(
        "Лучший эксперимент по MAE: %s (MAE=%.6f, RMSE=%.6f, R2=%.6f)",
        best["experiment"],
        best["MAE"],
        best["RMSE"],
        best["R2"],
    )
    return results_frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Atomization ML: воспроизводимые эксперименты")
    parser.add_argument("--config", default="configs/experiments.yaml")
    args = parser.parse_args()
    configure_logging()
    try:
        config = load_config(args.config)
        results = run_all(config)
        print("\nСравнение экспериментов:")
        print(results.to_string(index=False))
    except Exception:
        LOGGER.exception("Ошибка выполнения ML-экспериментов")
        raise


if __name__ == "__main__":
    main()
