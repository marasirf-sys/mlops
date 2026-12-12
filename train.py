"""Сравнение моделей регрессии и регистрация лучшей модели в MLflow."""

import argparse
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from service.predict import BASELINE_PRICE, FEATURES

TARGET_COL = "price"
EXPERIMENT_NAME = "domclick_price_regression"
FEATURE_COLS = list(FEATURES)
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5
CANDIDATES = {"linear": None, "ridge_0.1": 0.1, "ridge_1": 1.0, "ridge_10": 10.0}


# ----------------------------- Загрузка данных -----------------------------
def load_data(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Не найден {path}. Сначала выполните dvc repro preprocess.")

    df = pd.read_csv(path)
    print(f"Загружено строк: {len(df)}")
    print(f"Колонки: {list(df.columns)}")

    missing = set(FEATURE_COLS + [TARGET_COL]) - set(df.columns)
    if missing:
        raise ValueError(f"В CSV отсутствуют колонки: {missing}")

    extra_columns = [column for column in ("id", "address") if column in df]
    df = df[FEATURE_COLS + [TARGET_COL] + extra_columns].copy()
    before = len(df)
    df = df.dropna(subset=FEATURE_COLS + [TARGET_COL])
    df = df[(df[TARGET_COL] > 0) & (df["total_meters"] > 0) & (df["floors_count"] >= 1)]

    print(f"После чистки: {len(df)} (удалено {before - len(df)})")

    if len(df) < 50:
        raise ValueError("Слишком мало данных для обучения (<50 строк).")

    # Выравниваем типы данных под то, что присылает Flask-сервис
    df["total_meters"] = df["total_meters"].astype("float64")
    df["floors_count"] = df["floors_count"].astype("int64")
    for col in ("rooms_1", "rooms_2", "rooms_3"):
        df[col] = df[col].astype("int64")
    for col in ("first_floor", "last_floor"):
        df[col] = df[col].astype(bool)

    return df


# ----------------------------- Модель -----------------------------
def build_model(alpha: float | None, *, log_area: bool = False) -> TransformedTargetRegressor:
    reg = LinearRegression() if alpha is None else Ridge(alpha=alpha)
    steps = []
    if log_area:
        steps.append(("area", ColumnTransformer(
            [("log_area", FunctionTransformer(np.log1p), ["total_meters"])],
            remainder="passthrough",
        )))
    pipeline = Pipeline([*steps, ("scaler", StandardScaler()), ("regressor", reg)])
    return TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1)


# ----------------------------- Метрики -----------------------------
def evaluate(y_true, y_pred) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def split_data(df: pd.DataFrame):
    indices = np.arange(len(df))
    if "address" in df and df["address"].notna().any():
        addresses = (df["address"].fillna("").str.lower().str.replace("ё", "е")
                     .str.replace(r"\s+", " ", regex=True).str.strip())
        groups = addresses.mask(addresses.eq(""), "без адреса " + df.index.to_series().astype(str))
        split = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
        train_indices, test_indices = next(split.split(indices, groups=groups))
        train_groups = groups.iloc[train_indices]
        if train_groups.nunique() < CV_FOLDS:
            raise ValueError("Слишком мало разных домов для перекрёстной проверки.")
        return train_indices, test_indices, GroupKFold(n_splits=CV_FOLDS), train_groups
    train_indices, test_indices = train_test_split(indices, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    folds = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    return train_indices, test_indices, folds, None


# ----------------------------- Обучение -----------------------------
def train(data_path: Path, dataset_name: str) -> None:
    load_dotenv(".env")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_data(data_path)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL].astype("float64")

    train_indices, test_indices, folds, train_groups = split_data(df)
    X_train, X_test = X.iloc[train_indices], X.iloc[test_indices]
    y_train, y_test = y.iloc[train_indices], y.iloc[test_indices]

    splits = list(folds.split(X_train, y_train, groups=train_groups))
    variants = {
        **{name: (alpha, False) for name, alpha in CANDIDATES.items()},
        **{f"log_area_{name}": (alpha, True) for name, alpha in CANDIDATES.items()},
    }
    cv_scores = {}
    for name, (alpha, log_area) in variants.items():
        scores = cross_val_score(
            build_model(alpha, log_area=log_area), X_train, y_train, cv=splits,
            scoring="neg_mean_absolute_error", error_score="raise",
        )
        cv_scores[name] = float(-scores.mean())
    winner = min(cv_scores, key=cv_scores.__getitem__)
    alpha, log_area = variants[winner]
    model = build_model(alpha, log_area=log_area)
    data_bytes = data_path.read_bytes()
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None

    with mlflow.start_run(run_name=f"{dataset_name}-{winner}") as run:
        if commit:
            mlflow.set_tag("mlflow.source.git.commit", commit)
        mlflow.log_params({
            "model": winner,
            "alpha": alpha,
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "cv_folds": CV_FOLDS,
            "split_by": "address" if train_groups is not None else "row",
            "log_target": True,
            "log_area": log_area,
            "n_samples": len(df),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "features": ",".join(FEATURE_COLS),
            "dataset": dataset_name,
            "data_sha256": hashlib.sha256(data_bytes).hexdigest(),
            "data_dvc_md5": hashlib.md5(data_bytes, usedforsecurity=False).hexdigest(),
            "baseline_price": BASELINE_PRICE,
        })

        model.fit(X_train, y_train)

        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)

        train_metrics = evaluate(y_train, y_pred_train)
        test_metrics = evaluate(y_test, y_pred_test)
        baseline_mae = mean_absolute_error(y_test, np.full(len(y_test), BASELINE_PRICE))
        median_price = float(y_train.median())
        median_mae = mean_absolute_error(y_test, np.full(len(y_test), median_price))
        mlflow.log_param("median_train_price", median_price)

        mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_metrics({
            "cv_mae": cv_scores[winner],
            "baseline_test_mae": baseline_mae,
            "median_test_mae": median_mae,
        })
        mlflow.log_dict(cv_scores, "cv_mae_by_candidate.json")

        print("\nМетрики на обучающей выборке:", train_metrics)
        print("Метрики на отложенной выборке:", test_metrics)
        print(f"MAE базовой модели: {baseline_mae:,.0f} руб.")
        print(f"MAE прогноза по медиане обучающей выборки: {median_mae:,.0f} руб.")

        reg = model.regressor_.named_steps["regressor"]
        mlflow.log_dict(dict(zip(FEATURE_COLS, map(float, reg.coef_), strict=True)), "coefficients.json")

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=X_test.head(3),
        )

        with tempfile.TemporaryDirectory() as tmp:
            pred_path = os.path.join(tmp, "test_predictions.csv")
            pd.DataFrame({
                **({"id": df.iloc[test_indices]["id"].values} if "id" in df else {}),
                **{c: X_test[c].values for c in FEATURE_COLS},
                "y_true": y_test.values,
                "y_pred": y_pred_test,
                "abs_error": np.abs(y_test.values - y_pred_test),
            }).to_csv(pred_path, index=False)
            mlflow.log_artifact(pred_path, artifact_path="predictions")

        print(f"\nИдентификатор запуска MLflow: {run.info.run_id}")
        if test_metrics["mae"] < min(baseline_mae, median_mae):
            model_name = os.getenv("MLFLOW_MODEL_NAME", "LinReg")
            alias = os.getenv("CHAMPION_TAG", "champion")
            version = mlflow.register_model(model_info.model_uri, model_name).version
            MlflowClient().set_registered_model_alias(model_name, alias, version)
            print(f"Модель {model_name} v{version} зарегистрирована как @{alias}.")
        else:
            print("Модель сохранена в эксперименте. По MAE она не превзошла оба базовых прогноза.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("features/train_features.csv"))
    parser.add_argument("--dataset-name", default="training")
    args = parser.parse_args()
    train(args.data, args.dataset_name)
