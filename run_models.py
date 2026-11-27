#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compara quatro modelos de regressão em 5 rodadas com validação cruzada.

Protocolo por semente:
1. Usa src/read_data.py para gerar uma partição treino/teste de 75%/25%.
2. Compara os modelos em 5 folds embaralhados somente dentro do treino.
3. Ajusta cada modelo em todo o treino e calcula métricas no teste reservado.
4. Salva métricas, previsões por amostra, configuração e metadados em JSON.

O alvo UCS (Mpa) é contínuo; portanto, o pedido "SVC" é implementado como
SVR (Support Vector Regressor), a variante de regressão do método de vetores
suporte, necessária para R², RMSE e MAPE.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from read_data import read_data  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    """Converte tipos NumPy/Python para valores serializáveis em JSON."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if not np.all(np.isfinite(y_true)) or not np.all(np.isfinite(y_pred)):
        raise ValueError("Valores não finitos encontrados nas observações ou previsões.")
    if np.any(y_true == 0):
        mape = None  # MAPE é indefinido para observações iguais a zero.
    else:
        mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mape_percent": mape,
    }


def metric_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"n": len(rows)}
    for key in ("r2", "rmse", "mape_percent"):
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        if values:
            result[key] = {
                "mean": float(np.mean(values)),
                "std_sample": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
        else:
            result[key] = {"mean": None, "std_sample": None, "min": None, "max": None}
    return result


def build_model(name: str, seed: int) -> Any:
    """Cria estimadores; escalonamento é ajustado dentro de cada fold."""
    if name == "linear_regression":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ])
    if name == "knn":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", KNeighborsRegressor(n_neighbors=5, weights="uniform", p=2)),
        ])
    if name == "svr_svc_regression_variant":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale")),
        ])
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=300,
            random_state=seed,
            n_jobs=-1,
        )
    raise ValueError(f"Modelo desconhecido: {name}")


def model_configurations() -> dict[str, Any]:
    return {
        "linear_regression": {
            "estimator": "sklearn.linear_model.LinearRegression",
            "preprocessing": "StandardScaler dentro do pipeline/fold",
            "parameters": {"fit_intercept": True},
        },
        "knn": {
            "estimator": "sklearn.neighbors.KNeighborsRegressor",
            "preprocessing": "StandardScaler dentro do pipeline/fold",
            "parameters": {"n_neighbors": 5, "weights": "uniform", "p": 2},
        },
        "svr_svc_regression_variant": {
            "requested_name": "SVC",
            "estimator": "sklearn.svm.SVR (variante de regressão; alvo contínuo)",
            "preprocessing": "StandardScaler dentro do pipeline/fold",
            "parameters": {"kernel": "rbf", "C": 1.0, "epsilon": 0.1, "gamma": "scale"},
        },
        "random_forest": {
            "estimator": "sklearn.ensemble.RandomForestRegressor",
            "preprocessing": "nenhum (árvores não exigem escalonamento)",
            "parameters": {"n_estimators": 300, "random_state": "semente da rodada/fold", "n_jobs": -1},
        },
    }


def prediction_records(y_true: np.ndarray, y_pred: np.ndarray, indices: np.ndarray) -> list[dict[str, Any]]:
    records = []
    for idx, actual, predicted in zip(indices, y_true, y_pred):
        actual_f = float(actual)
        predicted_f = float(predicted)
        ape = None if actual_f == 0 else abs((actual_f - predicted_f) / actual_f) * 100.0
        records.append({
            "partition_index": int(idx),
            "actual": actual_f,
            "predicted": predicted_f,
            "residual_actual_minus_predicted": actual_f - predicted_f,
            "absolute_percentage_error": ape,
        })
    return records


def run(args: argparse.Namespace) -> dict[str, Any]:
    data_path = args.data_path.resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"CSV não encontrado: {data_path}")
    if len(args.seeds) != 5 or len(set(args.seeds)) != 5:
        raise ValueError("Informe exatamente cinco sementes distintas com --seeds.")
    if args.folds < 2:
        raise ValueError("--folds precisa ser pelo menos 2.")

    model_names = [
        "linear_regression",
        "knn",
        "svr_svc_regression_variant",
        "random_forest",
    ]
    all_runs: list[dict[str, Any]] = []
    cv_rows: dict[str, list[dict[str, Any]]] = {name: [] for name in model_names}
    test_rows: dict[str, list[dict[str, Any]]] = {name: [] for name in model_names}

    for run_number, seed in enumerate(args.seeds, start=1):
        # O split holdout é produzido pelo leitor existente (75% treino/25% teste).
        dataset = read_data(str(data_path), test_size=args.test_size, random_state=seed)
        x_train = np.asarray(dataset["X_train"], dtype=float)
        y_train = np.asarray(dataset["y_train"], dtype=float).reshape(-1)
        x_test = np.asarray(dataset["X_test"], dtype=float)
        y_test = np.asarray(dataset["y_test"], dtype=float).reshape(-1)

        if x_train.ndim != 2 or x_test.ndim != 2:
            raise ValueError("As matrizes de atributos devem ser bidimensionais.")
        if len(y_train) < args.folds:
            raise ValueError("Há menos observações no treino do que folds solicitados.")
        if not all(np.all(np.isfinite(arr)) for arr in (x_train, y_train, x_test, y_test)):
            raise ValueError("Dados não numéricos ou não finitos detectados após read_data().")

        splitter = KFold(n_splits=args.folds, shuffle=True, random_state=seed)
        model_results: dict[str, Any] = {}

        for model_name in model_names:
            fold_results = []
            for fold_number, (train_idx, valid_idx) in enumerate(splitter.split(x_train), start=1):
                fold_seed = (seed + fold_number) % (2**32 - 1)
                estimator = build_model(model_name, fold_seed)
                estimator.fit(x_train[train_idx], y_train[train_idx])
                validation_predictions = estimator.predict(x_train[valid_idx])
                fold_metrics = metrics(y_train[valid_idx], validation_predictions)
                fold_row = {"fold": fold_number, **fold_metrics}
                cv_rows[model_name].append(fold_row)
                fold_results.append({
                    "fold": fold_number,
                    "train_size": int(len(train_idx)),
                    "validation_size": int(len(valid_idx)),
                    "metrics": fold_metrics,
                    "validation_predictions": prediction_records(
                        y_train[valid_idx], validation_predictions, valid_idx
                    ),
                })

            final_seed = (seed + 10_000) % (2**32 - 1)
            final_estimator = build_model(model_name, final_seed)
            final_estimator.fit(x_train, y_train)
            test_predictions = final_estimator.predict(x_test)
            test_metrics = metrics(y_test, test_predictions)
            test_rows[model_name].append(test_metrics)

            model_results[model_name] = {
                "cross_validation": {
                    "folds": fold_results,
                    "summary": metric_summary([item["metrics"] for item in fold_results]),
                },
                "holdout_test": {
                    "metrics": test_metrics,
                    "n_samples": int(len(y_test)),
                    "predictions": prediction_records(
                        y_test, test_predictions, np.arange(len(y_test))
                    ),
                },
            }

        all_runs.append({
            "run": run_number,
            "random_seed": seed,
            "split": {
                "train_size": int(len(y_train)),
                "test_size": int(len(y_test)),
                "test_fraction": args.test_size,
                "features_count": int(x_train.shape[1]),
            },
            "models": model_results,
        })
        print(f"Rodada {run_number}/5 concluída (seed={seed}).", flush=True)

    summaries = {}
    for name in model_names:
        summaries[name] = {
            "cross_validation_all_folds": metric_summary(cv_rows[name]),
            "holdout_test_across_seeds": metric_summary(test_rows[name]),
        }

    return {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "UCS Oil and Gas Well",
            "path": str(data_path),
            "sha256": sha256_file(data_path),
            "size_bytes": data_path.stat().st_size,
            "raw_rows": int(pd.read_csv(data_path).shape[0]),
            "features": list(dataset["feature_names"]),
            "target": dataset["target_names"][0],
            "task": dataset["task"],
            "reader": "src/read_data.py::read_data",
            "reader_sha256": sha256_file(SRC_DIR / "read_data.py"),
            "reference": dataset["reference"],
        },
        "protocol": {
            "description": (
                "Cinco partições treino/teste independentes geradas por read_data(); "
                "5-fold CV embaralhado apenas no treino; ajuste final no treino completo "
                "e avaliação no holdout de cada semente."
            ),
            "runs": len(args.seeds),
            "seeds": args.seeds,
            "folds": args.folds,
            "splitter": "sklearn.model_selection.KFold(shuffle=True)",
            "test_size_fraction": args.test_size,
            "metrics": {
                "r2": "coeficiente de determinação (maior é melhor)",
                "rmse": "raiz do erro quadrático médio, nas unidades do alvo (menor é melhor)",
                "mape_percent": "erro percentual absoluto médio em porcentagem (menor é melhor)",
            },
            "mape_zero_policy": "null se houver qualquer y verdadeiro igual a zero",
            "reproducibility": "sementes explícitas; todas as sementes e parâmetros são salvos",
            "svc_note": (
                "O alvo é contínuo (regressão), então SVC de classificação foi interpretado como SVR."
            ),
        },
        "models": model_configurations(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "summary": summaries,
        "runs": all_runs,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-path", type=Path, default=ROOT / "data" / "data.csv",
        help="Caminho do CSV (padrão: data/data.csv relativo ao script).",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results" / "run_models_results.json",
        help="Caminho do JSON de resultados.",
    )
    parser.add_argument("--seeds", type=int, nargs=5, default=[2026, 2027, 2028, 2029, 2030],
                        help="Cinco sementes distintas (padrão: 2026 2027 2028 2029 2030).")
    parser.add_argument("--folds", type=int, default=5, help="Número de folds (padrão: 5).")
    parser.add_argument("--test-size", type=float, default=0.25,
                        help="Fração do holdout gerado por read_data (padrão: 0.25).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run(args)
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(json_safe(results), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(output_path)

    print(f"\nJSON salvo em: {output_path}")
    print("\nMétricas de holdout (média ± desvio-padrão entre sementes):")
    for model_name, result in results["summary"].items():
        summary = result["holdout_test_across_seeds"]
        print(
            f"{model_name:32} "
            f"R²={summary['r2']['mean']:.4f} ± {summary['r2']['std_sample']:.4f} | "
            f"RMSE={summary['rmse']['mean']:.4f} ± {summary['rmse']['std_sample']:.4f} | "
            f"MAPE={summary['mape_percent']['mean']:.2f}% ± "
            f"{summary['mape_percent']['std_sample']:.2f}%"
        )


if __name__ == "__main__":
    main()
