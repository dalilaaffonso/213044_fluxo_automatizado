#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gera relatório Markdown profissional a partir de run_models_results.json.

Dependências: numpy, scipy, matplotlib.
Por padrão lê results/run_models_results.json e grava:
- results/performance_report.md
- results/performance_report_assets/*.png

A inferência estatística usa as cinco partições holdout pareadas (uma por semente).
Os 25 resultados de CV são apresentados como resumo descritivo, não como amostras
independentes, pois folds e repetições compartilham observações de treino.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon


ROOT = Path(__file__).resolve().parent
DISPLAY_NAMES = {
    "linear_regression": "Regressão linear",
    "knn": "KNN",
    "svr_svc_regression_variant": "SVR",
    "random_forest": "Random Forest",
}
METRICS = {
    "r2": {"label": "R²", "direction": "max", "unit": "adimensional"},
    "rmse": {"label": "RMSE", "direction": "min", "unit": "unidades do alvo"},
    "mape_percent": {"label": "MAPE", "direction": "min", "unit": "%"},
}
COLORS = ["#0072B2", "#009E73", "#CC79A7", "#D55E00"]


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    required = {"dataset", "protocol", "models", "summary", "runs"}
    missing = required - set(data)
    if missing:
        raise ValueError(f"JSON sem campos necessários: {sorted(missing)}")
    model_ids = list(data["models"])
    if len(model_ids) < 2:
        raise ValueError("São necessários ao menos dois modelos para comparação.")
    return data


def metric_value(run: dict[str, Any], model_id: str, phase: str, metric: str, fold_idx: int | None = None) -> float:
    model = run["models"][model_id]
    if phase == "holdout":
        value = model["holdout_test"]["metrics"][metric]
    elif phase == "cv":
        value = model["cross_validation"]["folds"][fold_idx]["metrics"][metric]
    else:
        raise ValueError(phase)
    if value is None or not math.isfinite(float(value)):
        raise ValueError(f"Métrica indisponível: {phase}/{model_id}/{metric}")
    return float(value)


def composite_scores(values_by_model: dict[str, dict[str, float]], model_ids: list[str]) -> dict[str, float]:
    """Equal-weight Borda score across metrics, range [0,1], higher is better."""
    scores = {model_id: [] for model_id in model_ids}
    for metric, spec in METRICS.items():
        raw = np.array([values_by_model[model_id][metric] for model_id in model_ids], dtype=float)
        oriented = raw if spec["direction"] == "max" else -raw
        ranks = rankdata(-oriented, method="average")  # rank 1 = best
        denominator = max(1, len(model_ids) - 1)
        for model_id, rank in zip(model_ids, ranks):
            scores[model_id].append(1.0 - (float(rank) - 1.0) / denominator)
    return {model_id: float(np.mean(scores[model_id])) for model_id in model_ids}


def build_observations(data: dict[str, Any], model_ids: list[str]) -> dict[str, Any]:
    runs = data["runs"]
    n_folds = int(data["protocol"]["folds"])
    holdout = {m: {metric: [] for metric in METRICS} for m in model_ids}
    cv = {m: {metric: [] for metric in METRICS} for m in model_ids}
    holdout_cpi = {m: [] for m in model_ids}
    cv_cpi = {m: [] for m in model_ids}

    # Holdout metrics and CPI are paired by seed/run.
    for run in runs:
        vals = {m: {} for m in model_ids}
        for m in model_ids:
            for metric in METRICS:
                v = metric_value(run, m, "holdout", metric)
                vals[m][metric] = v
                holdout[m][metric].append(v)
        scores = composite_scores(vals, model_ids)
        for m in model_ids:
            holdout_cpi[m].append(scores[m])

    # CV folds are summarized descriptively and paired by repetition/fold.
    for run in runs:
        for fold_idx in range(n_folds):
            vals = {m: {} for m in model_ids}
            for m in model_ids:
                for metric in METRICS:
                    v = metric_value(run, m, "cv", metric, fold_idx)
                    vals[m][metric] = v
                    cv[m][metric].append(v)
            scores = composite_scores(vals, model_ids)
            for m in model_ids:
                cv_cpi[m].append(scores[m])
    return {
        "holdout": holdout,
        "cv": cv,
        "holdout_cpi": holdout_cpi,
        "cv_cpi": cv_cpi,
        "n_holdout": len(runs),
        "n_cv": len(runs) * n_folds,
    }


def mean_sd(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    return float(np.mean(arr)), (float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0)


def fmt_mean_sd(values: list[float], digits: int = 3, suffix: str = "") -> str:
    mean, sd = mean_sd(values)
    return f"{mean:.{digits}f} ± {sd:.{digits}f}{suffix}"


def fmt_mean_sd_percent(values: list[float], digits: int = 2) -> str:
    mean, sd = mean_sd(values)
    return f"{mean:.{digits}f}% ± {sd:.{digits}f}%"


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in original order."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        candidate = min(1.0, (m - rank) * p[idx])
        running_max = max(running_max, candidate)
        adjusted[idx] = running_max
    return adjusted.tolist()


def wilcoxon_paired(a: list[float], b: list[float]) -> tuple[float, float]:
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diff = x - y
    if np.allclose(diff, 0.0, rtol=0.0, atol=1e-12):
        return 0.0, 1.0
    # For the small number of paired holdout partitions, use the exact two-sided test.
    result = wilcoxon(x, y, alternative="two-sided", zero_method="wilcox", method="exact")
    return float(result.statistic), float(result.pvalue)


def statistical_tests(observations: dict[str, Any], model_ids: list[str]) -> dict[str, Any]:
    # Treat four endpoints (three metrics plus composite index) as one family for
    # pairwise Holm adjustment; adjust the four omnibus tests in a separate family.
    endpoints = {
        metric: {model_id: observations["holdout"][model_id][metric] for model_id in model_ids}
        for metric in METRICS
    }
    endpoints["cpi"] = observations["holdout_cpi"]
    omnibus = []
    pairwise = []
    for endpoint, by_model in endpoints.items():
        samples = [by_model[m] for m in model_ids]
        if all(np.allclose(samples[0], x, rtol=0.0, atol=1e-12) for x in samples[1:]):
            statistic, pvalue = 0.0, 1.0
        else:
            result = friedmanchisquare(*samples)
            statistic, pvalue = float(result.statistic), float(result.pvalue)
        omnibus.append({"endpoint": endpoint, "statistic": statistic, "p_raw": pvalue})
        for model_a, model_b in itertools.combinations(model_ids, 2):
            # Oriented difference is positive when model A is better than model B.
            vals_a = by_model[model_a]
            vals_b = by_model[model_b]
            if endpoint in METRICS and METRICS[endpoint]["direction"] == "min":
                oriented_diff = np.asarray(vals_b) - np.asarray(vals_a)
            else:
                oriented_diff = np.asarray(vals_a) - np.asarray(vals_b)
            statistic, pvalue = wilcoxon_paired(vals_a, vals_b)
            pairwise.append({
                "endpoint": endpoint,
                "model_a": model_a,
                "model_b": model_b,
                "n_pairs": len(vals_a),
                "median_difference_a_minus_b": float(np.median(np.asarray(vals_a) - np.asarray(vals_b))),
                "median_oriented_difference": float(np.median(oriented_diff)),
                "statistic": statistic,
                "p_raw": pvalue,
            })
    omnibus_adj = holm_adjust([x["p_raw"] for x in omnibus])
    for row, adjusted in zip(omnibus, omnibus_adj):
        row["p_holm"] = adjusted
        row["significant_0_05"] = adjusted < 0.05
    pair_adj = holm_adjust([x["p_raw"] for x in pairwise])
    for row, adjusted in zip(pairwise, pair_adj):
        row["p_holm"] = adjusted
        row["significant_0_05"] = adjusted < 0.05
    return {"omnibus": omnibus, "pairwise": pairwise}


def write_figures(data: dict[str, Any], observations: dict[str, Any], model_ids: list[str], assets_dir: Path) -> dict[str, str]:
    assets_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 220,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    names = [DISPLAY_NAMES.get(m, m) for m in model_ids]
    paths: dict[str, str] = {}

    # Figure 1: paired holdout observations with mean ± SD; one panel per metric.
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1), constrained_layout=True)
    for ax, metric in zip(axes, METRICS):
        spec = METRICS[metric]
        groups = [observations["holdout"][m][metric] for m in model_ids]
        bp = ax.boxplot(groups, patch_artist=True, widths=0.56, showfliers=False,
                        medianprops={"color": "#222222", "linewidth": 1.4},
                        whiskerprops={"color": "#666666"}, capprops={"color": "#666666"})
        for patch, color in zip(bp["boxes"], COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.20)
            patch.set_edgecolor(color)
        for idx, (values, color) in enumerate(zip(groups, COLORS), start=1):
            jitter = np.linspace(-0.055, 0.055, len(values)) if len(values) > 1 else [0]
            ax.scatter(idx + jitter, values, s=24, color=color, edgecolor="white", linewidth=0.4, zorder=3)
            mean, sd = mean_sd(values)
            ax.errorbar(idx, mean, yerr=sd, fmt="D", color="#1A1A1A", ecolor="#1A1A1A",
                        markersize=4, capsize=3, linewidth=1.0, zorder=4)
        ax.set_xticks(range(1, len(names) + 1), names, rotation=24, ha="right")
        ax.set_title(f"{spec['label']} ({'maior é melhor' if spec['direction']=='max' else 'menor é melhor'})")
        ax.set_ylabel(spec["unit"] if spec["unit"] != "adimensional" else spec["label"])
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    fig.suptitle("Desempenho no conjunto de teste por semente", fontsize=13, fontweight="bold")
    fig.text(0.5, -0.03, "Pontos = cinco sementes; losango = média; barra = ±1 desvio-padrão; caixa = dispersão.",
             ha="center", fontsize=8, color="#444444")
    path = assets_dir / "figure_01_holdout_metrics.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    paths["holdout"] = path.name

    # Figure 2: cross-validation descriptive distributions (25 folds/model).
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1), constrained_layout=True)
    for ax, metric in zip(axes, METRICS):
        spec = METRICS[metric]
        groups = [observations["cv"][m][metric] for m in model_ids]
        bp = ax.boxplot(groups, patch_artist=True, widths=0.56, showfliers=False,
                        medianprops={"color": "#222222", "linewidth": 1.4},
                        whiskerprops={"color": "#666666"}, capprops={"color": "#666666"})
        for patch, color in zip(bp["boxes"], COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.20)
            patch.set_edgecolor(color)
        for idx, (values, color) in enumerate(zip(groups, COLORS), start=1):
            mean, sd = mean_sd(values)
            ax.errorbar(idx, mean, yerr=sd, fmt="D", color=color, ecolor=color,
                        markersize=4, capsize=3, linewidth=1.0, zorder=4)
        ax.set_xticks(range(1, len(names) + 1), names, rotation=24, ha="right")
        ax.set_title(f"{spec['label']} — validação cruzada")
        ax.set_ylabel(spec["unit"] if spec["unit"] != "adimensional" else spec["label"])
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    fig.suptitle("Distribuição descritiva entre folds de validação", fontsize=13, fontweight="bold")
    fig.text(0.5, -0.03, "25 valores por modelo (5 folds × 5 sementes); folds/repetições são dependentes.",
             ha="center", fontsize=8, color="#444444")
    path = assets_dir / "figure_02_cv_metrics.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    paths["cv"] = path.name

    # Figure 3: grouped mean ± SD, with shape distinguishing protocol.
    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    centers = np.arange(len(model_ids), dtype=float) * 1.25
    offsets = (-0.16, 0.16)
    for i, model_id in enumerate(model_ids):
        for values, offset, marker, label in (
            (observations["cv_cpi"][model_id], offsets[0], "s", "Validação cruzada"),
            (observations["holdout_cpi"][model_id], offsets[1], "o", "Teste reservado"),
        ):
            mean, sd = mean_sd(values)
            ax.errorbar(
                centers[i] + offset, mean, yerr=sd, fmt=marker, color=COLORS[i],
                markerfacecolor=COLORS[i], markeredgecolor="white", markersize=6,
                ecolor=COLORS[i], capsize=4, linewidth=1.3,
                label=label if i == 0 else None, zorder=3,
            )
    ax.set_xticks(centers, [DISPLAY_NAMES.get(m, m) for m in model_ids])
    ax.set_ylabel("Índice composto de desempenho (0–1; maior é melhor)")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.set_title("Índice composto por modelo e protocolo", fontweight="bold")
    path = assets_dir / "figure_03_composite_index.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    paths["composite"] = path.name

    return paths


def build_markdown(data: dict[str, Any], obs: dict[str, Any], stats: dict[str, Any], model_ids: list[str], figures: dict[str, str], input_path: Path) -> str:
    dataset = data["dataset"]
    protocol = data["protocol"]
    lines: list[str] = []
    lines += [
        f"# Relatório comparativo de desempenho dos modelos",
        "",
        f"**Dataset:** {dataset.get('name', '—')}  ",
        f"**Alvo:** `{dataset.get('target', '—')}`  ",
        f"**Data da análise:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  ",
        f"**Arquivo de resultados:** `{input_path.name}`  ",
        f"**Hash SHA-256 do CSV:** `{dataset.get('sha256', 'não informado')}`",
        "",
        "## Resumo",
        "",
        "Foram comparados quatro estimadores de regressão usando cinco partições holdout pareadas, geradas com sementes distintas. Em cada rodada, a validação cruzada 5-fold foi aplicada apenas ao conjunto de treino; o holdout de 25% foi reservado para avaliação após o ajuste final. O índice composto agrega R², RMSE e MAPE por postos normalizados com pesos iguais.",
        "",
    ]
    # identify best mean holdout metric and composite
    holdout_best = {}
    for metric, spec in METRICS.items():
        model = (max if spec["direction"] == "max" else min)(
            model_ids, key=lambda m: float(np.mean(obs["holdout"][m][metric]))
        )
        holdout_best[metric] = model
    cpi_best = max(model_ids, key=lambda m: float(np.mean(obs["holdout_cpi"][m])))
    lines.append(
        f"No holdout, a maior média de R² foi observada para **{DISPLAY_NAMES.get(holdout_best['r2'], holdout_best['r2'])}**; "
        f"o menor RMSE e o menor MAPE foram observados para **{DISPLAY_NAMES.get(holdout_best['rmse'], holdout_best['rmse'])}** e **{DISPLAY_NAMES.get(holdout_best['mape_percent'], holdout_best['mape_percent'])}**, respectivamente. "
        f"Pelo índice composto médio, a melhor posição foi de **{DISPLAY_NAMES.get(cpi_best, cpi_best)}**. Esses rankings são descritivos e não implicam diferença estatisticamente significativa."
    )
    lines += ["", "## 1. Métodos", ""]
    lines.append(
        f"A rotina `src/read_data.py` gerou, para cada semente, uma divisão aleatória simples de treino/teste ({protocol['test_size_fraction']:.0%}; sem estratificação explícita). A validação foi feita com `KFold(shuffle=True)` em {protocol['folds']} folds no treino; em seguida, cada modelo foi reajustado no treino completo e avaliado no holdout. Foram usadas as sementes: `{', '.join(map(str, protocol['seeds']))}`."
    )
    lines += [
        "",
        "Os estimadores foram: regressão linear; KNN (`k=5`, distância euclidiana); SVR com kernel RBF (`C=1`, `ε=0,1`); e Random Forest (`300` árvores). A padronização foi feita dentro dos pipelines de regressão linear, KNN e SVR, evitando vazamento entre folds. A floresta não foi escalonada.",
        "",
        "O alvo é contínuo. Portanto, o pedido por **SVC** foi implementado como **SVR** (Support Vector Regressor), sua variante de regressão; SVC, sem adaptação, é classificador e não produz previsões contínuas apropriadas às métricas de regressão.",
        "",
        "As métricas são R² (maior é melhor), RMSE (menor é melhor; unidade do alvo) e MAPE (menor é melhor; percentual). As tabelas apresentam média ± desvio-padrão amostral entre sementes no holdout e entre folds na CV.",
        "",
        "### Índice composto",
        "",
        "Para cada partição (semente no holdout; par rodada–fold na CV), cada modelo recebe um posto por métrica: R² em ordem decrescente; RMSE e MAPE em ordem crescente. Empates recebem posto médio. O escore de cada métrica é `1 − (posto − 1)/(M − 1)`, em que `M=4`; o **Índice Composto de Desempenho (ICD)** é a média simples dos três escores. Assim, ICD ∈ [0,1], e valores maiores indicam melhor posição relativa entre os modelos avaliados. Os pesos são iguais. O índice é relativo ao conjunto de modelos e não deve ser interpretado como medida absoluta de qualidade ou como substituto das métricas originais.",
        "",
        "## 2. Resultados",
        "",
        "### 2.1 Conjunto de teste reservado",
        "",
        "| Modelo | R² (média ± DP) | RMSE (média ± DP) | MAPE, % (média ± DP) | ICD (média ± DP) |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in model_ids:
        lines.append(
            f"| {DISPLAY_NAMES.get(m,m)} | {fmt_mean_sd(obs['holdout'][m]['r2'],4)} | "
            f"{fmt_mean_sd(obs['holdout'][m]['rmse'],4)} | {fmt_mean_sd_percent(obs['holdout'][m]['mape_percent'])} | "
            f"{fmt_mean_sd(obs['holdout_cpi'][m],3)} |"
        )
    lines += [
        "",
        f"![Figura 1 — Distribuições das métricas no holdout; pontos representam sementes e losangos as médias.](performance_report_assets/{figures['holdout']})",
        "",
        "### 2.2 Validação cruzada 5-fold",
        "",
        "| Modelo | R² (média ± DP) | RMSE (média ± DP) | MAPE, % (média ± DP) | ICD (média ± DP) |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in model_ids:
        lines.append(
            f"| {DISPLAY_NAMES.get(m,m)} | {fmt_mean_sd(obs['cv'][m]['r2'],4)} | "
            f"{fmt_mean_sd(obs['cv'][m]['rmse'],4)} | {fmt_mean_sd_percent(obs['cv'][m]['mape_percent'])} | "
            f"{fmt_mean_sd(obs['cv_cpi'][m],3)} |"
        )
    lines += [
        "",
        f"![Figura 2 — Distribuições descritivas das métricas nos folds de validação cruzada.](performance_report_assets/{figures['cv']})",
        "",
        f"![Figura 3 — Distribuição do índice composto na validação cruzada e no holdout.](performance_report_assets/{figures['composite']})",
        "",
        "## 3. Comparações estatísticas",
        "",
        "A inferência foi realizada sobre as **cinco avaliações holdout pareadas por semente**. Para cada desfecho, o teste de Friedman avaliou a hipótese global de desempenho equivalente entre os quatro modelos. As comparações pareadas foram feitas com Wilcoxon signed-rank bilateral. Os p-valores das quatro análises globais (R², RMSE, MAPE e ICD) foram ajustados por Holm; os 24 p-valores pareados (seis pares × quatro desfechos) também foram ajustados conjuntamente por Holm. O limiar descritivo foi α=0,05.",
        "",
        "### 3.1 Testes globais de Friedman",
        "",
        "| Desfecho | χ² de Friedman | gl | p bruto | p ajustado (Holm) | Evidência a 5%? |",
        "|---|---:|---:|---:|---:|---|",
    ]
    endpoint_labels = {**{k: v["label"] for k,v in METRICS.items()}, "cpi": "ICD"}
    for row in stats["omnibus"]:
        lines.append(
            f"| {endpoint_labels[row['endpoint']]} | {row['statistic']:.4f} | 3 | {row['p_raw']:.4f} | "
            f"{row['p_holm']:.4f} | {'Sim' if row['significant_0_05'] else 'Não'} |"
        )
    lines += [
        "",
        "### 3.2 Comparações pareadas de Wilcoxon",
        "",
        "A diferença reportada abaixo é **modelo A − modelo B** na escala original. Para RMSE/MAPE, valores negativos favorecem A; para R²/ICD, valores positivos favorecem A. `p ajustado` usa Holm sobre todas as 24 comparações pareadas.",
        "",
        "| Desfecho | Modelo A | Modelo B | Mediana da diferença A−B | W | p bruto | p ajustado (Holm) | Evidência a 5%? |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in stats["pairwise"]:
        label = endpoint_labels[row["endpoint"]]
        precision = 4 if row["endpoint"] in ("r2", "rmse", "cpi") else 3
        lines.append(
            f"| {label} | {DISPLAY_NAMES.get(row['model_a'],row['model_a'])} | {DISPLAY_NAMES.get(row['model_b'],row['model_b'])} | "
            f"{row['median_difference_a_minus_b']:.{precision}f} | {row['statistic']:.3f} | {row['p_raw']:.4f} | "
            f"{row['p_holm']:.4f} | {'Sim' if row['significant_0_05'] else 'Não'} |"
        )
    lines += [
        "",
        "## 4. Interpretação e limitações",
        "",
        "1. As métricas e o ICD devem ser lidos em conjunto; pequenas diferenças de médias não demonstram superioridade estatística.",
        "2. Há somente cinco partições holdout. A potência dos testes pareados é baixa, os p-valores exatos são discretos e a independência entre sementes não é completa, pois todas as divisões reutilizam o mesmo dataset. Resultados não significativos não provam equivalência.",
        "3. Os 25 folds da validação cruzada não foram usados como observações independentes nos testes inferenciais: folds e repetições compartilham observações e conjuntos de treino. A CV é reportada de forma descritiva para reduzir risco de pseudorreplicação.",
        "4. O ICD depende dos quatro modelos incluídos e de pesos iguais para R², RMSE e MAPE; a inclusão de outro modelo pode alterar os postos e os escores. O ranking não representa importância prática sem critérios do domínio.",
        "5. A configuração de hiperparâmetros foi mantida fixa; não houve busca/otimização de hiperparâmetros. As conclusões são condicionais a essa configuração, à divisão aleatória e ao dataset disponível.",
        "6. MAPE pode ser instável quando valores observados se aproximam de zero; neste dataset os valores do alvo são positivos, mas a limitação permanece para outras amostras.",
        "",
        "## 5. Reprodutibilidade",
        "",
        f"- Sementes: `{', '.join(map(str, protocol['seeds']))}`; folds: `{protocol['folds']}`; fração de teste: `{protocol['test_size_fraction']:.0%}`.",
        f"- Tamanho bruto do dataset: {dataset.get('raw_rows', '—')} linhas; atributos: {len(dataset.get('features', []))}; alvo: `{dataset.get('target', '—')}`.",
        f"- SHA-256 do CSV: `{dataset.get('sha256', '—')}`.",
        f"- Ambiente registrado no JSON: Python {data.get('environment',{}).get('python','—')}, scikit-learn {data.get('environment',{}).get('scikit_learn','—')}, NumPy {data.get('environment',{}).get('numpy','—')}.",
        "- O arquivo de entrada registra previsões por amostra, métricas por fold e semente, parâmetros dos modelos e metadados; consulte-o para reanálise.",
        "",
        "## Referência dos dados",
        "",
        f"{dataset.get('reference', 'Referência não especificada no JSON.')}",
        "",
        "---",
        "*Relatório gerado programaticamente a partir de `run_models_results.json`. Recomenda-se revisão metodológica antes de submissão/publicação.*",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results" / "run_models_results.json",
                        help="JSON produzido por run_models.py")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "performance_report.md",
                        help="Caminho do relatório Markdown")
    parser.add_argument("--assets-dir", type=Path, default=None,
                        help="Diretório para PNGs (padrão: <pasta do relatório>/performance_report_assets)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input.resolve()
    output_path = args.output.resolve()
    assets_dir = args.assets_dir.resolve() if args.assets_dir else output_path.parent / "performance_report_assets"
    data = load_json(input_path)
    model_ids = list(data["models"])
    if any(model_id not in DISPLAY_NAMES for model_id in model_ids):
        for model_id in model_ids:
            DISPLAY_NAMES.setdefault(model_id, model_id)
    obs = build_observations(data, model_ids)
    stats = statistical_tests(obs, model_ids)
    figures = write_figures(data, obs, model_ids, assets_dir)
    markdown = build_markdown(data, obs, stats, model_ids, figures, input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown, encoding="utf-8")
    print(f"Relatório: {output_path}")
    print(f"Figuras:   {assets_dir}")
    for row in stats["omnibus"]:
        print(f"Friedman {row['endpoint']}: statistic={row['statistic']:.4f}, p={row['p_raw']:.4f}, Holm={row['p_holm']:.4f}")


if __name__ == "__main__":
    main()
