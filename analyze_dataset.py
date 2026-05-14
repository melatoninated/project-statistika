from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import f_oneway, pearsonr


ROOT_DIR = Path(__file__).resolve().parent
RAW_DIR = ROOT_DIR / "data" / "raw"
OUTPUT_DIR = ROOT_DIR / "output"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"

TARGET_COLUMN = "attention_span_score"
NUMERIC_FEATURES = [
    "age",
    "reels_watch_time_hours",
    "daily_screen_time_hours",
    "sleep_hours",
    "focus_level",
    "task_completion_rate",
]
CATEGORICAL_FEATURES = ["platform", "stress_level"]


def ensure_directories() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    TABLES_DIR.mkdir(exist_ok=True)


def find_dataset() -> Path:
    csv_files = sorted(RAW_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            "Dataset tidak ditemukan. Simpan file CSV asli ke folder data/raw."
        )
    return csv_files[0]


def load_dataset() -> pd.DataFrame:
    dataset_path = find_dataset()
    dataframe = pd.read_csv(dataset_path)
    dataframe.columns = [column.strip() for column in dataframe.columns]
    return dataframe


def save_dataset_summary(dataframe: pd.DataFrame, dataset_path: Path) -> dict:
    summary = {
        "source_file": dataset_path.name,
        "rows": int(len(dataframe)),
        "columns": int(len(dataframe.columns)),
        "missing_values_total": int(dataframe.isna().sum().sum()),
        "target_column": TARGET_COLUMN,
        "target_mean": round(float(dataframe[TARGET_COLUMN].mean()), 4),
        "target_std": round(float(dataframe[TARGET_COLUMN].std()), 4),
        "target_min": round(float(dataframe[TARGET_COLUMN].min()), 4),
        "target_max": round(float(dataframe[TARGET_COLUMN].max()), 4),
    }

    with (OUTPUT_DIR / "dataset_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    return summary


def relationship_label(correlation_value: float) -> str:
    absolute_value = abs(correlation_value)
    if absolute_value < 0.1:
        return "negligible"
    if absolute_value < 0.3:
        return "weak"
    if absolute_value < 0.5:
        return "moderate"
    return "strong"


def analyze_numeric_relationships(dataframe: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []

    for feature in NUMERIC_FEATURES:
        correlation, p_value = pearsonr(dataframe[feature], dataframe[TARGET_COLUMN])
        rows.append(
            {
                "feature": feature,
                "pearson_r": round(float(correlation), 6),
                "p_value": round(float(p_value), 6),
                "relationship_strength": relationship_label(correlation),
            }
        )

    results = pd.DataFrame(rows).sort_values(
        by="pearson_r",
        key=lambda series: series.abs(),
        ascending=False,
    )
    results.to_csv(TABLES_DIR / "numeric_relationships.csv", index=False)
    return results


def analyze_categorical_relationships(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, float | str | int]] = []
    test_rows: list[dict[str, float | str]] = []

    for feature in CATEGORICAL_FEATURES:
        grouped = dataframe.groupby(feature)[TARGET_COLUMN]
        groups = [values.to_numpy() for _, values in grouped]
        f_statistic, p_value = f_oneway(*groups)

        means = grouped.mean()
        test_rows.append(
            {
                "feature": feature,
                "anova_f_statistic": round(float(f_statistic), 6),
                "anova_p_value": round(float(p_value), 6),
                "mean_range": round(float(means.max() - means.min()), 6),
            }
        )

        for category, values in grouped:
            summary_rows.append(
                {
                    "feature": feature,
                    "category": category,
                    "count": int(values.count()),
                    "mean_attention_span_score": round(float(values.mean()), 6),
                    "std_attention_span_score": round(float(values.std()), 6),
                }
            )

    summary_table = pd.DataFrame(summary_rows)
    test_table = pd.DataFrame(test_rows)

    summary_table.to_csv(TABLES_DIR / "categorical_group_summary.csv", index=False)
    test_table.to_csv(TABLES_DIR / "categorical_tests.csv", index=False)

    return summary_table, test_table


def save_distribution_plot(dataframe: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    sns.histplot(dataframe[TARGET_COLUMN], bins=25, kde=True, color="#2d6a4f")
    plt.title("Distribution of Attention Span Score")
    plt.xlabel("attention_span_score")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "attention_distribution.png", dpi=200)
    plt.close()


def save_correlation_heatmap(dataframe: pd.DataFrame) -> None:
    correlation_frame = dataframe[NUMERIC_FEATURES + [TARGET_COLUMN]].corr(numeric_only=True)
    plt.figure(figsize=(8, 6))
    sns.heatmap(correlation_frame, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "numeric_correlation_heatmap.png", dpi=200)
    plt.close()


def save_scatter_plots(dataframe: pd.DataFrame) -> None:
    chosen_features = [
        "reels_watch_time_hours",
        "daily_screen_time_hours",
        "sleep_hours",
        "focus_level",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    for axis, feature in zip(axes, chosen_features, strict=True):
        sns.regplot(
            data=dataframe,
            x=feature,
            y=TARGET_COLUMN,
            scatter_kws={"alpha": 0.25, "s": 18},
            line_kws={"color": "#c1121f"},
            ax=axis,
        )
        axis.set_title(f"{feature} vs {TARGET_COLUMN}")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "numeric_scatterplots.png", dpi=200)
    plt.close()


def save_boxplots(dataframe: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.boxplot(data=dataframe, x="platform", y=TARGET_COLUMN, ax=axes[0])
    axes[0].set_title("Attention Span by Platform")
    axes[0].tick_params(axis="x", rotation=15)

    sns.boxplot(data=dataframe, x="stress_level", y=TARGET_COLUMN, ax=axes[1], order=["Low", "Medium", "High"])
    axes[1].set_title("Attention Span by Stress Level")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "categorical_boxplots.png", dpi=200)
    plt.close()


def write_report(
    summary: dict,
    numeric_table: pd.DataFrame,
    categorical_tests: pd.DataFrame,
) -> None:
    top_numeric = numeric_table.iloc[0]
    platform_test = categorical_tests.loc[categorical_tests["feature"] == "platform"].iloc[0]
    stress_test = categorical_tests.loc[categorical_tests["feature"] == "stress_level"].iloc[0]

    lines = [
        "# Analysis Report",
        "",
        "## Dataset Overview",
        f"- File: {summary['source_file']}",
        f"- Rows: {summary['rows']}",
        f"- Columns: {summary['columns']}",
        f"- Missing values: {summary['missing_values_total']}",
        f"- Target: {summary['target_column']}",
        f"- Mean target value: {summary['target_mean']}",
        "",
        "## Key Findings",
        (
            f"- Korelasi numerik terbesar terhadap {TARGET_COLUMN} adalah "
            f"`{top_numeric['feature']}` dengan Pearson r = {top_numeric['pearson_r']}. "
            f"Ini masih termasuk hubungan `{top_numeric['relationship_strength']}`."
        ),
        (
            f"- Perbedaan rata-rata attention span antar platform kecil "
            f"(range mean = {platform_test['mean_range']}, p-value ANOVA = {platform_test['anova_p_value']})."
        ),
        (
            f"- Perbedaan rata-rata attention span antar level stres juga kecil "
            f"(range mean = {stress_test['mean_range']}, p-value ANOVA = {stress_test['anova_p_value']})."
        ),
        (
            "- Dengan jumlah data 12.000, p-value kecil bisa muncul walaupun efek praktisnya nyaris tidak ada. "
            "Karena itu, interpretasi utama difokuskan pada besar hubungan, bukan hanya signifikansi statistik."
        ),
        (
            "- Kesimpulan umum: dataset ini lebih kuat untuk visualisasi deskriptif daripada untuk membuat "
            "klaim prediktif yang kuat tentang attention span."
        ),
    ]

    with (OUTPUT_DIR / "analysis_report.md").open("w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def main() -> None:
    ensure_directories()
    dataframe = load_dataset()
    dataset_path = find_dataset()

    summary = save_dataset_summary(dataframe, dataset_path)
    numeric_table = analyze_numeric_relationships(dataframe)
    _, categorical_tests = analyze_categorical_relationships(dataframe)

    save_distribution_plot(dataframe)
    save_correlation_heatmap(dataframe)
    save_scatter_plots(dataframe)
    save_boxplots(dataframe)

    write_report(summary, numeric_table, categorical_tests)


if __name__ == "__main__":
    main()


def main() -> None:
    ensure_directories()
    dataset_path = find_dataset()
    dataframe = load_dataset()

    summary = save_dataset_summary(dataframe, dataset_path)
    numeric_table = analyze_numeric_relationships(dataframe)
    _, categorical_tests = analyze_categorical_relationships(dataframe)

    save_distribution_plot(dataframe)
    save_correlation_heatmap(dataframe)
    save_scatter_plots(dataframe)
    save_boxplots(dataframe)
    write_report(summary, numeric_table, categorical_tests)

    print("Analisis selesai. Hasil tersedia di folder output/.")


if __name__ == "__main__":
    main()
