# Reels Attention Span Analysis

Project ini dibangun ulang dari nol dengan pendekatan yang lebih sederhana:
fokus pada visualisasi data dan statistik deskriptif, tanpa model regresi yang tidak informatif.

## File yang Dibutuhkan

Dataset asli harus tetap berada di:

```text
data/raw/reels_attention_span_dataset_12000.csv
```

## Install

Disarankan memakai virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Menjalankan Analisis

```powershell
.\.venv\Scripts\python.exe analyze_dataset.py
```

## Output

Script akan membuat folder `output/` berisi:

- `dataset_summary.json`
- `analysis_report.md`
- `tables/numeric_relationships.csv`
- `tables/categorical_group_summary.csv`
- `tables/categorical_tests.csv`
- `figures/attention_distribution.png`
- `figures/numeric_correlation_heatmap.png`
- `figures/numeric_scatterplots.png`
- `figures/categorical_boxplots.png`

## Fokus Analisis

Analisis ini menjawab pertanyaan sederhana:

1. Seperti apa distribusi `attention_span_score`?
2. Apakah fitur numerik memiliki hubungan yang berarti dengan `attention_span_score`?
3. Apakah rata-rata `attention_span_score` berbeda nyata antar `platform` dan `stress_level`?

Tujuan utamanya adalah menghasilkan analisis yang jujur, ringkas, dan mudah dijelaskan di presentasi.
