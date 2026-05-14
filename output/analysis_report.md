# Analysis Report

## Dataset Overview
- File: reels_attention_span_dataset_12000.csv
- Rows: 12000
- Columns: 10
- Missing values: 0
- Target: attention_span_score
- Mean target value: 5.4848

## Key Findings
- Korelasi numerik terbesar terhadap attention_span_score adalah `age` dengan Pearson r = 0.027932. Ini masih termasuk hubungan `negligible`.
- Perbedaan rata-rata attention span antar platform kecil (range mean = 0.119943, p-value ANOVA = 0.063034).
- Perbedaan rata-rata attention span antar level stres juga kecil (range mean = 0.056062, p-value ANOVA = 0.608421).
- Dengan jumlah data 12.000, p-value kecil bisa muncul walaupun efek praktisnya nyaris tidak ada. Karena itu, interpretasi utama difokuskan pada besar hubungan, bukan hanya signifikansi statistik.
- Kesimpulan umum: dataset ini lebih kuat untuk visualisasi deskriptif daripada untuk membuat klaim prediktif yang kuat tentang attention span.