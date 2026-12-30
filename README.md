# Prediksi Oksigen Terlarut di Sungai

Memprediksi kadar O2 di stasiun target dari dua stasiun terdekat di hulu.

## Data
[Dissolved oxygen prediction in river water](https://www.kaggle.com/datasets/vbmokin/dissolved-oxygen-prediction-in-river-water)
oleh Vitalii Mokin, CC BY 4.0. Dipakai 145 baris data latih.

## Hasil (5-fold cross-validation)
| Model | MAE (mg/L) |
|---|---|
| Random Forest (O2_1, O2_2) | 1,31 |
| Baseline (salin O2_1) | 1,37 |

![Asli vs prediksi](actual_vs_predicted.png)

## Keterbatasan
- Hanya sedikit lebih baik dari baseline.
- Nilai rendah ditebak terlalu tinggi, nilai tinggi terlalu rendah.
- Data sedikit. Untuk belajar, bukan penilaian kualitas air.

## Menjalankan
    pip install pandas scikit-learn matplotlib
    python train.py