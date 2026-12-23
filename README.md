# Laporan Praktikum Modul 7 – Evaluasi Kinerja Model AI

| Komponen | Keterangan |
| :--- | :--- |
| **Nama** | Muhammad Aqsha Putra Rifani |
| **NIM** | 25343180 |
| **Mata Kuliah** | Artificial Intelligence (`INF.62.0016`) – Semester III |
| **Topik** | Evaluasi Kinerja Model AI (Pertemuan ke-10) |
| **Dosen Pengampu** | Dr. Yeka Hendriyani, S.Kom., M.Kom |
| **Program Studi** | S1 Informatika, Fakultas Teknik, Universitas Negeri Padang |
| **File Program** | [`evaluasi_model_ai.py`](evaluasi_model_ai.py) |

---

## 1. Deskripsi Dataset, Fitur, Label Positif, dan Pembagian Data

Dataset yang digunakan pada praktikum ini merupakan dataset sintetis dari Modul 6 yang berisi **12 baris data mahasiswa** untuk memprediksi risiko *drop out*.

- **Jumlah Kelas**: 2 kelas (klasifikasi biner)
  - **Kelas Positif (`1`)**: `Risiko Drop Out` (5 data)
  - **Kelas Negatif (`0`)**: `Risiko Rendah` (7 data)
- **Fitur (3 variabel numerik)**:
  1. `IPK` (Indeks Prestasi Kumulatif)
  2. `Kehadiran` (persentase kehadiran kuliah, `%`)
  3. `SKS Tidak Lulus` (jumlah SKS mata kuliah yang tidak lulus)
- **Pembagian Data Latih dan Data Uji**:
  - Menggunakan `train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)`.
  - **Data Latih (`X_train`, `y_train`)**: 9 data (75%), terdiri dari 5 data kelas `0` dan 4 data kelas `1`.
  - **Data Uji (`X_test`, `y_test`)**: 3 data (25%), terdiri dari 2 data kelas `0` dan 1 data kelas `1`.
  - Penggunaan parameter `stratify=y` memastikan proporsi kelas pada data latih dan data uji tetap seimbang, sedangkan `StandardScaler` diletakkan di dalam `Pipeline` bersama `MLPClassifier` agar parameter penskalaan hanya dipelajari dari data latih (mencegah *data leakage*).

---

## 2. Kode Program, Hasil Confusion Matrix, dan Metrik Evaluasi

### 2.1 Kode Program (`evaluasi_model_ai.py`)

Seluruh rangkaian **Percobaan 1**, **Percobaan 2**, dan **Percobaan 3** digabungkan dalam satu berkas [`evaluasi_model_ai.py`](evaluasi_model_ai.py):

```python
"""
Modul 7 - Praktikum Artificial Intelligence
Topik : Evaluasi Kinerja Model AI (Percobaan 1 - 3)
Nama  : Muhammad Aqsha Putra Rifani
NIM   : 25343180
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay,
)
from sklearn.dummy import DummyClassifier


def main():
    # ==========================================================
    # PERCOBAAN 1 - Evaluasi Model MLP dari Modul 6
    # ==========================================================
    print("=" * 60)
    print("PERCOBAAN 1 - Evaluasi Model MLP dari Modul 6")
    print("=" * 60)

    # Fitur: [IPK, Kehadiran (%), SKS Tidak Lulus]
    X = np.array([
        [3.5, 95, 0], [3.2, 90, 1], [2.8, 80, 2], [2.1, 60, 5],
        [1.8, 50, 7], [3.8, 98, 0], [2.5, 70, 3], [1.5, 40, 8],
        [3.0, 85, 1], [2.0, 55, 6], [3.6, 93, 0], [2.3, 65, 4],
    ])
    # Label: 0 = Risiko Rendah, 1 = Risiko Drop Out
    y = np.array([0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(6,),
            activation='relu',
            max_iter=2000,
            random_state=42,
        ),
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print('Aktual:', y_test)
    print('Prediksi:', y_pred)
    print('Confusion matrix [0,1]:')
    print(confusion_matrix(y_test, y_pred, labels=[0, 1]))
    print('Accuracy :', accuracy_score(y_test, y_pred))
    print('Precision:', precision_score(y_test, y_pred, zero_division=0))
    print('Recall   :', recall_score(y_test, y_pred, zero_division=0))
    print('F1-score :', f1_score(y_test, y_pred, zero_division=0))
    print('\nClassification Report:')
    print(classification_report(y_test, y_pred, labels=[0, 1], zero_division=0))

    # ==========================================================
    # PERCOBAAN 2 - Visualisasi Confusion Matrix
    # ==========================================================
    print("=" * 60)
    print("PERCOBAAN 2 - Visualisasi Confusion Matrix")
    print("=" * 60)

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        labels=[0, 1],
        display_labels=['Risiko Rendah', 'Risiko Drop Out'],
        cmap='Blues',
        values_format='d',
    )
    plt.title('Confusion Matrix – Model Risiko Drop Out')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150)
    print("Visualisasi confusion matrix disimpan ke 'confusion_matrix.png'.")
    plt.show()

    # ==========================================================
    # PERCOBAAN 3 - Membandingkan dengan Baseline
    # ==========================================================
    print("=" * 60)
    print("PERCOBAAN 3 - Membandingkan dengan Baseline")
    print("=" * 60)

    baseline = DummyClassifier(strategy='most_frequent')
    baseline.fit(X_train, y_train)
    y_base = baseline.predict(X_test)

    print('Prediksi Baseline:', y_base)
    for nama, pred in [('Baseline', y_base), ('MLP', y_pred)]:
        print(
            nama,
            'accuracy=', round(accuracy_score(y_test, pred), 3),
            'precision=', round(precision_score(y_test, pred, zero_division=0), 3),
            'recall=', round(recall_score(y_test, pred, zero_division=0), 3),
            'f1=', round(f1_score(y_test, pred, zero_division=0), 3),
        )


if __name__ == '__main__':
    main()
```

### 2.2 Output Program

```text
============================================================
PERCOBAAN 1 - Evaluasi Model MLP dari Modul 6
============================================================
Aktual: [1 0 0]
Prediksi: [1 0 0]
Confusion matrix [0,1]:
[[2 0]
 [0 1]]
Accuracy : 1.0
Precision: 1.0
Recall   : 1.0
F1-score : 1.0

Classification Report:
              precision    recall  f1-score   support

           0       1.00      1.00      1.00         2
           1       1.00      1.00      1.00         1

    accuracy                           1.00         3
   macro avg       1.00      1.00      1.00         3
weighted avg       1.00      1.00      1.00         3

============================================================
PERCOBAAN 2 - Visualisasi Confusion Matrix
============================================================
Visualisasi confusion matrix disimpan ke 'confusion_matrix.png'.
============================================================
PERCOBAAN 3 - Membandingkan dengan Baseline
============================================================
Prediksi Baseline: [0 0 0]
Baseline accuracy= 0.667 precision= 0.0 recall= 0.0 f1= 0.0
MLP accuracy= 1.0 precision= 1.0 recall= 1.0 f1= 1.0
```

### 2.3 Visualisasi dan Identifikasi Sel Confusion Matrix

![Confusion Matrix – Model Risiko Drop Out](confusion_matrix.png)

Berdasarkan `confusion_matrix(y_test, y_pred, labels=[0, 1])`, identifikasi keempat sel adalah:

| Aktual \ Prediksi | Prediksi `0` (Risiko Rendah) | Prediksi `1` (Risiko Drop Out) |
| :--- | :---: | :---: |
| **Aktual `0` (Risiko Rendah)** | **TN = 2** | **FP = 0** |
| **Aktual `1` (Risiko Drop Out)** | **FN = 0** | **TP = 1** |

- **True Positive (TP = 1)**: 1 mahasiswa berisiko *drop out* berhasil diprediksi sebagai berisiko *drop out*.
- **True Negative (TN = 2)**: 2 mahasiswa berisiko rendah berhasil diprediksi sebagai berisiko rendah.
- **False Positive (FP = 0)**: Tidak ada mahasiswa berisiko rendah yang salah ditandai sebagai berisiko *drop out*.
- **False Negative (FN = 0)**: Tidak ada mahasiswa berisiko *drop out* yang terlewat oleh model.

**Jenis kesalahan yang paling perlu dikurangi**:
Dalam konteks sistem informasi akademik untuk deteksi dini mahasiswa berisiko *drop out*, **False Negative (FN)** merupakan jenis kesalahan yang paling kritis untuk dikurangi. Jika terjadi FN, mahasiswa yang sebenarnya membutuhkan bimbingan atau intervensi akademik tidak terdeteksi oleh sistem sehingga berpotensi gagal menyelesaikan studi. Sebaliknya, **False Positive (FP)** hanya menyebabkan pemantauan atau konseling tambahan kepada mahasiswa yang sebenarnya aman, yang dampaknya jauh lebih ringan dibandingkan risiko kehilangan mahasiswa akibat *drop out*.

---

## 3. Contoh Perhitungan Manual Sesuai Eksperimen

Dari *confusion matrix* hasil eksperimen pada **3 data uji** diperoleh nilai:
$$\text{TP} = 1, \quad \text{TN} = 2, \quad \text{FP} = 0, \quad \text{FN} = 0$$

Perhitungan manual keempat metrik evaluasi:

1. **Accuracy** (proporsi seluruh prediksi yang benar):
   $$\text{Accuracy} = \frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}} = \frac{1 + 2}{1 + 2 + 0 + 0} = \frac{3}{3} = 1{,}000 = 100\%$$

2. **Precision** (dari prediksi berisiko, berapa yang benar-benar berisiko):
   $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}} = \frac{1}{1 + 0} = \frac{1}{1} = 1{,}000 = 100\%$$

3. **Recall** (dari seluruh mahasiswa berisiko aktual, berapa yang terdeteksi):
   $$\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}} = \frac{1}{1 + 0} = \frac{1}{1} = 1{,}000 = 100\%$$

4. **F1-score** (rata-rata harmonik *precision* dan *recall*):
   $$\text{F1-score} = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2 \times 1{,}000 \times 1{,}000}{1{,}000 + 1{,}000} = \frac{2}{2} = 1{,}000 = 100\%$$

Seluruh hasil perhitungan manual ini sesuai dengan output `scikit-learn` pada Percobaan 1 (`1.0` untuk keempat metrik).

---

## 4. Perbandingan MLP dengan Baseline dan Analisis Hasil

Pada **Percobaan 3**, model `MLPClassifier` dibandingkan dengan `DummyClassifier(strategy='most_frequent')` yang selalu memprediksi kelas mayoritas pada data latih (`0` / Risiko Rendah):

| Model | Prediksi (`y_test = [1, 0, 0]`) | Accuracy | Precision | Recall | F1-score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`DummyClassifier`)** | `[0, 0, 0]` | `0.667` | `0.000` | `0.000` | `0.000` |
| **MLP (`StandardScaler + MLPClassifier`)** | `[1, 0, 0]` | `1.000` | `1.000` | `1.000` | `1.000` |

**Analisis Perbedaan Hasil**:
- Model **Baseline** memperoleh akurasi `0.667` (66,7%) hanya karena 2 dari 3 data uji kebetulan berasal dari kelas mayoritas (`0`). Namun, model ini sama sekali gagal mengenali kelas positif (`Risiko Drop Out`), sehingga nilai `precision`, `recall`, dan `f1` semuanya `0.0`.
- Model **MLP** mampu mempelajari pola hubungan antara `IPK`, `Kehadiran`, dan `SKS Tidak Lulus` terhadap status risiko mahasiswa, sehingga dapat membedakan kelas `1` dan kelas `0` secara tepat pada data uji (`accuracy = 1.0`, `precision = 1.0`, `recall = 1.0`, `f1 = 1.0`).
- Hal ini menunjukkan bahwa MLP memberikan manfaat nyata dibandingkan strategi tebakan kelas mayoritas. Meski demikian, karena jumlah data uji sangat kecil (hanya 3 sampel), hasil sempurna pada satu kali pembagian data belum cukup untuk menyimpulkan superioritas model secara mutlak.

---

## 5. Keterbatasan Dataset, Potensi Bias, dan Kesimpulan

### 5.1 Keterbatasan Dataset dan Potensi Bias
- **Ukuran Dataset Sangat Kecil**: Total hanya 12 baris data (9 latih, 3 uji). Pada ukuran data uji sekecil ini, kesalahan pada 1 sampel saja akan langsung menurunkan akurasi sebesar 33,3%. Evaluasi dari satu kali *split* sangat tidak stabil dan rentan terhadap variasi pembagian data.
- **Data Sintetis & Fitur Terbatas**: Dataset hanya digunakan untuk demonstrasi alur kerja dan hanya memuat 3 fitur akademik kuantitatif (`IPK`, `Kehadiran`, `SKS Tidak Lulus`). Di dunia nyata, risiko *drop out* juga dipengaruhi faktor lain seperti kondisi finansial, beban kerja, dan kesehatan mental.
- **Potensi Bias Ketidakseimbangan Kelas**: Kelas `0` (7 data) lebih banyak dari kelas `1` (5 data). Pada dataset akademik nyata yang jauh lebih timpang (misalnya mayoritas mahasiswa tidak *drop out*), metrik *accuracy* dapat tampak tinggi meskipun model gagal mendeteksi mahasiswa berisiko.

### 5.2 Kesimpulan
1. Evaluasi model AI harus dilakukan pada data uji yang terpisah dari data latih dengan *preprocessing* (`StandardScaler`) di dalam `Pipeline` untuk mencegah *data leakage*.
2. Pada Percobaan 1–3, model `MLPClassifier` berhasil mengklasifikasikan seluruh 3 data uji dengan tepat (`TP=1, TN=2, FP=0, FN=0`), menghasilkan `Accuracy = 1.0`, `Precision = 1.0`, `Recall = 1.0`, dan `F1-score = 1.0`, jauh lebih bermakna dibandingkan model *baseline* (`Accuracy = 0.667`, `Recall = 0.0`).
3. Untuk sistem peringatan dini akademik, meminimalkan **False Negative (FN)** sangat krusial agar mahasiswa yang membutuhkan pendampingan tidak terlewat.

---

## 6. Refleksi dan Tindak Lanjut

1. **Metrik Paling Relevan**: `Recall` (dan `F1-score` sebagai penyeimbang dengan `Precision`) merupakan metrik paling relevan pada kasus deteksi risiko *drop out*, karena tujuan utama sistem adalah menangkap sebanyak mungkin mahasiswa yang benar-benar berisiko (menekan FN).
2. **Mengapa Accuracy Tinggi Belum Tentu Model Baik**: Pada data tidak seimbang, model *baseline* yang selalu menebak kelas mayoritas bisa mendapatkan akurasi tinggi (misalnya 66,7% pada eksperimen ini atau 95% pada rasio 95:5) padahal `Recall` kelas risiko bernilai `0%`.
3. **Keterbatasan Evaluasi pada Data Kecil**: Satu kali pembagian *train/test* pada 12 data menghasilkan varians evaluasi yang tinggi dan berisiko memberikan gambaran performa yang terlalu optimistis.
4. **Usulan untuk Modul 8 / Pertemuan ke-11**: Menambah jumlah sampel data yang lebih representatif, menerapkan *Stratified K-Fold Cross-Validation* agar evaluasi lebih stabil, serta melakukan *hyperparameter tuning* dan analisis kesalahan pada kasus-kasus batas (*borderline cases*).
