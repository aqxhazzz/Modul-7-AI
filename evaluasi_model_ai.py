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
