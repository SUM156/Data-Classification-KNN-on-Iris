# 🌸 Data Classification Using AI — KNN on Iris

> **DecodeLabs Industrial Training Kit | Batch 2026**
> **Project 2 | Artificial Intelligence Track**
> **Author: Sumair Ahmed**

---

## 📌 Project Overview

This project implements a complete **Supervised Learning pipeline** using the **K-Nearest Neighbors (KNN)** algorithm to classify Iris flower species. It demonstrates the evolution from rule-based logic (Project 1) to data-driven intelligence — where the machine learns the rules *from data*.

The full **IPO (Input → Process → Output)** framework from the DecodeLabs brief is implemented end-to-end.

---

## 🧠 Concepts Covered

| Concept | Implementation |
|---|---|
| Dataset Loading | `sklearn.datasets.load_iris()` |
| Data Exploration | Shape, class balance, sample rows |
| Feature Scaling | `StandardScaler` — Mean=0, Variance=1 |
| Train-Test Split | 80% train / 20% test, stratified, shuffled |
| KNN Algorithm | `KNeighborsClassifier(n_neighbors=5)` |
| Model Evaluation | Accuracy, F1 Score, Confusion Matrix |
| Custom Prediction | Classify new flowers by measurement input |

---

## 🏗️ Pipeline Architecture

```
┌──────────────────────────────────────────────────┐
│               PROJECT 2 PIPELINE                 │
├────────────┬─────────────────────┬───────────────┤
│   INPUT    │      PROCESS        │    OUTPUT     │
│            │                     │               │
│ Iris Data  │  Train-Test Split   │ Confusion     │
│ (150×4)    │  (80% / 20%)        │ Matrix        │
│            │                     │               │
│ Standard   │  KNN Algorithm      │ F1 Score      │
│ Scaler     │  (k=5, Euclidean)   │ Accuracy      │
└────────────┴─────────────────────┴───────────────┘
```

---

## 📊 Dataset: The Iris Benchmark

| Property | Value |
|---|---|
| Samples | 150 (balanced) |
| Classes | 3 — Setosa, Versicolor, Virginica |
| Features | 4 — Sepal Length, Sepal Width, Petal Length, Petal Width |
| Source | `sklearn.datasets.load_iris()` |

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install scikit-learn numpy
```

### Run the Classifier

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/data-classification.git

# Navigate into the project folder
cd data-classification

# Run the pipeline
python3 classifier.py
```

---

## 📈 Results

```
Accuracy Score  : 93.33%
F1 Score (macro): 0.9327

CONFUSION MATRIX:
                setosa   versicolor   virginica
Actual setosa       10            0           0
Actual versicolor    0           10           0
Actual virginica     0            2           8

Classification Report:
              precision  recall  f1-score
setosa            1.00    1.00      1.00
versicolor        0.83    1.00      0.91
virginica         1.00    0.80      0.89
accuracy                            0.93
```

---

## 💡 Key Design Decisions

**Why StandardScaler?**
KNN is a distance-based algorithm. Without scaling, features with larger magnitudes (like Sepal Length in cm) dominate the Euclidean distance calculation and bias the model. StandardScaler brings all features to the same scale (mean=0, variance=1).

**Why k=5?**
- `k=1` → overfits to noise
- `k=100` → underfits, too generic
- `k=5` sits at the "elbow" — the optimal bias-variance tradeoff for this dataset

**Why F1 Score over raw accuracy?**
On balanced datasets F1 and accuracy are similar. However, F1 (harmonic mean of Precision & Recall) is a more robust metric for multi-class problems and becomes critical when class imbalance exists.

**Why stratified split?**
Stratification ensures each class (Setosa, Versicolor, Virginica) is proportionally represented in both training and test sets — preventing sampling bias.

---

## 📂 Project Structure

```
data-classification/
│
├── classifier.py     # Full ML pipeline (load → scale → train → evaluate)
├── README.md         # Project documentation
└── .gitignore        # Git ignore rules
```

---

## 🔁 Connection to Project 1

| Project 1 | Project 2 |
|---|---|
| Rules written manually by developer | Rules derived automatically from data |
| Dictionary lookup (exact match) | Euclidean distance (approximate match) |
| O(1) static response | Learned decision boundary |
| Deterministic | Probabilistic |

This mirrors the "From Keys to Vectors" conceptual bridge in the DecodeLabs brief.

---

## 📜 License

This project is part of the **DecodeLabs Internship Program — Batch 2026**.
Built for educational purposes.

---

*"We do not write the rules. We provide history, and the machine derives the logic."*
*— DecodeLabs, Module 02*
