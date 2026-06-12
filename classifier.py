"""
Data Classification Using AI — K-Nearest Neighbors
====================================================
Project 2 | DecodeLabs Industrial Training Kit | Batch 2026
Author   : Sumair Ahmed
Domain   : Artificial Intelligence

Pipeline (IPO Framework):
  INPUT  → Iris Dataset + Feature Scaling
  PROCESS → Train-Test Split (80/20) + KNN Algorithm
  OUTPUT  → Confusion Matrix + F1 Score + Accuracy
"""

# ──────────────────────────────────────────────
#  IMPORTS
# ──────────────────────────────────────────────
import numpy as np
from sklearn.datasets        import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import StandardScaler
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.metrics         import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


# ──────────────────────────────────────────────
#  HELPER: Pretty printer
# ──────────────────────────────────────────────
def section(title: str) -> None:
    """Print a clearly separated section header."""
    print(f"\n{'=' * 55}")
    print(f"  {title}")
    print(f"{'=' * 55}")


def print_confusion_matrix(cm: np.ndarray, class_names: list) -> None:
    """Render a readable confusion matrix in the terminal."""
    header = f"{'':15}" + "".join(f"{name:>12}" for name in class_names)
    print(header)
    print("-" * (15 + 12 * len(class_names)))
    for i, row in enumerate(cm):
        label = f"Actual {class_names[i]:8}"
        values = "".join(f"{v:>12}" for v in row)
        print(label + values)


# ──────────────────────────────────────────────
#  PHASE 1 — INPUT: Load & Explore Dataset
# ──────────────────────────────────────────────
def load_and_explore() -> tuple:
    """
    Load the Iris benchmark dataset and print a brief data summary.

    Returns:
        X (ndarray): Feature matrix  [150 × 4]
        y (ndarray): Target labels   [150]
        feature_names (list): Column names
        class_names   (list): Species labels
    """
    section("PHASE 1 — INPUT: Loading the Iris Dataset")

    iris         = load_iris()
    X            = iris.data
    y            = iris.target
    feature_names = list(iris.feature_names)
    class_names   = list(iris.target_names)

    print(f"\n  Dataset       : Iris Benchmark (Fisher, 1936)")
    print(f"  Samples       : {X.shape[0]}")
    print(f"  Features      : {X.shape[1]}  → {feature_names}")
    print(f"  Classes       : {len(class_names)}  → {class_names}")
    print(f"  Class balance : {np.bincount(y).tolist()}  (perfectly balanced)")

    # Show a few sample rows
    print(f"\n  Sample rows (first 5):")
    print(f"  {'SepalLen':>10} {'SepalWid':>10} {'PetalLen':>10} {'PetalWid':>10} {'Class':>12}")
    print(f"  {'-'*52}")
    for i in range(5):
        row = X[i]
        print(f"  {row[0]:>10.1f} {row[1]:>10.1f} {row[2]:>10.1f} {row[3]:>10.1f} {class_names[y[i]]:>12}")

    return X, y, feature_names, class_names


# ──────────────────────────────────────────────
#  PHASE 1 — INPUT: Feature Scaling (The Gatekeeper)
# ──────────────────────────────────────────────
def scale_features(X_train: np.ndarray, X_test: np.ndarray) -> tuple:
    """
    Apply StandardScaler: mean=0, variance=1.
    Fit ONLY on training data to prevent data leakage.

    Returns:
        X_train_scaled, X_test_scaled, scaler
    """
    section("PHASE 1 — INPUT: Feature Scaling (StandardScaler)")

    scaler         = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   # fit + transform on train
    X_test_scaled  = scaler.transform(X_test)         # transform only on test

    print(f"\n  Scaling method : StandardScaler  (Mean=0, Variance=1)")
    print(f"  Training mean  : {scaler.mean_.round(2).tolist()}")
    print(f"  Training std   : {np.sqrt(scaler.var_).round(2).tolist()}")
    print(f"  Why scale?     : KNN is distance-based; unscaled features bias the metric.")

    return X_train_scaled, X_test_scaled, scaler


# ──────────────────────────────────────────────
#  PHASE 2 — PROCESS: Train-Test Split
# ──────────────────────────────────────────────
def split_data(X: np.ndarray, y: np.ndarray) -> tuple:
    """
    Randomly shuffle and split data: 80% train / 20% test.
    random_state=42 ensures reproducibility.

    Returns:
        X_train, X_test, y_train, y_test
    """
    section("PHASE 2 — PROCESS: Train-Test Split (80 / 20)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size    = 0.20,   # 20% held out for validation
        random_state = 42,     # reproducible shuffle
        stratify     = y,      # preserve class proportions
    )

    print(f"\n  Total samples  : {len(X)}")
    print(f"  Training set   : {len(X_train)} samples  (80%)")
    print(f"  Test set       : {len(X_test)} samples  (20%)")
    print(f"  Stratified     : Yes — class balance preserved in both splits")
    print(f"  Random seed    : 42 (reproducible)")

    return X_train, X_test, y_train, y_test


# ──────────────────────────────────────────────
#  PHASE 2 — PROCESS: KNN Model
# ──────────────────────────────────────────────
def train_knn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    k: int = 5,
) -> KNeighborsClassifier:
    """
    Instantiate and fit a K-Nearest Neighbors classifier.

    Args:
        k: Number of neighbours (The Proximity Principle).

    Returns:
        Trained KNeighborsClassifier
    """
    section(f"PHASE 2 — PROCESS: Training KNN  (k={k})")

    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)

    print(f"\n  Algorithm      : K-Nearest Neighbors (KNeighborsClassifier)")
    print(f"  K value        : {k}  (odd → avoids tie votes; near the 'elbow')")
    print(f"  Distance metric: Euclidean (default Minkowski p=2)")
    print(f"  Decision rule  : Majority vote among {k} nearest neighbours")
    print(f"\n  ✅ Model trained on {len(X_train)} samples.")

    return model


# ──────────────────────────────────────────────
#  PHASE 3 — OUTPUT: Evaluate Model
# ──────────────────────────────────────────────
def evaluate(
    model       : KNeighborsClassifier,
    X_test      : np.ndarray,
    y_test      : np.ndarray,
    class_names : list,
) -> None:
    """
    Predict on test set and print all evaluation metrics:
      - Accuracy
      - F1 Score (macro)
      - Confusion Matrix
      - Full Classification Report
    """
    section("PHASE 3 — OUTPUT: Model Evaluation")

    y_pred = model.predict(X_test)

    # ── Core metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1       = f1_score(y_test, y_pred, average="macro")
    cm       = confusion_matrix(y_test, y_pred)

    print(f"\n  Accuracy Score : {accuracy * 100:.2f}%")
    print(f"  F1 Score (macro): {f1:.4f}  ← harmonic mean of Precision & Recall")

    # ── Confusion Matrix
    print(f"\n  CONFUSION MATRIX:")
    print_confusion_matrix(cm, class_names)
    print(f"\n  Diagonal = correct predictions. Off-diagonal = misclassifications.")

    # ── Full classification report
    print(f"\n  CLASSIFICATION REPORT:")
    print(classification_report(y_test, y_pred, target_names=class_names))

    # ── Interpretation
    section("INTERPRETATION")
    print(f"""
  The KNN classifier (k=5) achieved {accuracy * 100:.1f}% accuracy on unseen data.
  The F1 Score of {f1:.2f} (close to 1.0) confirms the model has strong
  Precision AND Recall across all three Iris species — no class is
  being favoured or ignored. The confusion matrix confirms predictions
  are concentrated on the diagonal (correct), with minimal off-diagonal
  misclassifications.

  Key Learnings:
  ├─ StandardScaler was essential: KNN is distance-based, so raw
  │  unscaled features would bias results toward larger-magnitude columns.
  ├─ Stratified split preserved the 50/50/50 class balance.
  ├─ k=5 sits near the 'elbow' — neither overfitting (k=1) nor
  │  underfitting (k=100).
  └─ F1 Score > plain accuracy for multi-class evaluation.
    """)


# ──────────────────────────────────────────────
#  BONUS: Predict on custom user input
# ──────────────────────────────────────────────
def predict_custom(model: KNeighborsClassifier, scaler: StandardScaler, class_names: list) -> None:
    """Allow the user to classify a flower by entering its measurements."""
    section("BONUS — Predict a New Flower")

    print("\n  Enter the measurements of a new Iris flower to classify it.")
    print("  (Press Ctrl+C to skip)\n")

    try:
        sl = float(input("  Sepal Length (cm): "))
        sw = float(input("  Sepal Width  (cm): "))
        pl = float(input("  Petal Length (cm): "))
        pw = float(input("  Petal Width  (cm): "))

        sample        = np.array([[sl, sw, pl, pw]])
        sample_scaled = scaler.transform(sample)
        prediction    = model.predict(sample_scaled)[0]
        probabilities = model.predict_proba(sample_scaled)[0]

        print(f"\n  ✅ Predicted Species : {class_names[prediction].upper()}")
        print(f"\n  Confidence per class:")
        for i, name in enumerate(class_names):
            bar = "█" * int(probabilities[i] * 20)
            print(f"     {name:>12}  {bar:<20}  {probabilities[i]*100:.1f}%")

    except (ValueError, KeyboardInterrupt):
        print("\n  Skipping custom prediction.")


# ──────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────
def main() -> None:
    print("=" * 55)
    print("  Data Classification Using AI — KNN on Iris 🌸")
    print("  DecodeLabs | Batch 2026 | Sumair Ahmed")
    print("=" * 55)

    # IPO Pipeline
    X, y, feature_names, class_names = load_and_explore()
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_sc, X_test_sc, scaler    = scale_features(X_train, X_test)
    model                            = train_knn(X_train_sc, y_train, k=5)
    evaluate(model, X_test_sc, y_test, class_names)
    predict_custom(model, scaler, class_names)

    print("\n" + "=" * 55)
    print("  ✅  Pipeline Complete — Project 2 Done!")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
