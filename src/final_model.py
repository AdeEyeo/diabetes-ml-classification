  """
  final_model.py
  SPC4004 Assessment 2 – Final Improved Model
  Pima Indians Diabetes Dataset – Binary Classification

  Improvements over initial version:
    - Missing value imputation (median, training set only)
    - Feature scaling (StandardScaler)
    - Stratified, reproducible train/test split
    - Logistic Regression vs Random Forest comparison
    - Comprehensive metrics: accuracy, precision, recall, F1, ROC-AUC
    - Stratified 5-fold cross-validation
    - Confusion matrix and ROC curve visualisations
  """

  import numpy as np
  import pandas as pd
  import matplotlib.pyplot as plt
  import seaborn as sns

  from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
  from sklearn.preprocessing import StandardScaler
  from sklearn.linear_model import LogisticRegression
  from sklearn.ensemble import RandomForestClassifier
  from sklearn.metrics import (
      accuracy_score,
      precision_score,
      recall_score,
      f1_score,
      roc_auc_score,
      roc_curve,
      confusion_matrix,
      classification_report,
  )


  # ── 1. Data Loading ───────────────────────────────────────────────────────────

  def load_data(filepath: str) -> pd.DataFrame:
      """Load CSV dataset and perform basic sanity checks."""
      df = pd.read_csv(filepath)
      assert "Outcome" in df.columns, "Target column 'Outcome' not found."
      print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns.")
      print(f"Class distribution:\n{df['Outcome'].value_counts()}\n")
      return df


  # ── 2. Preprocessing ──────────────────────────────────────────────────────────

  # Columns where 0 is physiologically implausible and encodes a missing value
  ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


  def preprocess(df: pd.DataFrame):
      """
      Replace zero values in selected columns with NaN, then separate
      features and target for downstream imputation.
      """
      df = df.copy()
      df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].replace(0, np.nan)
      X = df.drop("Outcome", axis=1)
      y = df["Outcome"]
      return X, y


  def impute_with_train_median(X_train: pd.DataFrame, X_test: pd.DataFrame):
      """
      Impute missing values using the training set median only.
      Applying training medians to the test set prevents data leakage.
      """
      train_medians = X_train.median()
      X_train_imputed = X_train.fillna(train_medians)
      X_test_imputed = X_test.fillna(train_medians)
      return X_train_imputed, X_test_imputed


  # ── 3. Model Training ─────────────────────────────────────────────────────────

  def build_models() -> dict:
      """Return a dictionary of models to compare."""
      return {
          "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
          "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
      }


  def train_and_evaluate(model, X_train, X_test, y_train, y_test, name: str) -> dict:
      """Fit a model and return a dictionary of evaluation metrics."""
      model.fit(X_train, y_train)
      y_pred = model.predict(X_test)
      y_prob = model.predict_proba(X_test)[:, 1]

      metrics = {
          "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
          "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
          "Recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
          "F1-Score":  round(f1_score(y_test, y_pred, zero_division=0), 4),
          "ROC-AUC":   round(roc_auc_score(y_test, y_prob), 4),
      }

      print(f"\n── {name} ──")
      for k, v in metrics.items():
          print(f"  {k}: {v}")
      print(f"\n  Classification Report:\n{classification_report(y_test, y_pred)}")

      return metrics, y_pred, y_prob


  # ── 4. Cross-Validation ───────────────────────────────────────────────────────

  def cross_validate_model(model, X, y, name: str, cv: int = 5):
      """Run stratified k-fold cross-validation and report mean ± std."""
      skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
      scores = cross_val_score(model, X, y, cv=skf, scoring="roc_auc")
      print(f"\n{name} – {cv}-Fold CV ROC-AUC: "
            f"{scores.mean():.4f} ± {scores.std():.4f}")


  # ── 5. Visualisation ──────────────────────────────────────────────────────────

  def plot_confusion_matrix(y_test, y_pred, model_name: str):
      """Save a labelled confusion matrix heatmap."""
      cm = confusion_matrix(y_test, y_pred)
      fig, ax = plt.subplots(figsize=(5, 4))
      sns.heatmap(
          cm, annot=True, fmt="d", cmap="Blues",
          xticklabels=["No Diabetes", "Diabetes"],
          yticklabels=["No Diabetes", "Diabetes"],
          ax=ax,
      )
      ax.set_xlabel("Predicted Label")
      ax.set_ylabel("True Label")
      ax.set_title(f"Confusion Matrix – {model_name}")
      plt.tight_layout()
      filename = f"confusion_matrix_{model_name.replace(' ', '_').lower()}.png"
      plt.savefig(f"notebooks/{filename}", dpi=150)
      plt.close()
      print(f"Saved: notebooks/{filename}")


  def plot_roc_curves(roc_data: list):
      """
      Plot ROC curves for all models on a single figure.
      roc_data: list of (name, y_test, y_prob) tuples
      """
      fig, ax = plt.subplots(figsize=(6, 5))
      for name, y_test, y_prob in roc_data:
          fpr, tpr, _ = roc_curve(y_test, y_prob)
          auc = roc_auc_score(y_test, y_prob)
          ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

      ax.plot([0, 1], [0, 1], "k--", label="Random Classifier")
      ax.set_xlabel("False Positive Rate")
      ax.set_ylabel("True Positive Rate")
      ax.set_title("ROC Curves – Model Comparison")
      ax.legend(loc="lower right")
      plt.tight_layout()
      plt.savefig("notebooks/roc_curves.png", dpi=150)
      plt.close()
      print("Saved: notebooks/roc_curves.png")


  # ── 6. Main Pipeline ──────────────────────────────────────────────────────────

  def main():
      # --- Load ---
      df = load_data("data/diabetes.csv")

      # --- Preprocess ---
      X, y = preprocess(df)

      # Stratified split preserves class ratio; random_state ensures reproducibility
      X_train, X_test, y_train, y_test = train_test_split(
          X, y, test_size=0.2, random_state=42, stratify=y
      )

      # Impute using training medians only (no leakage)
      X_train, X_test = impute_with_train_median(X_train, X_test)

      # Scale features (fitted on training set only)
      scaler = StandardScaler()
      X_train_scaled = scaler.fit_transform(X_train)
      X_test_scaled = scaler.transform(X_test)

      # --- Train & Evaluate ---
      models = build_models()
      roc_data = []
      results = {}

      for name, model in models.items():
          metrics, y_pred, y_prob = train_and_evaluate(
              model, X_train_scaled, X_test_scaled, y_train, y_test, name
          )
          results[name] = metrics
          roc_data.append((name, y_test, y_prob))
          plot_confusion_matrix(y_test, y_pred, name)

          # Cross-validation on full preprocessed (scaled) dataset
          X_all_scaled = scaler.fit_transform(
              pd.concat([X_train, X_test]).fillna(X_train.median())
          )
          cross_validate_model(model, X_all_scaled, y, name)

      # --- ROC Curve ---
      plot_roc_curves(roc_data)

      # --- Summary Table ---
      print("\n── Summary ──")
      summary = pd.DataFrame(results).T
      print(summary.to_string())


  if __name__ == "__main__":
      main()