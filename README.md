  # Diabetes Onset Prediction – SPC4004 Code Generation Project

  ## Overview

  This repository contains the code and supporting materials for Assessment 2 of
  SPC4004 (Exploring AI: Understanding and Applications). The project applies
  supervised machine learning to predict the onset of diabetes in patients, using
  the Pima Indians Diabetes Dataset. Two models are compared: Logistic Regression
  (the AI-generated baseline) and Random Forest (the refined final model).

  The project was developed iteratively: beginning with AI-generated code, then
  identifying and addressing its limitations across three improvement cycles.

  ---

  ## Dataset

  **Name:** Pima Indians Diabetes Dataset
  **Source:** Originally from the National Institute of Diabetes and Digestive and
  Kidney Diseases; available via [Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
  **Records:** 768 patients (all female, Pima Native American heritage, aged ≥ 21)
  **Features:** 8 continuous clinical measurements
  **Target:** `Outcome` — binary (0 = non-diabetic, 1 = diabetic)

  > **Note:** Zero values in columns `Glucose`, `BloodPressure`, `SkinThickness`,
  > `Insulin`, and `BMI` represent missing data and are treated accordingly in
  > the final pipeline.

  ---

  ## Repository Structure

  ```
  diabetes-ml-classification/
  ├── data/               # Dataset files
  ├── src/                # Python scripts (initial and final model)
  ├── notebooks/          # EDA notebook and saved figures
  ├── README.md
  └── requirements.txt
  ```

  ---

  ## How to Run

  ### 1. Clone the repository

  ```bash
  git clone https://github.com/<your-username>/diabetes-ml-classification.git
  cd diabetes-ml-classification
  ```

  ### 2. Install dependencies

  ```bash
  pip install -r requirements.txt
  ```

  ### 3. Download the dataset

  Download `diabetes.csv` from [Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
  and place it in the `data/` directory.

  ### 4. Run the initial (AI-generated) model

  ```bash
  python src/initial_model.py
  ```

  ### 5. Run the final improved model

  ```bash
  python src/final_model.py
  ```

  Output includes evaluation metrics printed to the terminal and figures saved
  to the `notebooks/` directory.

  ---

  ## Initial vs Final Model

  | Feature | Initial Model | Final Model |
  |---|---|---|
  | Missing value handling | None | Median imputation (train set only) |
  | Feature scaling | None | StandardScaler |
  | Train/test split | Random (no seed) | Stratified, `random_state=42` |
  | Algorithm | Logistic Regression | LR + Random Forest (compared) |
  | Evaluation | Accuracy + confusion matrix | Accuracy, Precision, Recall, F1, AUC |
  | Cross-validation | None | Stratified 5-fold |
  | Visualisations | None | Confusion matrix heatmaps, ROC curves |

  **Final model performance (test set):**
  - Random Forest Accuracy: ~80.5%
  - Random Forest ROC-AUC: ~0.86

  ---

  ## Technologies Used

  - Python 3.11
  - pandas 2.2
  - numpy 1.26
  - scikit-learn 1.4
  - matplotlib 3.8
  - seaborn 0.13

  ---

  ## AI Use Declaration

  The initial code (`src/initial_model.py`) was generated using **ChatGPT (GPT-4o)**
  with the following prompt:

  > *"Write Python code to build a machine learning model that predicts whether a
  > patient has diabetes using the Pima Indians Diabetes Dataset. Use scikit-learn.
  > Include loading the data, splitting it into training and test sets, training a
  > model, and evaluating it with accuracy and a confusion matrix."*

  All subsequent code, analysis, and report content were developed by the student.
  **Claude Code (Anthropic)** was used to assist in structuring the report. All
  critical analysis and evaluation is the student's own work.

  ---

  ## Limitations

  - No hyperparameter tuning was performed on the Random Forest
  - Class imbalance not addressed via resampling (e.g., SMOTE)
  - Dataset is demographically restricted; model is not generalisable
  - Imputation strategy is simple; k-NN imputation may be more appropriate

  ---

  ## References

  Smith, J.W. et al. (1988). Using the ADAP learning algorithm to forecast the
  onset of diabetes mellitus. *Proc. Annual Symposium on Computer Application
  in Medical Care*, pp. 261–265.