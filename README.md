# Bank Customer Churn Prediction

A machine learning project to predict customer churn for a bank using Random Forest, 
XGBoost, and a Neural Network, with a strong emphasis on identifying and eliminating 
data leakage, handling class imbalance, and systematically diagnosing model performance.

## Problem Statement

Customer churn directly affects a bank's revenue and growth. This project builds a 
predictive model to identify customers likely to churn, enabling targeted retention 
strategies, while carefully avoiding the use of features that are recorded as a 
consequence of churn rather than a genuine predictor available beforehand.

## Dataset

- 10,000 bank customers, 18 original features
- Target: `Exited` (1 = churned, 0 = retained)
- Class distribution: ~20% churned, ~80% retained (moderately imbalanced)
- Note: the dataset is not included in this repository due to size. Place 
  `Customer-Churn-Records.csv` inside a `data/` folder before running the notebook.

## Tech Stack

- Python, Pandas, NumPy
- Scikit-learn, Imbalanced-learn (SMOTE)
- XGBoost
- TensorFlow / Keras, Keras Tuner (Hyperband)
- Matplotlib, Seaborn

## Project Workflow

### 1. Data Cleaning
- Verified no missing values or duplicate rows
- Dropped identifier columns (`RowNumber`, `CustomerId`, `Surname`) with no 
  predictive value

### 2. Exploratory Data Analysis
- Confirmed ~20% churn rate, moderate class imbalance
- Found older customers, higher account balances, and inactive members churn 
  more frequently
- Found customers in Germany churn at a notably higher rate than France or Spain
- Examined numerical feature distributions (Age, Balance, CreditScore, 
  Satisfaction_Score, Point_Earned) and categorical distributions (Geography, 
  Gender, Card_Type)

### 3. Data Leakage Detection (Key Finding)
- `Complain` showed a near-perfect relationship with the target: 99.5% of 
  customers who complained churned, versus 0.05% of those who didn't.
- This indicates `Complain` is recorded as a consequence of the churn event 
  itself, not a predictor available beforehand, and was excluded from modeling 
  to prevent data leakage.

### 4. Feature Engineering (EDA-Only)
- Created `AgeGroup`, `SalaryLevel`, `BalanceSalaryRatio`, and `HighRisk` to 
  uncover business-relevant segments (e.g., older, high-balance customers in 
  Germany show the highest churn risk).
- These features were used for visualization and business interpretation only, 
  not included as model inputs — tree-based models can learn equivalent 
  interactions directly from raw features, and `HighRisk` indirectly reintroduces 
  the leakage from `Complain`.

### 5. Preprocessing
- `StandardScaler` for numerical features, `OneHotEncoder` for categorical 
  features (`Geography`, `Gender`), combined via `ColumnTransformer`
- Stratified 80/20 train-test split and `StratifiedKFold` (5-fold) cross-validation 
  to preserve class ratio throughout

### 6. Handling Class Imbalance
- **SMOTE** applied inside an `imblearn` Pipeline for Random Forest and XGBoost, 
  ensuring oversampling occurs only on training folds (no leakage into 
  validation/test data)
- **Class weights** applied for the ANN, since SMOTE was not used for the 
  neural network

### 7. Model Building & Hyperparameter Tuning

Four model variants were trained and tuned:

- **Random Forest** (baseline, then tuned via `GridSearchCV` across 
  `n_estimators`, `max_depth`, `min_samples_split/leaf`, `max_features`, and 
  `class_weight`)
- **XGBoost** (baseline, then tuned via `GridSearchCV` across `n_estimators`, 
  `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, 
  `min_child_weight`, and `scale_pos_weight`)
- **ANN** (baseline with class weights, then tuned via Keras Tuner's Hyperband 
  algorithm across number of layers, units, activation function, dropout, 
  batch normalization, and optimizer choice — 90 trials)

## Results

| Model | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|
| Random Forest (baseline) | 0.626 | 0.596 | 0.611 | 0.856 |
| XGBoost (baseline) | 0.647 | 0.566 | 0.604 | 0.848 |
| Random Forest (tuned) | 0.580 | 0.672 | 0.622 | 0.869 |
| **XGBoost (tuned)** | **0.651** | **0.632** | **0.641** | **0.877** |
| ANN (baseline + class weights) | 0.535 | 0.735 | 0.619 | 0.868 |
| ANN (tuned, architecture search) | 0.590 | 0.710 | 0.640 | 0.870 |

### Final Model: Tuned XGBoost

XGBoost (tuned) achieved the best F1-score (0.641) and highest ROC-AUC (0.877), 
with the most balanced precision (0.651) and recall (0.632) among all models 
tested. It correctly identifies 63% of customers who will churn while 
maintaining 65% precision on its churn predictions.

## Key Insights

- **Data leakage matters more than headline accuracy.** `Complain` would have 
  produced a near-perfect but practically useless model; identifying and 
  removing it was the most important methodological decision in this project.
- **Tree-based models outperformed the neural network**, consistent with 
  well-documented findings that gradient-boosted trees typically outperform 
  deep learning on small-to-medium tabular datasets lacking spatial or 
  sequential structure.
- **The ANN's tuning objective mattered as much as the search itself.** Tuning 
  with `val_auc` caused a threshold-calibration mismatch (F1 dropped to 0.573 
  despite stable ROC-AUC). Switching to F1-based objectives and expanding the 
  architecture search (Batch Normalization, alternate activations, optimizer 
  choice) closed the gap to F1=0.640 — nearly matching XGBoost, but requiring 
  far more tuning effort (90 trials vs a single GridSearchCV run).

## Project Structure
Bank-Customer-Churn-Prediction/

├── churn_analysis.ipynb

├── README.md

├── requirements.txt

└── .gitignore

## How to Run

```bash
git clone https://github.com/yourusername/bank-customer-churn-prediction.git
cd bank-customer-churn-prediction
pip install -r requirements.txt
# Download the dataset and place it in a data/ folder
jupyter notebook churn_analysis.ipynb
```

## Future Improvements

- Threshold tuning to further optimize the precision-recall trade-off for 
  specific retention-campaign cost assumptions
- Feature importance analysis on the final XGBoost model to quantify the 
  strongest churn drivers
- Apply SMOTE directly to the ANN's preprocessed inputs (currently only 
  class weights are used for the neural network) to test whether it 
  outperforms class weighting alone
- Build a simple API or dashboard for real-time churn risk scoring

## Author
Jyothi Vusa