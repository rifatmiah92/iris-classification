# iris-classification

Supervised classification on the classic **Iris** dataset comparing **Logistic Regression** and **Decision Tree** classifiers using Python, Pandas, Scikit-Learn, Seaborn, and Matplotlib.

## Project Structure

- `iris.csv` — Local copy of the Iris dataset (150 rows, 4 features, 3 balanced classes) from [seaborn-data](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv).
- `iris_classification.py` — End-to-end training, scaling, evaluation, and plotting script.
- `requirements.txt` — Required Python packages.
- `outputs/` — Generated visualizations and benchmark exports (`model_benchmark.csv`, `model_benchmark.json`).

## Pipeline

1. Load and inspect the dataset using Pandas (zero missing values, 50 samples per species).
2. Generate an exploratory Seaborn pairplot (`outputs/01_exploratory_pairplot.png`).
3. Perform a stratified 80/20 train/test split (`random_state=42`).
4. Standardize features with `StandardScaler` fit strictly on the training set.
5. Train `LogisticRegression` and `DecisionTreeClassifier` and evaluate with 5-fold stratified cross-validation plus held-out test metrics.
6. Export confusion matrices (`outputs/02_confusion_matrices.png`), 2D decision boundaries (`outputs/03_decision_boundaries.png`), and a metric comparison chart (`outputs/04_model_comparison.png`).

## Benchmark Results (Test Set, `n = 30`)

| Model | Test Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | 5-Fold CV Mean Acc (± Std) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.9333 | 0.9333 | 0.9333 | 0.9333 | 0.9583 (± 0.0264) |
| Decision Tree | 0.9333 | 0.9333 | 0.9333 | 0.9333 | 0.9500 (± 0.0167) |

## Visualizations

### Exploratory Pairplot
![Exploratory Pairplot](outputs/01_exploratory_pairplot.png)

### Confusion Matrices
![Confusion Matrices](outputs/02_confusion_matrices.png)

### Decision Boundaries (Petal Length vs. Petal Width)
![Decision Boundaries](outputs/03_decision_boundaries.png)

### Model Comparison
![Model Comparison](outputs/04_model_comparison.png)

## How to Run

```bash
pip install -r requirements.txt
python iris_classification.py
```
