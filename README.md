# iron-gaggle

Daily store sales prediction: a Kaggle-style Ironhack group project (group 5).

Given a store's day (weekday, date, number of customers, whether it was open, promotions, holidays), the model predicts that day's sales. Our final model reaches **R² ≈ 0.886** on a held-out test set.

## Project structure

```
iron-gaggle/
├── data/
│   ├── sales.csv              # Training data (~640k rows, includes the `sales` target)
│   └── REAL_DATA.csv          # Unlabelled data to predict (~71k rows, no `sales` column)
├── training/
│   ├── training.ipynb         # Baseline models: Linear Regression, Random Forest, XGBoost
│   └── training_with_open.ipynb  # Final model: gated XGBoost (closed stores → 0 sales)
├── EDA.ipynb                  # Exploratory data analysis and early experiments
├── predictor.ipynb            # Loads the trained model and predicts on REAL_DATA.csv
├── functions.py               # Shared helpers: scaling, one-hot encoding, evaluation
├── trained_model.pkl          # Pickled final model
├── group5.csv                 # Submission: REAL_DATA.csv with predicted `sales`
└── group5.txt                 # Test-set R² of the final model
```

## Data

Each row is one store on one day:

| Column | Description |
|---|---|
| `store_ID` | Store identifier |
| `day_of_week` | 1–7 |
| `date` | Date of the record |
| `nb_customers_on_day` | Number of customers that day |
| `open` | 1 if the store was open, 0 if closed |
| `promotion` | 1 if a promotion was running |
| `state_holiday` | Holiday type (`0`, `a`, `b`, `c`) |
| `school_holiday` | 1 if it was a school holiday |
| `sales` | Target: the day's sales (only in `sales.csv`) |

## Approach

1. **EDA** ([EDA.ipynb](EDA.ipynb)): checked for missing values, looked at sales vs. customers (with and without promotions) and at feature correlations. Key finding: **when `open` is 0, sales are always 0.**
2. **Feature engineering**
   - Split `date` into `day`, `month` and `year`, then dropped `date`, `store_ID` and the index column.
   - One-hot encoded `state_holiday` and `day_of_week` (`drop_first=True`).
   - Standard-scaled `nb_customers_on_day`, fitting the scaler on the training set only.
3. **Split**: 70% train / 15% validation / 15% test, stratified by `day_of_week` (`random_state=42`).
4. **Baseline models** ([training/training.ipynb](training/training.ipynb)), trained on open days only.
5. **Final model** ([training/training_with_open.ipynb](training/training_with_open.ipynb)): a `GatedRegressor` that predicts 0 whenever `open == 0` and uses an XGBoost regressor for open days. Hyperparameters were chosen with `GridSearchCV` (5-fold).

## Results

| Model | Data | R² | MAE | RMSE |
|---|---|---|---|---|
| Linear Regression (baseline) | validation | 0.741 | 1130 | 1573 |
| Random Forest | validation | 0.740 | 1151 | 1576 |
| XGBoost + GridSearch | validation | 0.786 | 1037 | 1430 |
| **Gated XGBoost** | validation | 0.885 | 860 | 1304 |
| **Gated XGBoost** | **test** | **0.886** | **852** | **1295** |

The baselines are scored on open days only. The gated model is scored on all days, including closed ones, which it always predicts correctly as 0.

Final model: `GatedRegressor(XGBRegressor(learning_rate=0.1, max_depth=5, n_estimators=400), gate_col="open")`.

## How to run

### 1. Install dependencies

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn
```

scikit-learn 1.4 or newer is required (for `root_mean_squared_error`). On macOS, XGBoost may also need `brew install libomp`.

If you use Jupyter, install into the notebook kernel's environment by running `%pip install xgboost` in a cell, then restart the kernel.

### 2. Train

Run the notebooks in `training/` **from inside that folder**, because they read `../data/sales.csv` and import `functions.py` from the parent folder.
`training_with_open.ipynb` saves the final model to `trained_model.pkl` and the test R² to `group5.txt`.

### 3. Predict

Run [predictor.ipynb](predictor.ipynb) from the project root. It applies the same preprocessing to `data/REAL_DATA.csv`, loads `trained_model.pkl` and writes the predictions to `group5.csv`.

## Helper functions ([functions.py](functions.py))

- `scale_customers(X_train, X_val, X_test)` fits a `StandardScaler` on the train set's `nb_customers_on_day` and applies it to all three sets.
- `one_hot_encode_state_holiday(df)` and `one_hot_encode_day_of_week(X)` one-hot encode those columns.
- `evaluate_model(model, X, y)` prints and returns R², MAE, MSE and RMSE.
