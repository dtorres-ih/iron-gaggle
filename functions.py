#Do a functions where u scale the column nb_customers


from sklearn.preprocessing import StandardScaler
import pandas as pd


def scale_customers(X_train, X_val, X_test):
    scaler = StandardScaler()

    X_train_customers_scaled = scaler.fit_transform(X_train[['nb_customers_on_day']])
    X_train_scaled = X_train.copy()
    X_train_scaled['nb_customers_on_day'] = X_train_customers_scaled

    X_val_customers_scaled = scaler.transform(X_val[['nb_customers_on_day']])
    X_val_scaled = X_val.copy()
    X_val_scaled['nb_customers_on_day'] = X_val_customers_scaled

    X_test_customers_scaled = scaler.transform(X_test[['nb_customers_on_day']])
    X_test_scaled = X_test.copy()
    X_test_scaled['nb_customers_on_day'] = X_test_customers_scaled

    return X_train_scaled, X_val_scaled, X_test_scaled


#Create a function where i can get r2 score, mae mse rmse for a model and a dataset, and print them
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, root_mean_squared_error

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    #f1 = f1_score(y_test, y_pred, average='macro')
    print(f"R2 Score: {r2}")
    print(f"MAE: {mae}")
    print(f"MSE: {mse}")
    print(f"RMSE: {rmse}")
    #print(f"F1 Score: {f1}")
    return r2, mae, mse, rmse

def one_hot_encode_state_holiday(df):
    if 'state_holiday' in df.columns:
        df = pd.get_dummies(
            df,
            columns=['state_holiday'],
            drop_first=True
        )
    return df

def one_hot_encode_day_of_week(X):
    if 'day_of_week' in X.columns:
        X = pd.get_dummies(
            X,
            columns=['day_of_week'],
            drop_first=True
        )
    return X
