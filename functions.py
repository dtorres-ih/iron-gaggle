#Do a functions where u scale the column nb_customers


from sklearn.preprocessing import StandardScaler
import pandas as pd


def scale_customers(X_train, X_val, X_test, return_scaler=False):
    scaler = StandardScaler()

    X_train_customers_scaled = scaler.fit_transform(X_train[['nb_customers_on_day']]).ravel()
    X_train_scaled = X_train.copy()
    X_train_scaled['nb_customers_on_day'] = X_train_customers_scaled

    X_val_customers_scaled = scaler.transform(X_val[['nb_customers_on_day']]).ravel()
    X_val_scaled = X_val.copy()
    X_val_scaled['nb_customers_on_day'] = X_val_customers_scaled

    X_test_customers_scaled = scaler.transform(X_test[['nb_customers_on_day']]).ravel()
    X_test_scaled = X_test.copy()
    X_test_scaled['nb_customers_on_day'] = X_test_customers_scaled

    if return_scaler:
        return X_train_scaled, X_val_scaled, X_test_scaled, scaler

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



#Make a function that replaces the values of the column store_ID with the average sales of a costumer with that store ID, but just from the training set, and then apply that to the validation and test set. The function should take in a dataframe and return a dataframe with the store_ID column and a new column average_sales_per_costumers.
def replace_store_id_with_avg_sales(X_train, X_val, X_test, y_train):

    train = X_train.copy()
    train["sales"] = y_train

    train_open = train[train["nb_customers_on_day"] > 0]
    ratio = train_open["sales"] / train_open["nb_customers_on_day"]

    store_avg = ratio.groupby(train_open["store_ID"]).mean()
    global_avg = ratio.mean()

    results = []
    for X in (X_train, X_val, X_test):
        X = X.copy()
        X["avg_sales_per_customer"] = X["store_ID"].map(store_avg).fillna(global_avg)
        X = X.drop(columns=["store_ID"])
        results.append(X)

    return results[0], results[1], results[2], store_avg, global_avg

#Make a function to scale the column store_ID, but just from the training set, and then apply that to the validation and test set. The function should take in a dataframe and return a dataframe with the store_ID column scaled.
def scale_store_id(X_train, X_val, X_test):
    scaler = StandardScaler()
    X_train_store_scaled = scaler.fit_transform(X_train[['store_ID']])
    X_train_scaled = X_train.copy()
    X_train_scaled['store_ID'] = X_train_store_scaled

    X_val_store_scaled = scaler.transform(X_val[['store_ID']])
    X_val_scaled = X_val.copy()
    X_val_scaled['store_ID'] = X_val_store_scaled

    X_test_store_scaled = scaler.transform(X_test[['store_ID']])
    X_test_scaled = X_test.copy()
    X_test_scaled['store_ID'] = X_test_store_scaled

    return X_train_scaled, X_val_scaled, X_test_scaled