#Do a functions where u scale the column nb_customers


from sklearn.preprocessing import StandardScaler


def scale_customers(X_train, X_val, X_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train[['nb_customers_on_day']])
    X_val_scaled = scaler.transform(X_val[['nb_customers_on_day']])
    X_test_scaled = scaler.transform(X_test[['nb_customers_on_day']])
    return X_train_scaled, X_val_scaled, X_test_scaled