import numpy as np
import utils

def eda():
    X_algeria, y_algeria = utils.load_algeria()
    ds_portugal = utils.load_portugal()
    X_edit_algeria, y_edit_algeria = utils.edit_data_algeria(X_algeria.copy(), y_algeria.copy())
    X_edit_algeria = utils.drop_columns(X_edit_algeria.copy(), 'day', 'month', 'BUI', 'FWI')
    X_edit_portugal, y_edit_portugal = utils.edit_data_portugal(ds_portugal)
    X_total, y_total = utils.join_ds(X_edit_algeria, X_edit_portugal, y_edit_algeria, y_edit_portugal)
    X_trim = utils.rescale_outliers(X_total.copy(), 'rain', 'FFMC', 'DMC', 'DC', 'ISI')
    X_std = utils.standardize(X_total.copy(), " ", method="robustscaler")
    X_std = utils.standardize(X_std.copy(), " ", method="minmaxscaler")

    # Create data splits
    TRAIN_SIZE = 0.8
    X_train, X_val, X_test, y_train, y_val, y_test = utils.partition_torch(X=X_std, y=y_total, train_size=TRAIN_SIZE)
    print (f"X_train: {X_train.shape}, y_train: {y_train.shape}")
    print (f"X_val: {X_val.shape}, y_val: {y_val.shape}")
    print (f"X_test: {X_test.shape}, y_test: {y_test.shape}")
    #print (f"Sample point: {X_train[0]} → {y_train[0]}")
    #print(f"{X_train.max()=}, {X_train.min()=}")
    return X_train, X_val, X_test, y_train, y_val, y_test

def vae_eda(X, y, mode=True):

    # Join x e y:
    #X = np.hstack((X, np.expand_dims(y, axis=1)))
    #print(X)
    if mode:
        #X = X[(X[:, -1] == 1), :]
        X = X[(y == 1), :]
        #print(X)
    else:
        #X = X[(X[:, -1] == 0), :]
        X = X[(y == 0), :]
    #print(f"{np.unique(X)}")
    
    return X