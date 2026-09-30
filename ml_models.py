from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
import pickle

def xgbst(X_train, y_train):
    # create model instance
    bst = XGBClassifier(n_estimators=10000,
                        max_depth=150,
                        learning_rate=0.0001,
                        objective='binary:logistic',
                        enable_categorical=True,
                        device="cuda",
                        random_state=42)
    # fit model
    bst.fit(X_train.copy(), y_train.copy())
    bst.save_model('xgb.json')
    return bst

def rndmfrst(X_train, y_train):
    rfrst = RandomForestClassifier(max_depth=500, random_state=42)
    rfrst.fit(X_train.copy(), y_train.copy())
    with open("forest.pkl", "wb") as file:
        pickle.dump(rfrst, file)
    return rfrst