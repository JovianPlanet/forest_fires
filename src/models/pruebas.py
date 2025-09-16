from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, classification_report, confusion_matrix
)
import xgboost as xgb
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# Importar la función de carga de datos
from src.Sinteticos.Data_Augmentation import Data_Augmentation

MODELS_DIR = '../../models/XGboost'
REPORTS_DIR = '../../reports/XGboost'
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

def train_xgboost():
    print("Iniciando el entrenamiento del modelo XGBoost (clasificación binaria)...")

    # 1. Cargar datos
    Data='0'
    x_train, y_train, x_val, y_val, x_test, y_test = Data_Augmentation(Data)


    print("Listo")
    """ 
    x_train = pd.DataFrame(x_train)
    y_train= pd.DataFrame(y_train)
    x_val= pd.DataFrame(x_val)
    y_val= pd.DataFrame(y_val)
    x_test = pd.DataFrame(x_test)
    y_test = pd.DataFrame(y_test)

    print(f"----X entrenamiento----\n {x_train.head()}")
    print("\n\n-------------\n\n")
    print(f"y entrenamiento:\n {y_train.head()}")
    print("\n\n-------------\n\n")
    print(f"X val:\n {x_val.head()}")
    print("\n\n-------------\n\n")
    print(f"X val:\n {y_val.head()}")
    print("\n\n-------------\n\n")
    print(f"y tes:\n {y_test.head()}")
    print("\n\n-------------\n\n")
    print(f"x tes:\n {x_test.head()}")
    """
from turtle import *
def flor():

    from colorsys import hsv_to_rgb

    bgcolor('black')
    speed(0)
    h = 0
    for i in range(371):
        c = hsv_to_rgb(h, 1, 1)
        h += 0.005
        color(c)
        circle(-i * 0.68, 200)
        right(80)
    done()

if __name__ == "__main__":
    train_xgboost()
    #flor()
