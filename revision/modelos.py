"""Clasificadores y líneas base.

Hiperparámetros FIJOS e iguales en todas las condiciones (tamaño real y método de aumento).
Se usan valores por defecto razonables y NO los de la Tabla 9: aquellos se ajustaron con
157 registros (p. ej. min_samples_leaf=7, gamma=4,2) y con 10–20 registros reales
penalizarían artificialmente al modelo sin aumento, favoreciendo al aumento.
"""
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler, MinMaxScaler
from sklearn.metrics import f1_score
from xgboost import XGBClassifier

MODELOS = ['RF', 'XGB', 'MLP']
BASELINES = ['UmbralFFMC', 'LogReg']


class Escalador:
    """RobustScaler + MinMaxScaler, ajustados SOLO con los reales de entrenamiento (como el artículo)."""
    def fit(self, X):
        self.r = RobustScaler().fit(X)
        self.m = MinMaxScaler().fit(self.r.transform(X))
        return self

    def transform(self, X):
        return self.m.transform(self.r.transform(X))


class MLP(nn.Module):
    """Misma arquitectura que src/models/MLP.py (BN + LeakyReLU(0,2) + dropout 0,3)."""
    def __init__(self, d, h=131):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, h), nn.BatchNorm1d(h), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(h, 2 * h), nn.BatchNorm1d(2 * h), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(2 * h, h), nn.BatchNorm1d(h), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(h, 1))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=nn.init.calculate_gain('leaky_relu', 0.2))
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


class ClasificadorMLP:
    def __init__(self, seed=0, device='cpu', epochs=100, lr=1.18e-3, batch=128):
        self.seed, self.device, self.epochs, self.lr, self.batch = seed, device, epochs, lr, batch

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        dev = torch.device(self.device)
        X = torch.tensor(X, dtype=torch.float32, device=dev)
        y = torch.tensor(y, dtype=torch.float32, device=dev).unsqueeze(1)
        self.red = MLP(X.shape[1]).to(dev)
        opt = torch.optim.Adam(self.red.parameters(), lr=self.lr)
        lossf = nn.BCEWithLogitsLoss()
        n = len(X); bs = max(2, min(self.batch, n // 2))
        g = torch.Generator(device='cpu').manual_seed(self.seed)
        self.red.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=g)
            for i in range(0, n - bs + 1, bs):          # drop_last (BatchNorm necesita > 1)
                idx = perm[i:i + bs]
                opt.zero_grad(); lossf(self.red(X[idx]), y[idx]).backward(); opt.step()
        self.red.eval()
        return self

    def predict_proba(self, X):
        dev = next(self.red.parameters()).device
        with torch.no_grad():
            p = torch.sigmoid(self.red(torch.tensor(X, dtype=torch.float32, device=dev))).cpu().numpy().ravel()
        return np.c_[1 - p, p]


class UmbralFFMC:
    """Línea base de una variable: FFMC >= t, con t elegido en los reales de entrenamiento (máx. F1)."""
    def __init__(self, col_ffmc):
        self.col = col_ffmc

    def fit(self, X, y):
        v = X[:, self.col]
        cand = np.unique(v)
        self.t = max(cand, key=lambda t: (f1_score(y, (v >= t).astype(int)), -t))
        return self

    def predict_proba(self, X):
        v = X[:, self.col]
        s = 1 / (1 + np.exp(-(v - self.t)))          # puntaje monótono para AUC
        return np.c_[1 - s, s]


def crear(nombre, seed=0, device='cpu', col_ffmc=4, mlp_epochs=100):
    if nombre == 'RF':
        return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
    if nombre == 'XGB':
        return XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, subsample=0.9,
                             colsample_bytree=0.9, random_state=seed, eval_metric='logloss',
                             n_jobs=-1, verbosity=0)
    if nombre == 'MLP':
        return ClasificadorMLP(seed=seed, device=device, epochs=mlp_epochs)
    if nombre == 'LogReg':
        return LogisticRegression(max_iter=2000)
    if nombre == 'UmbralFFMC':
        return UmbralFFMC(col_ffmc)
    raise ValueError(nombre)


def necesita_escalado(nombre):
    return nombre in ('MLP', 'LogReg')
