"""Métricas y pruebas estadísticas."""
import numpy as np
from scipy import stats
from sklearn.metrics import (f1_score, matthews_corrcoef, balanced_accuracy_score, recall_score,
                             roc_auc_score, average_precision_score, accuracy_score, confusion_matrix)


def calcular(y, proba, umbral=0.5):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(proba) >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    dos_clases = len(np.unique(y)) == 2
    return {
        'accuracy': accuracy_score(y, pred),
        'f1': f1_score(y, pred, zero_division=0),
        'mcc': matthews_corrcoef(y, pred) if dos_clases else np.nan,
        'bal_acc': balanced_accuracy_score(y, pred) if dos_clases else np.nan,
        'recall': recall_score(y, pred, zero_division=0),
        'specificity': tn / (tn + fp) if (tn + fp) else np.nan,
        'auc': roc_auc_score(y, proba) if dos_clases else np.nan,
        'pr_auc': average_precision_score(y, proba) if dos_clases else np.nan,
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
    }


def wilson(k, n, z=1.96):
    """IC de Wilson para una proporción k/n."""
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z / (1 + z * z / n) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return c - h, c + h


def mcnemar_exacto(correcto_a, correcto_b):
    """McNemar exacto (binomial) entre dos clasificadores sobre las mismas muestras."""
    a, b = np.asarray(correcto_a, bool), np.asarray(correcto_b, bool)
    n01, n10 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    if n01 + n10 == 0:
        return n01, n10, 1.0
    return n01, n10, stats.binomtest(n01, n01 + n10, 0.5).pvalue


def bootstrap_ic(valores, n_boot=5000, alpha=0.05, seed=0):
    """IC percentil de la media."""
    v = np.asarray(valores, float); v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    medias = rng.choice(v, (n_boot, len(v)), replace=True).mean(1)
    return np.quantile(medias, alpha / 2), np.quantile(medias, 1 - alpha / 2)


def holm(pvals):
    """Corrección de Holm–Bonferroni."""
    p = np.asarray(pvals, float); orden = np.argsort(p); m = len(p)
    ajust = np.empty(m); acum = 0
    for rango, i in enumerate(orden):
        acum = max(acum, min(1, (m - rango) * p[i])); ajust[i] = acum
    return ajust
