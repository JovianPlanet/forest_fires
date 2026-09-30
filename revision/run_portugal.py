"""Análisis de sensibilidad con Portugal (solo clase 'incendio') y cuantificación del cambio de dominio.

1. Cambio de dominio: % de registros de Portugal fuera del rango de Argelia por variable,
   y AUC de un clasificador Argelia-vs-Portugal (5-fold), global y con cada variable sola.
2. Sensibilidad: modelos entrenados con TODA Argelia (sin y con cada aumento) -> Recall sobre
   los 517 incendios de Portugal. No se reportan Accuracy ni F1: Portugal no tiene negativos.

Salida: resultados/portugal/dominio.csv, dominio_auc.csv, recall_portugal.csv
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score

from revision.datos import cargar_argelia, cargar_portugal, FEATURES, CLASE, RAIZ
from revision import generadores, modelos, metricas
from revision.run_escasez import ajustar_y_evaluar

SALIDA = RAIZ / 'revision' / 'resultados' / 'portugal'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=10)
    ap.add_argument('--mults', default='1,5,25')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--gen-epochs', type=int, default=None)
    ap.add_argument('--rapido', action='store_true')
    a = ap.parse_args()
    if a.rapido:
        a.reps, a.mults, a.gen_epochs = 1, '5', 30
    mults = [float(m) for m in a.mults.split(',')]
    SALIDA.mkdir(parents=True, exist_ok=True)

    alg, pt = cargar_argelia(), cargar_portugal()

    # 1) Cambio de dominio
    filas = []
    for c in FEATURES:
        lo, hi = alg[c].min(), alg[c].max()
        filas.append(dict(variable=c, min_argelia=lo, max_argelia=hi, mediana_argelia=alg[c].median(),
                          mediana_portugal=pt[c].median(),
                          pct_portugal_fuera=100 * ((pt[c] < lo) | (pt[c] > hi)).mean()))
    dom = pd.DataFrame(filas)
    fuera_alguna = 100 * np.any([(pt[c] < alg[c].min()) | (pt[c] > alg[c].max()) for c in FEATURES], axis=0).mean()
    dom.to_csv(SALIDA / 'dominio.csv', index=False)

    Xd = pd.concat([alg[FEATURES], pt[FEATURES]]).values
    yd = np.r_[np.zeros(len(alg)), np.ones(len(pt))]
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    auc = cross_val_score(RandomForestClassifier(300, random_state=42), Xd, yd, cv=cv, scoring='roc_auc')
    aucs = [dict(variables='todas', auc=auc.mean(), auc_std=auc.std())]
    for c in FEATURES:
        v = roc_auc_score(yd, Xd[:, FEATURES.index(c)])
        aucs.append(dict(variables=c, auc=max(v, 1 - v), auc_std=np.nan))
    pd.DataFrame(aucs).to_csv(SALIDA / 'dominio_auc.csv', index=False)
    print(dom.round(2).to_string(index=False))
    print(f'Portugal con al menos una variable fuera de rango: {fuera_alguna:.1f} %')
    print(f'AUC clasificador de dominio: {auc.mean():.3f} ± {auc.std():.3f}')

    # 2) Recall sobre Portugal
    Xr, yr = alg[FEATURES].values.astype(float), alg[CLASE].values
    Xp = pt[FEATURES].values.astype(float)
    esc = modelos.Escalador().fit(Xr)
    res = []
    for rep in range(a.reps):
        s = 1000 + rep
        for mo in modelos.MODELOS + modelos.BASELINES:
            p = ajustar_y_evaluar(mo, Xr, yr, Xp, esc, s, a.device, 100)
            res.append(dict(rep=rep, metodo='Ninguno', mult=0.0, modelo=mo, recall=(p >= 0.5).mean()))
        for met in generadores.METODOS:
            k_max = int(round(max(mults) * len(Xr) / 2))
            Xb, yb = generadores.crear(met, seed=s, device=a.device, epochs=a.gen_epochs).ajustar(Xr, yr).generar(k_max)
            for mu in mults:
                k = int(round(mu * len(Xr) / 2))
                Xtr, ytr = np.vstack([Xr, Xb[:2 * k]]), np.r_[yr, yb[:2 * k]]
                for mo in modelos.MODELOS:
                    p = ajustar_y_evaluar(mo, Xtr, ytr, Xp, esc, s, a.device, 100)
                    res.append(dict(rep=rep, metodo=met, mult=mu, modelo=mo, recall=(p >= 0.5).mean()))
        print(f'rep {rep} listo')
    r = pd.DataFrame(res)
    r.to_csv(SALIDA / 'recall_portugal.csv', index=False)
    tabla = r.groupby(['modelo', 'metodo', 'mult'])['recall'].agg(['mean', 'std']).round(3)
    print(tabla.to_string())
    lo, hi = metricas.wilson(int(round(r.query("metodo=='Ninguno' and modelo=='RF'").recall.mean() * len(pt))), len(pt))
    print(f'RF sin aumento: IC95 % Wilson del recall = [{lo:.3f}; {hi:.3f}]')


if __name__ == '__main__':
    main()
