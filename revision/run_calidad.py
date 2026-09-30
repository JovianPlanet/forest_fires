"""Calidad de los datos sintéticos (Tabla 3 con números), por generador y por región de entrenamiento.

Para cada región de entrenamiento (completa) y cada generador se genera un banco de
N_POR_CLASE muestras por clase y se calcula:
  - KS por variable (estadístico, p-valor con corrección de Holm) real vs. sintético;
  - MMD (kernel RBF, heurística de la mediana) real vs. sintético, frente a la referencia
    MMD real vs. real (mitades aleatorias, 200 réplicas) -> percentil 95 como umbral;
  - C2ST: AUC de un RF que distingue real de sintético (5-fold, tamaños iguales). 0,5 = indistinguible;
  - DCR: distancia de cada sintético al real más cercano (escala [0,1]) y % de copias exactas;
    se compara con la distancia real->real más cercana (leave-one-out);
  - TSTR: RF entrenado SOLO con sintéticos, evaluado en la otra región (F1, MCC),
    frente a TRTR (entrenado con los reales).

Salida: resultados/calidad/calidad_resumen.csv, calidad_ks.csv
"""
import argparse
import numpy as np
import pandas as pd
import torch
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import pairwise_distances
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import MinMaxScaler

from revision.datos import cargar_argelia, FEATURES, CLASE, RAIZ
from revision import generadores, metricas

SALIDA = RAIZ / 'revision' / 'resultados' / 'calidad'


def mmd(X, Y, gamma):
    return rbf_kernel(X, X, gamma=gamma).mean() + rbf_kernel(Y, Y, gamma=gamma).mean() - 2 * rbf_kernel(X, Y, gamma=gamma).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-por-clase', type=int, default=1000)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--gen-epochs', type=int, default=None)
    ap.add_argument('--rapido', action='store_true')
    a = ap.parse_args()
    if a.rapido:
        a.n_por_clase, a.gen_epochs = 200, 30
    SALIDA.mkdir(parents=True, exist_ok=True)
    alg = cargar_argelia()
    resumen, ks_filas = [], []
    for r_tr in sorted(alg.region.unique()):
        tr = alg[alg.region == r_tr]; te = alg[alg.region != r_tr]
        Xr, yr = tr[FEATURES].values.astype(float), tr[CLASE].values
        sc = MinMaxScaler().fit(Xr); Xr_s = sc.transform(Xr)
        med = np.median(pairwise_distances(Xr_s)[np.triu_indices(len(Xr_s), 1)])
        gamma = 1 / (2 * med ** 2)
        rng = np.random.default_rng(0)
        ref = []
        for _ in range(200):
            p = rng.permutation(len(Xr_s)); h = len(p) // 2
            ref.append(mmd(Xr_s[p[:h]], Xr_s[p[h:]], gamma))
        mmd_ref95 = np.quantile(ref, 0.95)
        d_rr = pairwise_distances(Xr_s); np.fill_diagonal(d_rr, np.inf)
        dcr_real = np.median(d_rr.min(1))
        base = RandomForestClassifier(300, random_state=0).fit(Xr, yr).predict_proba(te[FEATURES].values)[:, 1]
        m_trtr = metricas.calcular(te[CLASE].values, base)

        for met in generadores.METODOS:
            Xs, ys = generadores.crear(met, seed=0, device=a.device, epochs=a.gen_epochs).ajustar(Xr, yr).generar(a.n_por_clase)
            Xs_s = np.clip(sc.transform(Xs), -0.5, 1.5)
            ps = [ks_2samp(Xr[:, j], Xs[:, j]) for j in range(len(FEATURES))]
            p_holm = metricas.holm([p.pvalue for p in ps])
            for j, c in enumerate(FEATURES):
                ks_filas.append(dict(region_entrenamiento=r_tr, metodo=met, variable=c,
                                     ks=ps[j].statistic, p=ps[j].pvalue, p_holm=p_holm[j]))
            idx = np.random.default_rng(1).choice(len(Xs_s), size=min(len(Xs_s), len(Xr_s)), replace=False)
            Xc = np.vstack([Xr_s, Xs_s[idx]]); yc = np.r_[np.zeros(len(Xr_s)), np.ones(len(idx))]
            c2st = cross_val_score(RandomForestClassifier(300, random_state=0), Xc, yc,
                                   cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring='roc_auc').mean()
            dcr = pairwise_distances(Xs_s, Xr_s).min(1)
            tstr = RandomForestClassifier(300, random_state=0).fit(Xs, ys).predict_proba(te[FEATURES].values)[:, 1]
            m_tstr = metricas.calcular(te[CLASE].values, tstr)
            resumen.append(dict(
                region_entrenamiento=r_tr, metodo=met,
                ks_vars_p_holm_mayor_005=int((p_holm > 0.05).sum()), ks_medio=np.mean([p.statistic for p in ps]),
                mmd=mmd(Xr_s, Xs_s[idx], gamma), mmd_ref_p95=mmd_ref95,
                c2st_auc=c2st, dcr_mediana=np.median(dcr), dcr_real_real=dcr_real,
                pct_copias_exactas=100 * np.mean(dcr < 1e-9),
                tstr_f1=m_tstr['f1'], tstr_mcc=m_tstr['mcc'], trtr_f1=m_trtr['f1'], trtr_mcc=m_trtr['mcc']))
            print(f'{r_tr} {met:<6} C2ST={c2st:.3f}  MMD={resumen[-1]["mmd"]:.4f} (ref95 {mmd_ref95:.4f})  TSTR MCC={m_tstr["mcc"]:.3f}')
    pd.DataFrame(resumen).to_csv(SALIDA / 'calidad_resumen.csv', index=False)
    pd.DataFrame(ks_filas).to_csv(SALIDA / 'calidad_ks.csv', index=False)
    print(pd.DataFrame(resumen).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
