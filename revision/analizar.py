"""Tablas y figuras para el artículo a partir de resultados/escasez/*.csv.

Salida en resultados/analisis/:
  tabla_absoluta.csv       MCC y F1 medios (IC bootstrap 95 %) por modelo, método, multiplicador y n_real
  tabla_ganancias.csv      ganancia pareada vs. 'Ninguno' (ΔMCC, ΔF1), IC 95 %, Wilcoxon y Holm
  tabla_lineas_base.csv    umbral FFMC y regresión logística por n_real
  mcnemar_region_completa.csv  McNemar exacto entre modelos sin aumento con la región completa + IC de Wilson
  fig_lineas_base.(png|svg)    MCC sin aumento de RF/XGB/MLP frente a las líneas base, por n_real
  fig_ganancias_mult{m}.(png|svg)  ΔMCC por método y n_real, un panel por modelo

Uso:  python -m revision.analizar [--mult-figura 5]
"""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from revision.datos import RAIZ
from revision import metricas

ENTRADA = RAIZ / 'revision' / 'resultados' / 'escasez'
SALIDA = RAIZ / 'revision' / 'resultados' / 'analisis'
ORDEN_N = ['10', '20', '40', '80', 'all']
# Paleta categórica validada (orden fijo) + marcadores para lectura en escala de grises
COLOR = {'CVAE': '#2a78d6', 'CTGAN': '#eb6834', 'TVAE': '#1baf7a', 'SMOTE': '#eda100',
         'Ruido': '#e87ba4', 'ROS': '#008300', 'RF': '#2a78d6', 'XGB': '#eb6834', 'MLP': '#1baf7a',
         'LogReg': '#4a3aa7', 'UmbralFFMC': '#52514e'}
MARCA = {'CVAE': 'o', 'CTGAN': 's', 'TVAE': '^', 'SMOTE': 'D', 'Ruido': 'v', 'ROS': 'P',
         'RF': 'o', 'XGB': 's', 'MLP': '^', 'LogReg': 'D', 'UmbralFFMC': 'x'}
TEXTO, TEXTO2, REJILLA = '#0b0b0b', '#52514e', '#e4e3df'


def estilo(ax):
    ax.grid(axis='y', color=REJILLA, lw=0.8); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(TEXTO2)
    ax.tick_params(colors=TEXTO2, labelsize=8)


def guardar(fig, nombre):
    for ext in ('png', 'svg'):
        fig.savefig(SALIDA / f'{nombre}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def resumen(g, col):
    lo, hi = metricas.bootstrap_ic(g[col].values)
    return pd.Series({f'{col}_media': g[col].mean(), f'{col}_ic_inf': lo, f'{col}_ic_sup': hi, 'n': len(g)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mult-figura', type=float, default=5.0)
    a = ap.parse_args()
    SALIDA.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ENTRADA / 'resultados.csv', dtype={'n_real': str})
    ns = [n for n in ORDEN_N if n in set(d.n_real)]

    # 1) Tabla absoluta
    abs_ = (d.groupby(['modelo', 'metodo', 'mult', 'n_real'])
              .apply(lambda g: pd.concat([resumen(g, 'mcc'), resumen(g, 'f1').drop('n')]), include_groups=False)
              .reset_index())
    abs_.to_csv(SALIDA / 'tabla_absoluta.csv', index=False)
    abs_[abs_.modelo.isin(['UmbralFFMC', 'LogReg'])].to_csv(SALIDA / 'tabla_lineas_base.csv', index=False)

    # 2) Ganancias pareadas vs Ninguno
    base = d[d.metodo == 'Ninguno'][['direccion', 'n_real', 'rep', 'modelo', 'mcc', 'f1']]
    aug = d[d.metodo != 'Ninguno'].merge(base, on=['direccion', 'n_real', 'rep', 'modelo'], suffixes=('', '_base'))
    aug['d_mcc'], aug['d_f1'] = aug.mcc - aug.mcc_base, aug.f1 - aug.f1_base
    filas = []
    for (mo, met, mu, n), g in aug.groupby(['modelo', 'metodo', 'mult', 'n_real']):
        lo, hi = metricas.bootstrap_ic(g.d_mcc.values)
        dif = g.d_mcc.dropna().values
        p = wilcoxon(dif).pvalue if len(dif) >= 6 and np.any(dif != 0) else np.nan
        filas.append(dict(modelo=mo, metodo=met, mult=mu, n_real=n, n=len(g),
                          d_mcc=g.d_mcc.mean(), d_mcc_ic_inf=lo, d_mcc_ic_sup=hi,
                          d_f1=g.d_f1.mean(), p_wilcoxon=p))
    gan = pd.DataFrame(filas)
    ok = gan.p_wilcoxon.notna()
    gan.loc[ok, 'p_holm'] = metricas.holm(gan.loc[ok, 'p_wilcoxon'].values)
    gan['significativo_holm'] = gan.p_holm < 0.05
    gan.to_csv(SALIDA / 'tabla_ganancias.csv', index=False)

    # 3) McNemar exacto + Wilson con la región completa, sin aumento
    fp = ENTRADA / 'predicciones_all.csv'
    if fp.exists():
        pr = pd.read_csv(fp)
        pr = pr[(pr.metodo == 'Ninguno') & (pr.rep == 0)]
        pr['correcto'] = (pr.proba >= 0.5).astype(int) == pr.y
        filas = []
        for dirc, g in pr.groupby('direccion'):
            piv = g.pivot(index='idx', columns='modelo', values='correcto')
            for mo in piv.columns:
                lo, hi = metricas.wilson(int(piv[mo].sum()), len(piv))
                filas.append(dict(direccion=dirc, comparacion=mo, accuracy=piv[mo].mean(), ic_wilson=f'[{lo:.4f}; {hi:.4f}]'))
            mods = list(piv.columns)
            for i in range(len(mods)):
                for j in range(i + 1, len(mods)):
                    n01, n10, p = metricas.mcnemar_exacto(piv[mods[i]], piv[mods[j]])
                    filas.append(dict(direccion=dirc, comparacion=f'{mods[i]} vs {mods[j]}',
                                      solo_primero_acierta=n01, solo_segundo_acierta=n10, p_mcnemar_exacto=p))
        pd.DataFrame(filas).to_csv(SALIDA / 'mcnemar_region_completa.csv', index=False)

    # 4) Figura: líneas base vs modelos sin aumento
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    x = np.arange(len(ns))
    for mo in ['RF', 'XGB', 'MLP', 'LogReg', 'UmbralFFMC']:
        t = abs_[(abs_.modelo == mo) & (abs_.metodo == 'Ninguno')].set_index('n_real').reindex(ns)
        if t.mcc_media.isna().all():
            continue
        ls = '--' if mo == 'UmbralFFMC' else '-'
        ax.errorbar(x, t.mcc_media, yerr=[t.mcc_media - t.mcc_ic_inf, t.mcc_ic_sup - t.mcc_media],
                    color=COLOR[mo], marker=MARCA[mo], ms=5, lw=1.6, ls=ls, capsize=2, label=mo)
    ax.set_xticks(x, [n if n != 'all' else 'región\ncompleta' for n in ns])
    ax.set_xlabel('Registros reales de entrenamiento', color=TEXTO, fontsize=9)
    ax.set_ylabel('MCC en la región de prueba', color=TEXTO, fontsize=9)
    estilo(ax); ax.legend(frameon=False, fontsize=8, ncol=2)
    guardar(fig, 'fig_lineas_base')

    # 5) Figura: ganancias por método (multiplicador fijo), un panel por modelo
    mods = [m for m in ['RF', 'XGB', 'MLP'] if m in set(gan.modelo)]
    fig, axs = plt.subplots(1, len(mods), figsize=(3.2 * len(mods), 3.4), sharey=True)
    axs = np.atleast_1d(axs)
    g5 = gan[gan.mult == a.mult_figura]
    for ax, mo in zip(axs, mods):
        ax.axhline(0, color=TEXTO2, lw=1)
        for k, met in enumerate(['CVAE', 'CTGAN', 'TVAE', 'SMOTE', 'Ruido', 'ROS']):
            t = g5[(g5.modelo == mo) & (g5.metodo == met)].set_index('n_real').reindex(ns)
            if t.d_mcc.isna().all():
                continue
            off = (k - 2.5) * 0.06
            ax.errorbar(x + off, t.d_mcc, yerr=[t.d_mcc - t.d_mcc_ic_inf, t.d_mcc_ic_sup - t.d_mcc],
                        color=COLOR[met], marker=MARCA[met], ms=4.5, lw=1.4, capsize=1.5, label=met)
        ax.set_title(mo, fontsize=9, color=TEXTO)
        ax.set_xticks(x, [n if n != 'all' else 'todo' for n in ns])
        ax.set_xlabel('Registros reales', color=TEXTO, fontsize=8)
        estilo(ax)
    axs[0].set_ylabel('ΔMCC frente a sin aumento', color=TEXTO, fontsize=9)
    axs[-1].legend(frameon=False, fontsize=7, loc='best')
    fig.suptitle(f'Ganancia del aumento ({a.mult_figura:g}× sintéticos por registro real); barras: IC 95 %',
                 fontsize=9, color=TEXTO2)
    fig.tight_layout()
    guardar(fig, f'fig_ganancias_mult{a.mult_figura:g}')

    pd.set_option('display.width', 200)
    print('\nLíneas base y modelos sin aumento (MCC medio):')
    print(abs_[abs_.metodo == 'Ninguno'].pivot(index='modelo', columns='n_real', values='mcc_media')[ns].round(3))
    print(f'\nΔMCC medio vs. sin aumento (mult = {a.mult_figura:g}); * = significativo tras Holm:')
    t = g5.assign(v=g5.d_mcc.round(3).astype(str) + np.where(g5.significativo_holm, '*', ''))
    print(t.pivot_table(index=['modelo', 'metodo'], columns='n_real', values='v', aggfunc='first')[ns])
    print(f'\nArchivos en {SALIDA}')


if __name__ == '__main__':
    main()
