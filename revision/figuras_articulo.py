"""Figuras del artículo (versión Tecnológicas) a partir de revision/resultados/.

  fig1_diseno.(png|svg)            diseño experimental
  fig2_lineas_base.(png|svg)       MCC sin aumento vs. registros reales (modelos y líneas base)
  fig3_ganancias.(png|svg)         ΔMCC vs. sin aumento por método (5×), un panel por clasificador
  fig4_fidelidad_utilidad.(png|svg) fidelidad (C2ST) frente a utilidad (ΔMCC con 10–20 registros)

Uso:  python -m revision.figuras_articulo
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter

from revision.datos import RAIZ
from revision.analizar import COLOR, MARCA, TEXTO, TEXTO2, estilo, ORDEN_N

RES = RAIZ / 'revision' / 'resultados'
SAL = RES / 'figuras_articulo'
METODOS = ['CVAE', 'CTGAN', 'TVAE', 'SMOTE', 'Ruido', 'ROS']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8})


def coma(eje, decimales):
    """Separador decimal con coma y signo menos tipográfico (norma de la revista)."""
    eje.set_major_formatter(FuncFormatter(
        lambda v, _p: f'{v:.{decimales}f}'.replace('-', '\u2212').replace('.', ',')))


def guardar(fig, nombre):
    SAL.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(SAL / f'{nombre}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def fig_diseno():
    fig, ax = plt.subplots(figsize=(6.8, 2.9)); ax.axis('off')
    ax.set_xlim(0, 100); ax.set_ylim(0, 44)
    cajas = [
        (1, 'Región de\nentrenamiento', 'Bejaia o\nSidi-Bel Abbes'),
        (21, 'Submuestra\nreal', 'estratificada:\nn = 10, 20, 40, 80\no región completa\n(10 repeticiones)'),
        (41, 'Aumento\nsintético', 'ROS, ruido, SMOTE,\nCTGAN, TVAE, CVAE\n(1×, 5×, 25×),\najustados solo con\nla submuestra'),
        (61, 'Clasificadores', 'RF, XGBoost, MLP\n+ umbral FFMC\ny reg. logística'),
        (81, 'Región de\nprueba', 'la otra región\n(nunca usada para\najustar nada)'),
    ]
    for x, titulo, detalle in cajas:
        ax.add_patch(FancyBboxPatch((x, 14), 17, 26, boxstyle='round,pad=0.4,rounding_size=1.5',
                                    fc='#f3f2ef', ec=TEXTO2, lw=0.9))
        ax.text(x + 8.5, 35, titulo, ha='center', va='top', fontsize=7.5, weight='bold', color=TEXTO)
        ax.text(x + 8.5, 25.5, detalle, ha='center', va='top', fontsize=6.6, color=TEXTO2)
    for x in (18.6, 38.6, 58.6, 78.6):
        ax.annotate('', xy=(x + 2.2, 27), xytext=(x, 27), arrowprops=dict(arrowstyle='-|>', color=TEXTO2, lw=1))
    ax.text(50, 7.5, 'Métricas pareadas por repetición: ΔMCC = MCC(con aumento) − MCC(sin aumento) · '
            'Wilcoxon con corrección de Holm', ha='center', fontsize=6.8, color=TEXTO)
    ax.text(50, 2.5, 'Análisis complementarios: calidad de los sintéticos (KS, MMD, C2ST, DCR, TSTR) y '
            'sensibilidad sobre 517 incendios de Portugal', ha='center', fontsize=6.8, color=TEXTO2)
    guardar(fig, 'fig1_diseno')


def fig_lineas_base(abs_):
    ns = [n for n in ORDEN_N if n in set(abs_.n_real)]; x = np.arange(len(ns))
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    for mo, etiqueta in [('RF', 'Random Forest'), ('XGB', 'XGBoost'), ('MLP', 'MLP'),
                         ('LogReg', 'Regresión logística'), ('UmbralFFMC', 'Umbral FFMC')]:
        t = abs_[(abs_.modelo == mo) & (abs_.metodo == 'Ninguno')].set_index('n_real').reindex(ns)
        ax.errorbar(x, t.mcc_media, yerr=[t.mcc_media - t.mcc_ic_inf, t.mcc_ic_sup - t.mcc_media],
                    color=COLOR[mo], marker=MARCA[mo], ms=4.5, lw=1.5, capsize=2,
                    ls='--' if mo == 'UmbralFFMC' else '-', label=etiqueta)
    ax.set_xticks(x, [n if n != 'all' else 'región\ncompleta' for n in ns])
    ax.set_xlabel('Registros reales de entrenamiento', color=TEXTO)
    ax.set_ylabel('MCC en la región de prueba', color=TEXTO)
    estilo(ax); coma(ax.yaxis, 2); ax.legend(frameon=False, fontsize=7, loc='lower right')
    guardar(fig, 'fig2_lineas_base')


def fig_ganancias(gan, mult=5.0):
    ns = [n for n in ORDEN_N if n in set(gan.n_real)]; x = np.arange(len(ns))
    g = gan[gan.mult == mult]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.8), sharey=True)
    for ax, (mo, tit) in zip(axs, [('RF', 'Random Forest'), ('XGB', 'XGBoost'), ('MLP', 'MLP')]):
        ax.axhline(0, color=TEXTO2, lw=0.9)
        for k, met in enumerate(METODOS):
            t = g[(g.modelo == mo) & (g.metodo == met)].set_index('n_real').reindex(ns)
            off = (k - 2.5) * 0.07
            ax.errorbar(x + off, t.d_mcc, yerr=[t.d_mcc - t.d_mcc_ic_inf, t.d_mcc_ic_sup - t.d_mcc],
                        color=COLOR[met], marker=MARCA[met], ms=3.8, lw=1.2, capsize=1.2, label=met)
        ax.set_title(tit, fontsize=8, color=TEXTO)
        ax.set_xticks(x, [n if n != 'all' else 'región\ncompleta' for n in ns])
        ax.set_xlabel('Registros reales', color=TEXTO)
        estilo(ax); coma(ax.yaxis, 2)
    axs[0].set_ylabel('ΔMCC frente a sin aumento', color=TEXTO)
    axs[-1].legend(frameon=False, fontsize=6.5, loc='lower right', ncol=2)
    fig.tight_layout()
    guardar(fig, 'fig3_ganancias')


def fig_fidelidad_utilidad(cal, gan):
    fid = cal.groupby('metodo').c2st_auc.mean()
    uti = gan[(gan.mult == 5) & gan.n_real.isin(['10', '20'])].groupby('metodo').d_mcc.mean()
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.axhline(0, color=TEXTO2, lw=0.9); ax.axvline(0.5, color=TEXTO2, lw=0.8, ls=':')
    for met in METODOS:
        ax.scatter(fid[met], uti[met], s=46, color=COLOR[met], marker=MARCA[met], zorder=3,
                   edgecolor='white', linewidth=1)
        ax.annotate(met, (fid[met], uti[met]), xytext=(5, 4), textcoords='offset points', fontsize=7, color=TEXTO)
    ax.set_xlabel('C2ST AUC (0,5 = indistinguible de los reales)', color=TEXTO)
    ax.set_ylabel('ΔMCC medio con 10–20 registros (5×)', color=TEXTO)
    ax.set_xlim(0.2, 1.13)
    estilo(ax); ax.grid(axis='x', color='#e4e3df', lw=0.8)
    coma(ax.xaxis, 1); coma(ax.yaxis, 3)
    guardar(fig, 'fig4_fidelidad_utilidad')


def main():
    abs_ = pd.read_csv(RES / 'analisis' / 'tabla_absoluta.csv', dtype={'n_real': str})
    gan = pd.read_csv(RES / 'analisis' / 'tabla_ganancias.csv', dtype={'n_real': str})
    cal = pd.read_csv(RES / 'calidad' / 'calidad_resumen.csv')
    fig_diseno(); fig_lineas_base(abs_); fig_ganancias(gan); fig_fidelidad_utilidad(cal, gan)
    print(f'Figuras en {SAL}')


if __name__ == '__main__':
    main()
