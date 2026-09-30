"""Experimento principal: ¿en qué grado de escasez de datos reales aporta el aumento sintético?

Diseño (validación externa entre regiones de Argelia):
  - Dirección: entrenar en una región, evaluar en la otra (ambos sentidos).
  - Tamaño real n_real ∈ SIZES: submuestra estratificada de la región de entrenamiento
    ('all' = la región completa). Cada tamaño se repite REPS veces con submuestras distintas.
  - Métodos: Ninguno, ROS, Ruido, SMOTE, CTGAN, TVAE, CVAE. Cada generador se ajusta SOLO con
    la submuestra real de esa repetición.
  - Cantidad de sintéticos: MULTS × n_real (mitad por clase). Se reportan TODOS los
    multiplicadores; ninguno se elige mirando el conjunto de prueba.
  - Clasificadores RF, XGB, MLP y líneas base (umbral FFMC, regresión logística).

Salida (reanudable; si se interrumpe, vuelva a ejecutar y continúa donde iba):
  resultados/escasez/resultados.csv          una fila por (dirección, n_real, rep, método, mult, modelo)
  resultados/escasez/predicciones_all.csv    predicciones por muestra con la región completa (para McNemar)

Uso:
  python -m revision.run_escasez                 # configuración completa del artículo
  python -m revision.run_escasez --rapido        # prueba de humo (minutos)
"""
import argparse, time, zlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from revision.datos import cargar_argelia, FEATURES, CLASE, RAIZ
from revision import generadores, modelos, metricas

SALIDA = RAIZ / 'revision' / 'resultados' / 'escasez'
CLAVE = ['direccion', 'n_real', 'rep', 'metodo', 'mult', 'modelo']


def semilla(*partes):
    return zlib.crc32('|'.join(map(str, partes)).encode()) % (2 ** 31)


def submuestra(df, n, seed):
    """Submuestra estratificada de tamaño n con al menos 2 registros por clase."""
    if n == 'all' or n >= len(df):
        return df
    rng = np.random.default_rng(seed)
    idx = []
    prop = df[CLASE].mean()
    n1 = int(np.clip(round(n * prop), 2, n - 2))
    for c, k in ((1, n1), (0, n - n1)):
        pool = df.index[df[CLASE] == c].to_numpy()
        idx.extend(rng.choice(pool, size=min(k, len(pool)), replace=False))
    return df.loc[idx]


def ajustar_y_evaluar(nombre, Xtr, ytr, Xte, esc, seed, device, mlp_epochs):
    clf = modelos.crear(nombre, seed=seed, device=device, col_ffmc=FEATURES.index('FFMC'),
                        mlp_epochs=mlp_epochs)
    if modelos.necesita_escalado(nombre):
        Xtr, Xte = esc.transform(Xtr), esc.transform(Xte)
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xte)[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sizes', default='10,20,40,80,all')
    ap.add_argument('--reps', type=int, default=10)
    ap.add_argument('--mults', default='1,5,25')
    ap.add_argument('--metodos', default=','.join(generadores.METODOS))
    ap.add_argument('--modelos', default=','.join(modelos.MODELOS))
    ap.add_argument('--gen-epochs', type=int, default=None, help='épocas de CTGAN/TVAE/CVAE (por defecto 300/300/200)')
    ap.add_argument('--mlp-epochs', type=int, default=100)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--rapido', action='store_true', help='prueba de humo: 2 tamaños, 1 rep, pocas épocas')
    ap.add_argument('--salida', default=str(SALIDA))
    a = ap.parse_args()

    if a.rapido:
        a.sizes, a.reps, a.mults, a.gen_epochs, a.mlp_epochs = '20,all', 1, '1,5', 30, 20
    sizes = [s if s == 'all' else int(s) for s in a.sizes.split(',')]
    mults = [float(m) for m in a.mults.split(',')]
    metodos, nombres_mod = a.metodos.split(','), a.modelos.split(',')

    out = Path(a.salida); out.mkdir(parents=True, exist_ok=True)
    f_res, f_pred = out / 'resultados.csv', out / 'predicciones_all.csv'
    hechos = set()
    if f_res.exists():
        prev = pd.read_csv(f_res, dtype={'n_real': str})
        hechos = set(map(tuple, prev[CLAVE].astype(str).values))

    alg = cargar_argelia()
    regiones = sorted(alg['region'].unique())
    direcciones = [(r, s) for r in regiones for s in regiones if r != s]
    print(f'Dispositivo: {a.device} | direcciones: {direcciones} | tamaños: {sizes} | reps: {a.reps} | mults: {mults}')

    t0 = time.time()
    for (r_tr, r_te) in direcciones:
        tr_full = alg[alg.region == r_tr].reset_index(drop=True)
        te = alg[alg.region == r_te].reset_index(drop=True)
        Xte, yte = te[FEATURES].values.astype(float), te[CLASE].values
        direccion = f'{r_tr}->{r_te}'
        for n in sizes:
            reps = a.reps          # con 'all' la submuestra es la misma; varían las semillas
            for rep in range(reps):
                s = semilla(direccion, n, rep)
                sub = submuestra(tr_full, n, s)
                Xr, yr = sub[FEATURES].values.astype(float), sub[CLASE].values
                n_eff = len(sub)
                filas, preds = [], []

                def registrar(metodo, mult, modelo, proba, n_sint):
                    m = metricas.calcular(yte, proba)
                    filas.append(dict(direccion=direccion, n_real=str(n), rep=rep, metodo=metodo, mult=mult,
                                      modelo=modelo, n_real_efectivo=n_eff, n_sint=n_sint, **m))
                    if n == 'all':
                        preds.append(pd.DataFrame(dict(direccion=direccion, rep=rep, metodo=metodo, mult=mult,
                                                       modelo=modelo, idx=np.arange(len(yte)), y=yte, proba=proba)))

                pendiente = lambda met, mu, mo: (direccion, str(n), str(rep), met, str(mu), mo) not in hechos
                esc = modelos.Escalador().fit(Xr)

                # Sin aumento + líneas base
                for mo in nombres_mod + modelos.BASELINES:
                    if pendiente('Ninguno', 0.0, mo):
                        registrar('Ninguno', 0.0, mo, ajustar_y_evaluar(mo, Xr, yr, Xte, esc, s, a.device, a.mlp_epochs), 0)

                # Con aumento
                for met in metodos:
                    faltan = [(mu, mo) for mu in mults for mo in nombres_mod if pendiente(met, mu, mo)]
                    if not faltan:
                        continue
                    k_max = int(round(max(mults) * n_eff / 2))
                    t1 = time.time()
                    gen = generadores.crear(met, seed=s, device=a.device, epochs=a.gen_epochs).ajustar(Xr, yr)
                    Xb, yb = gen.generar(k_max)
                    t_gen = time.time() - t1
                    for mu, mo in faltan:
                        k = int(round(mu * n_eff / 2))
                        Xtr = np.vstack([Xr, Xb[:2 * k]]); ytr = np.r_[yr, yb[:2 * k]]
                        registrar(met, mu, mo, ajustar_y_evaluar(mo, Xtr, ytr, Xte, esc, s, a.device, a.mlp_epochs), 2 * k)
                    print(f'  {direccion} n={n} rep={rep} {met:<6} generador {t_gen:5.1f}s')

                if filas:
                    pd.DataFrame(filas).to_csv(f_res, mode='a', header=not f_res.exists(), index=False)
                if preds:
                    pd.concat(preds).to_csv(f_pred, mode='a', header=not f_pred.exists(), index=False)
                print(f'{direccion} n={n} rep={rep}: {len(filas)} filas | {(time.time() - t0) / 60:.1f} min')
    print(f'Listo en {(time.time() - t0) / 60:.1f} min -> {f_res}')


if __name__ == '__main__':
    main()
