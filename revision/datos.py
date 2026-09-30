"""Carga de datos para el protocolo de revisión.

- Argelia (UCI id=547) CON la columna de región (Bejaia / Sidi-Bel Abbes).
- Portugal (UCI Forest Fires, Montesinho): todos los registros son incendios (clase 1).

La primera vez descarga Argelia con ucimlrepo y guarda una copia local en
data/raw/Argelia/argelia_con_region.csv; las ejecuciones siguientes usan esa copia.
"""
from pathlib import Path
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
FEATURES = ['temperature', 'rh', 'ws', 'rain', 'FFMC', 'DMC', 'DC', 'ISI']
CLASE = 'Classes'
CACHE_ARGELIA = RAIZ / 'data' / 'raw' / 'Argelia' / 'argelia_con_region.csv'
RUTA_PORTUGAL = RAIZ / 'ds' / 'forestfiresportugal.csv'


CSV_UCI_ORIGINAL = RAIZ / 'data' / 'raw' / 'Argelia' / 'Algerian_forest_fires_dataset_UPDATE.csv'


def _nombrar_regiones(df, col_region):
    """Asigna nombres por contenido, sin depender de cómo codifique UCI la región:
    Bejaia tiene 59 incendios y Sidi-Bel Abbes 78 (valores publicados en UCI)."""
    fuegos = df.groupby(col_region)[CLASE].sum().sort_values()
    if len(fuegos) != 2:
        raise RuntimeError(f'Se esperaban 2 regiones y hay {len(fuegos)}: {fuegos.to_dict()}')
    nombres = {fuegos.index[0]: 'Bejaia', fuegos.index[1]: 'SidiBelAbbes'}
    df['region'] = df[col_region].map(nombres)
    return df


def _desde_csv_original(ruta):
    """Lee el CSV original de UCI (dos bloques con encabezado 'Region Dataset')."""
    filas, bloque = [], None
    for linea in open(ruta, encoding='utf-8', errors='ignore'):
        t = linea.strip()
        if 'Region' in t:
            bloque = 0 if bloque is None else 1
            continue
        if not t or t.lower().startswith('day'):
            continue
        c = [x.strip() for x in t.split(',')]
        if len(c) == 14:
            filas.append(c + [bloque])
    cols = ['day', 'month', 'year', 'temperature', 'rh', 'ws', 'rain', 'FFMC', 'DMC', 'DC', 'ISI',
            'BUI', 'FWI', CLASE, 'bloque']
    return pd.DataFrame(filas, columns=cols), 'bloque'


def cargar_argelia(forzar_descarga=False):
    if CACHE_ARGELIA.exists() and not forzar_descarga:
        return pd.read_csv(CACHE_ARGELIA)

    if CSV_UCI_ORIGINAL.exists():                     # alternativa sin internet
        X, col_region = _desde_csv_original(CSV_UCI_ORIGINAL)
        etiqueta = X[CLASE]
    else:
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=547)
        X = ds.data.features.copy()
        X.columns = [c.strip() for c in X.columns]
        X = X.rename(columns={'Temperature': 'temperature', 'RH': 'rh', 'Ws': 'ws', 'Rain': 'rain'})
        if 'region' not in X.columns:
            raise RuntimeError('La versión de UCI descargada no trae la columna "region". Descargue el CSV '
                               f'original de UCI y guárdelo como {CSV_UCI_ORIGINAL}')
        col_region = 'region'
        etiqueta = ds.data.targets.iloc[:, 0]
    df = X[FEATURES].apply(lambda s: pd.to_numeric(s, errors='coerce'))
    df['_reg'] = X[col_region].values
    etiqueta = pd.Series(etiqueta).astype(str).str.strip().str.lower().values
    df[CLASE] = [1 if ('fire' in v and 'not' not in v) else (0 if 'not' in v else np.nan) for v in etiqueta]
    df = df.dropna().reset_index(drop=True)
    df[CLASE] = df[CLASE].astype(int)
    df = _nombrar_regiones(df, '_reg').drop(columns='_reg')
    df = df[FEATURES + ['region', CLASE]]
    CACHE_ARGELIA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE_ARGELIA, index=False)
    return df


def cargar_portugal():
    pt = pd.read_csv(RUTA_PORTUGAL).rename(columns={'temp': 'temperature', 'RH': 'rh', 'wind': 'ws'})
    pt = pt[FEATURES].copy()
    pt[CLASE] = 1
    return pt


def resumen():
    alg = cargar_argelia()
    print(f'Argelia: {len(alg)} registros')
    print(alg.groupby('region')[CLASE].agg(['count', 'sum']).rename(columns={'sum': 'fire'}))
    print(f'Portugal: {len(cargar_portugal())} registros (todos fire)')
    esperado = {'Bejaia': (122, 59), 'SidiBelAbbes': (121, 78)}
    real = {r: (len(g), int(g[CLASE].sum())) for r, g in alg.groupby('region')}
    print('Verificación contra UCI (registros, incendios):', 'OK' if real == esperado else f'DIFERENTE {real}')


if __name__ == '__main__':
    resumen()
