"""
Genera los CSV de train/val/test para el pipeline src/ (Opción C).

Separación estricta de dominios:
  - Argelia 65 %  → train  (fire + no-fire reales)
  - Argelia 20 %  → val    (fire + no-fire reales)
  - Argelia 15 %  → reservado — SOLO los no-fire van al test
  - Portugal 100% → test   (todos etiquetados fire=1, eventos reales)

El test se construye como:
  fire=1  : submuestra de Portugal  (≤ TEST_FIRE_RATIO × n_no_fire)
  no-fire=0: Argelia reservado no-fire

Ajusta TEST_FIRE_RATIO para controlar el desbalance en el test set.

Salida:
  data/raw/Argelia/dataset_train_argelia.csv
  data/raw/Argelia/dataset_val_argelia.csv
  data/raw/Portugal/dataset_test_portugal.csv

Ejecutar desde forest_fires/:
  python generate_datasets.py
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo

SEED            = 42
TEST_FIRE_RATIO = 5   # máximo fire:no-fire en test (aumentar = más Portugal en test)
FEATURE_COLS    = ['temperature', 'rh', 'ws', 'rain', 'FFMC', 'DMC', 'DC', 'ISI']
CLASS_COL       = 'Classes'
BASE            = Path(__file__).resolve().parent


# ── Argelia ───────────────────────────────────────────────────────────────────
def load_algeria():
    ds = fetch_ucirepo(id=547)
    X = ds.data.features.copy()
    y = ds.data.targets.copy()

    X = X.rename(columns={'Temperature': 'temperature', ' RH': 'rh',
                           ' Ws': 'ws', 'Rain ': 'rain'})
    X = X.drop(columns=['region', 'year'], errors='ignore')

    X = X.drop(index=165, errors='ignore')
    y = y.drop(index=165, errors='ignore')

    X['FWI'] = pd.to_numeric(X['FWI'], errors='coerce')
    X['DC']  = pd.to_numeric(X['DC'],  errors='coerce')

    y = y.iloc[:, 0].astype(str).str.strip().str.lower()
    y = y.map(lambda v: 1 if 'fire' in v and 'not' not in v else 0)

    df = X[FEATURE_COLS].copy()
    df[CLASS_COL] = y.values
    return df.dropna().reset_index(drop=True)


# ── Portugal ──────────────────────────────────────────────────────────────────
def load_portugal():
    """
    El dataset de Portugal (UCI Forest Fires) contiene ÚNICAMENTE eventos de
    incendio. La columna 'area' indica hectáreas quemadas, no fire/no-fire.
    Todos los registros se etiquetan como fire=1.
    """
    ds = pd.read_csv(BASE / 'ds' / 'forestfiresportugal.csv')
    ds = ds.rename(columns={'temp': 'temperature', 'RH': 'rh', 'wind': 'ws'})
    ds[CLASS_COL] = 1  # todos son eventos de incendio
    return ds[FEATURE_COLS + [CLASS_COL]].copy().reset_index(drop=True)


# ── Split y guardado ──────────────────────────────────────────────────────────
def main():
    print("Cargando Argelia desde ucimlrepo...")
    df_alg = load_algeria()
    print(f"  Argelia: {len(df_alg)} muestras  {df_alg[CLASS_COL].value_counts().to_dict()}")

    print("Cargando Portugal desde CSV...")
    df_por = load_portugal()
    print(f"  Portugal: {len(df_por)} muestras — todos fire=1 (eventos reales de incendio)")

    # ── Argelia split 65 / 20 / 15 ───────────────────────────────────────────
    # Primer corte: reservar 15 % para test (solo se usará la clase no-fire)
    alg_main, alg_reserved = train_test_split(
        df_alg, test_size=0.15,
        stratify=df_alg[CLASS_COL],
        random_state=SEED
    )
    # Segundo corte: del 85 % restante, 15 % del total → val (~17.6 % del main)
    alg_train, alg_val = train_test_split(
        alg_main, test_size=round(0.20 / 0.85, 4),   # val = 20 % del total
        stratify=alg_main[CLASS_COL],
        random_state=SEED
    )

    # ── Test: Portugal (submuestra fire) + Argelia reservado (solo no-fire) ──
    alg_test_no_fire = alg_reserved[alg_reserved[CLASS_COL] == 0].copy()
    n_no_fire  = len(alg_test_no_fire)
    n_fire_max = n_no_fire * TEST_FIRE_RATIO          # ratio configurable
    por_fire   = df_por.sample(
        n=min(len(df_por), n_fire_max), random_state=SEED
    )
    df_test = pd.concat([por_fire, alg_test_no_fire], ignore_index=True)

    out_alg = BASE / 'data' / 'raw' / 'Argelia'
    out_por = BASE / 'data' / 'raw' / 'Portugal'
    out_alg.mkdir(parents=True, exist_ok=True)
    out_por.mkdir(parents=True, exist_ok=True)

    alg_train.to_csv(out_alg / 'dataset_train_argelia.csv', index=False)
    alg_val.to_csv(  out_alg / 'dataset_val_argelia.csv',   index=False)
    df_test.to_csv(  out_por / 'dataset_test_portugal.csv',  index=False)

    fire_test   = int((df_test[CLASS_COL] == 1).sum())
    nofire_test = int((df_test[CLASS_COL] == 0).sum())
    print("\n✅ Archivos generados (Opción C — Portugal solo clase positiva):")
    print(f"  Train (Argelia 65 %) : {len(alg_train)} muestras"
          f"  {alg_train[CLASS_COL].value_counts().to_dict()}"
          f" → data/raw/Argelia/dataset_train_argelia.csv")
    print(f"  Val   (Argelia 20 %) : {len(alg_val)} muestras"
          f"  {alg_val[CLASS_COL].value_counts().to_dict()}"
          f" → data/raw/Argelia/dataset_val_argelia.csv")
    print(f"  Test  (ratio {fire_test}:{nofire_test}) : {len(df_test)} muestras"
          f"  — {fire_test} Portugal fire + {nofire_test} Argelia no-fire"
          f" → data/raw/Portugal/dataset_test_portugal.csv")
    if fire_test / max(nofire_test, 1) > 4:
        print(f"  ⚠️  Ratio {fire_test}:{nofire_test} — ajusta TEST_FIRE_RATIO en generate_datasets.py")


if __name__ == '__main__':
    main()
