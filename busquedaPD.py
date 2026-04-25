r"""
predict_from_csv.py
-------------------
Lee un CSV con columnas de entrada para la API de predicción de incendios,
llama a http://localhost:8000/predict por cada fila y guarda los resultados
como nuevas columnas en un CSV de salida.

Uso:
    python predict_from_csv.py --input datos.csv --output resultados.csv
    python busquedaPD.py --input "C:\Users\an-ge\PycharmProjects\InvestigacionIncendiosForestales\data\raw\dataset_test_combined.csv" --output "C:\Users\an-ge\PycharmProjects\InvestigacionIncendiosForestales\prueba_correcion_aire.csv"

Dependencias:
    pip install requests pandas tqdm


"""

import argparse
import sys
import time

import pandas as pd
import requests
from tqdm import tqdm
from pruebaV2 import aplicar_correccion_viento_portugal
# ── Configuración ──────────────────────────────────────────────────────────────

API_URL = "http://localhost:8000/predict"
TIMEOUT = 10          # segundos por request
RETRY_ATTEMPTS = 3    # reintentos ante fallos de red
RETRY_DELAY = 2       # segundos entre reintentos

# Columnas que espera la API (deben existir en el CSV de entrada)
REQUIRED_COLUMNS = ["DC", "DMC", "FFMC", "ISI", "rain", "rh", "temperature", "ws"]

# Columnas que devuelve la API (se agregarán al CSV de salida)
RESULT_COLUMNS = ["prediction", "label", "confidence", "probability_fire", "probability_no_fire"]


# ── Funciones ──────────────────────────────────────────────────────────────────

def call_api(payload: dict, row_index: int) -> dict:
    """
    Llama a la API con reintentos. Devuelve un dict con los resultados
    o un dict con valores None si todos los intentos fallan.
    """
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            response = requests.post(API_URL, json=payload, timeout=TIMEOUT)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.ConnectionError:
            print(f"\n[Fila {row_index}] ❌ No se puede conectar a {API_URL}. "
                  "¿Está corriendo el servidor?", file=sys.stderr)
            sys.exit(1)                      # fallo fatal: no tiene sentido seguir
        except requests.exceptions.Timeout:
            print(f"\n[Fila {row_index}] ⚠️  Timeout (intento {attempt}/{RETRY_ATTEMPTS})",
                  file=sys.stderr)
        except requests.exceptions.HTTPError as e:
            print(f"\n[Fila {row_index}] ⚠️  HTTP {e.response.status_code}: {e.response.text} "
                  f"(intento {attempt}/{RETRY_ATTEMPTS})", file=sys.stderr)
        except Exception as e:
            print(f"\n[Fila {row_index}] ⚠️  Error inesperado: {e} "
                  f"(intento {attempt}/{RETRY_ATTEMPTS})", file=sys.stderr)

        if attempt < RETRY_ATTEMPTS:
            time.sleep(RETRY_DELAY)

    # Todos los intentos fallaron → rellenar con None para no perder la fila
    return {col: None for col in RESULT_COLUMNS}


def build_payload(row: pd.Series) -> dict:
    """Extrae del row solo los campos que necesita la API."""
    return {
        "DC":          float(row["DC"]),
        "DMC":         float(row["DMC"]),
        "FFMC":        float(row["FFMC"]),
        "ISI":         float(row["ISI"]),
        "rain":        float(row["rain"]),
        "rh":          float(row["rh"]),
        "temperature": float(row["temperature"]),
        "ws":          float(row["ws"]),
    }


def run(input_path: str, output_path: str) -> None:
    # 1. Leer CSV
    print(f"📂 Leyendo {input_path}...")
    try:
        df = pd.read_csv(input_path)
        df = aplicar_correccion_viento_portugal(df)
    except FileNotFoundError:
        print(f"❌ Archivo no encontrado: {input_path}", file=sys.stderr)
        sys.exit(1)

    # 2. Validar columnas requeridas
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        print(f"❌ Columnas faltantes en el CSV: {missing}", file=sys.stderr)
        print(f"   Columnas disponibles: {list(df.columns)}", file=sys.stderr)
        sys.exit(1)

    print(f"✅ {len(df)} filas encontradas. Iniciando predicciones...\n")

    # 3. Inicializar columnas de resultado
    for col in RESULT_COLUMNS:
        df[col] = None

    # 4. Iterar filas y llamar la API
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Prediciendo"):
        payload = build_payload(row)
        result  = call_api(payload, row_index=idx)

        for col in RESULT_COLUMNS:
            df.at[idx, col] = result.get(col)

    # 5. Guardar resultado
    df.to_csv(output_path, index=False)
    print(f"\n✅ Resultados guardados en: {output_path}")

    # 6. Resumen rápido
    failed = df["prediction"].isna().sum()
    if failed:
        print(f"⚠️  {failed} filas con error (valores None en columnas de resultado).")
    else:
        print(f"🎉 Todas las filas procesadas correctamente.")


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Itera un CSV contra la API de predicción de incendios y guarda los resultados."
    )
    parser.add_argument("--input",  required=True, help="Ruta al CSV de entrada")
    parser.add_argument("--output", required=True, help="Ruta al CSV de salida")
    args = parser.parse_args()

    run(args.input, args.output)