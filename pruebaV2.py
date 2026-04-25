"""
Helper para corregir (hipotéticamente) la unidad de wind speed en filas
provenientes del Forest Fires de Cortez & Morais (Montesinho, Portugal).

CONTEXTO: el DataFrame de pruebas combina registros de Algerian (con BUI y
FWI poblados) y de Portugal (sin BUI ni FWI, por lo tanto NaN en esas
columnas tras la unión). Los nombres de columnas ya están unificados al
formato que espera la API: temperature, rh, ws, rain, FFMC, DMC, DC, ISI,
BUI, FWI.

HIPÓTESIS: la columna ws en los registros de Portugal podría estar en m/s
en lugar de km/h (como dice la documentación de UCI), dado que sus valores
(media ~4) son implausiblemente bajos para días de incendio. Multiplicando
por 3.6 se obtiene un rango consistente con el Algerian.

USO:
    df_corregido = aplicar_correccion_viento_portugal(df)

Para desactivar el experimento, comentar la llamada a la función.
"""

import pandas as pd
import logging

logger = logging.getLogger(__name__)

# Factor de conversión m/s -> km/h
MS_TO_KMH = 3.6

# Columnas que distinguen Algerian de Portugal: en Portugal son siempre NaN
COLUMNAS_DISCRIMINANTES = ["BUI", "FWI"]

# Nombre de la columna de viento (ya unificado al formato de la API)
COL_VIENTO = "ws"


def _validar_columnas(df: pd.DataFrame) -> None:
    """Verifica que el DataFrame tenga las columnas que esperamos."""
    requeridas = COLUMNAS_DISCRIMINANTES + [COL_VIENTO]
    faltantes = [c for c in requeridas if c not in df.columns]
    if faltantes:
        raise KeyError(
            f"El DataFrame no tiene las columnas esperadas: {faltantes}. "
            f"Esta funcion asume nombres unificados al formato de la API."
        )


def aplicar_correccion_viento_portugal(
    df: pd.DataFrame,
    inplace: bool = False,
) -> pd.DataFrame:
    """
    Detecta filas que parecen provenir del dataset de Portugal (BUI y FWI
    en NaN) y multiplica su columna 'ws' por 3.6, asumiendo que la unidad
    real es m/s y no km/h.

    Las filas de Algerian (con BUI/FWI poblados) NO se modifican.

    Args:
        df: DataFrame con columnas ya unificadas (temperature, rh, ws, rain,
            FFMC, DMC, DC, ISI, BUI, FWI).
        inplace: si True modifica el DataFrame original; si False devuelve
                 una copia.

    Returns:
        DataFrame con 'ws' corregido en las filas de Portugal.
    """
    _validar_columnas(df)
    target_df = df if inplace else df.copy()

    # Mascara de filas Portugal: BUI Y FWI ambos NaN
    mascara_portugal = (
        target_df["BUI"].isna() & target_df["FWI"].isna()
    )

    n_portugal = int(mascara_portugal.sum())
    n_algerian = int((~mascara_portugal).sum())

    if n_portugal == 0:
        logger.info(
            "Ninguna fila identificada como Portugal (BUI y FWI NaN). "
            "Sin conversion. Total filas: %d.", len(target_df)
        )
        return target_df

    # Capturar rango original solo de las filas afectadas para el log
    ws_original = target_df.loc[mascara_portugal, COL_VIENTO]

    # Aplicar conversion SOLO a las filas de Portugal
    target_df.loc[mascara_portugal, COL_VIENTO] = (
        target_df.loc[mascara_portugal, COL_VIENTO] * MS_TO_KMH
    )

    ws_convertido = target_df.loc[mascara_portugal, COL_VIENTO]

    logger.info(
        "Conversion aplicada a %d filas de Portugal (de %d totales; "
        "%d de Algerian intactas). Rango ws Portugal: "
        "[%.2f, %.2f] -> [%.2f, %.2f].",
        n_portugal, len(target_df), n_algerian,
        ws_original.min(), ws_original.max(),
        ws_convertido.min(), ws_convertido.max(),
    )

    return target_df


# ---------- Inspeccion rapida ----------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # DataFrame mezclado: 2 filas Algerian + 3 filas Portugal
    df_mezclado = pd.DataFrame({
        "temperature": [29, 33, 8.2, 18.0, 14.6],
        "rh":          [57, 61, 51,   33,   33],
        "ws":          [18, 13, 6.7,  0.9,  1.3],
        "rain":        [0.0, 1.3, 0.0, 0.0, 0.0],
        "FFMC":        [65.7, 64.4, 86.2, 90.6, 90.6],
        "DMC":         [3.4, 4.1, 26.2, 35.4, 43.7],
        "DC":          [7.6, 7.6, 94.3, 669.1, 686.9],
        "ISI":         [1.3, 1.0, 5.1, 6.7, 6.7],
        "BUI":         [3.4, 3.9, None, None, None],
        "FWI":         [0.5, 0.4, None, None, None],
    })

    print("\n--- ANTES ---")
    print(df_mezclado[["ws", "BUI", "FWI"]])

    resultado = aplicar_correccion_viento_portugal(df_mezclado)

    print("\n--- DESPUES ---")
    print(resultado[["ws", "BUI", "FWI"]])