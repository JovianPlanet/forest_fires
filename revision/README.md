# Protocolo de revisión — Tecnológicas

Código nuevo para responder la pregunta replanteada del artículo:

> **¿En qué grado de escasez de datos reales aporta el aumento sintético (CVAE, CTGAN, TVAE, SMOTE) a la
> predicción de incendios con variables del sistema FWI?**

No modifica ningún archivo existente del repositorio: todo vive en `revision/` y los resultados en
`revision/resultados/`.

## Qué corrige respecto al protocolo anterior

| Problema del protocolo anterior | Cómo lo resuelve este código |
| --- | --- |
| Prueba = incendios de Portugal + no-incendios de Argelia (clase confundida con país) | Validación externa **entre regiones de Argelia** (Bejaia ⇄ Sidi-Bel Abbes), ambas clases en entrenamiento y prueba. Portugal queda solo como análisis de sensibilidad (Recall). |
| n* elegido maximizando F1 en prueba | No se elige nada con la prueba: se reportan **todos** los multiplicadores (1×, 5×, 25×). |
| El CVAE se entrenaba con train + val (fuga) | Cada generador se ajusta **solo** con la submuestra real de entrenamiento de esa repetición. |
| Semillas que no variaban los sintéticos | Cada repetición usa una submuestra real y una semilla distintas para generador y modelo. |
| Sin líneas base ni comparación de métodos | Umbral FFMC, regresión logística, ROS, ruido gaussiano, SMOTE, CTGAN, TVAE y CVAE, mismo protocolo. |
| Hiperparámetros ajustados con 157 registros | Hiperparámetros fijos por defecto, iguales en todas las condiciones (ver `modelos.py`). |
| Estadística sin potencia | MCC, balanced accuracy, PR-AUC; IC bootstrap; Wilcoxon pareado con Holm; McNemar exacto; Wilson. |

## Instalación (en el entorno virtual del proyecto)

```powershell
cd C:\Users\david\Codes\python\torchprojects\forest_fires
.\venv\Scripts\Activate.ps1
pip install -r revision\requirements-revision.txt
```

## Ejecución

Desde la raíz del repositorio (`forest_fires/`), en este orden:

```powershell
python -m revision.datos                  # 1. descarga Argelia con la región y verifica (debe decir OK)
python -m revision.run_escasez --rapido   # 2. prueba de humo (~2–5 min). Luego borre revision\resultados\escasez
python -m revision.run_escasez            # 3. experimento completo (varias horas; reanudable)
python -m revision.run_calidad            # 4. calidad de los sintéticos (Tabla 3)
python -m revision.run_portugal           # 5. sensibilidad con Portugal y cambio de dominio
python -m revision.analizar               # 6. tablas y figuras para el artículo
```

O todo seguido con `.\revision\ejecutar_todo.ps1`.

- **Reanudable:** si `run_escasez` se interrumpe, vuelva a ejecutarlo; salta lo ya calculado.
- **GPU:** se usa automáticamente si `torch.cuda.is_available()`; forzar CPU con `--device cpu`.
- **Sin internet / UCI caído:** descargue el CSV original de UCI (id 547) y guárdelo como
  `data/raw/Argelia/Algerian_forest_fires_dataset_UPDATE.csv`; `datos.py` lo usa en lugar de `ucimlrepo`.

## Diseño experimental

- **Direcciones:** Bejaia → Sidi-Bel Abbes y Sidi-Bel Abbes → Bejaia.
- **Tamaño real:** 10, 20, 40, 80 registros (submuestra estratificada) y la región completa (~121); 10 repeticiones.
- **Aumento:** multiplicadores 1×, 5×, 25× del tamaño real, mitad por clase.
- **Posprocesamiento común:** recorte al rango observado y redondeo de variables enteras, igual para todos los métodos.
- **Clasificadores:** RF (300 árboles), XGBoost (200 árboles, profundidad 3), MLP con la arquitectura del artículo (100 épocas).

## Salidas

| Archivo | Uso en el artículo |
| --- | --- |
| `resultados/escasez/resultados.csv` | datos crudos (una fila por condición) |
| `resultados/analisis/tabla_ganancias.csv` | tabla principal: ΔMCC vs. sin aumento, IC 95 %, Wilcoxon + Holm |
| `resultados/analisis/tabla_absoluta.csv`, `tabla_lineas_base.csv` | desempeño absoluto y líneas base |
| `resultados/analisis/mcnemar_region_completa.csv` | comparación entre modelos (McNemar exacto, Wilson) |
| `resultados/analisis/fig_lineas_base.*`, `fig_ganancias_mult*.*` | figuras (PNG 300 dpi y SVG) |
| `resultados/calidad/calidad_resumen.csv`, `calidad_ks.csv` | nueva Tabla 3 (KS, MMD, C2ST, DCR, TSTR) |
| `resultados/portugal/*.csv` | cambio de dominio y Recall sobre los 517 incendios |

Entregue la carpeta `revision/resultados/` completa para redactar la nueva versión del artículo.
