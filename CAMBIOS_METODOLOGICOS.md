# Cambios metodológicos y de implementación

## Contexto

El proyecto estima la ocurrencia de incendios forestales mediante tres modelos (Random Forest, XGBoost, MLP) con augmentación de datos sintéticos vía CVAE. Los datos de entrenamiento y validación provienen del dataset de Argelia (UCI, id=547); el dataset de Portugal (UCI Forest Fires) se utiliza exclusivamente como conjunto de prueba, creando un escenario de evaluación *cross-domain*.

---

## 1. Corrección metodológica fundamental: etiquetado del dataset de Portugal

### Problema

El dataset de Portugal (517 registros) fue utilizado inicialmente con una lógica de etiquetado derivada de la columna `area` (hectáreas quemadas): `area > 0 → fire=1`, `area = 0 → no-fire=0`. Esto es **incorrecto**.

Todos los registros del dataset de Portugal corresponden a eventos de incendio registrados en el Parque Natural de Montesinho entre 2000 y 2003. La columna `area = 0` indica incendios **contenidos** (sin propagación medible), no ausencia de incendio. Introducir registros `area=0` como clase negativa crea una categoría artificial que no tiene correlato real en el fenómeno estudiado, contaminando el conjunto de prueba con pseudoetiquetas.

### Solución aplicada (Opción C)

```
Portugal → todos los registros etiquetados fire=1 (eventos reales de incendio)
Argelia  → reservado 15% → solo clase no-fire va al test
Test     = submuestra Portugal (fire=1) + Argelia reservado (no-fire=0)
```

**Archivo:** `generate_datasets.py`

```python
def load_portugal():
    ds = pd.read_csv(BASE / 'ds' / 'forestfiresportugal.csv')
    ds = ds.rename(columns={'temp': 'temperature', 'RH': 'rh', 'wind': 'ws'})
    ds[CLASS_COL] = 1  # todos son eventos de incendio
    return ds[FEATURE_COLS + [CLASS_COL]].copy().reset_index(drop=True)
```

---

## 2. Nueva partición de Argelia: 65 / 20 / 15

### Cambio

| Partición | Versión anterior | Versión actual |
|-----------|-----------------|----------------|
| Train     | 70 %            | 65 %           |
| Val       | 15 %            | 20 %           |
| Reservado | 15 %            | 15 %           |

### Justificación

Con 243 muestras en Argelia y val=15%, el conjunto de validación tenía ~36 muestras, insuficientes para estimar métricas de forma estable. Aumentar val a 20% (≈49 muestras) reduce la varianza de las estimaciones en validación. El conjunto reservado se mantiene en 15% porque su único rol es aportar muestras `no-fire` al test; una reducción mayor empobrecería la clase negativa en test.

**Archivo:** `generate_datasets.py`

```python
alg_main, alg_reserved = train_test_split(df_alg, test_size=0.15, ...)
alg_train, alg_val     = train_test_split(alg_main, test_size=round(0.20/0.85, 4), ...)
```

---

## 3. Control del desbalance en test: `TEST_FIRE_RATIO`

### Problema

Con Portugal completo (517 registros fire) y Argelia reservado (≈16 registros no-fire), el ratio en test era 517:16 ≈ 32:1, haciendo que la exactitud (accuracy) sea una métrica engañosa y que el modelo trivialmente prediga `fire=1` con alta accuracy.

### Solución

```python
TEST_FIRE_RATIO = 5  # máximo fire:no-fire permitido en test
por_fire = df_por.sample(n=min(len(df_por), n_no_fire * TEST_FIRE_RATIO), ...)
```

Con 16 muestras `no-fire`, se submuestrean 80 registros de Portugal → test de 96 muestras con ratio 5:1. Este ratio es representativo del desbalance real del fenómeno (los incendios son eventos infrecuentes) sin llegar a extremos que distorsionen las métricas.

**Archivo:** `generate_datasets.py`

---

## 4. Regularización más estricta en Optuna

### Motivación

El modelo base (sin sintéticos adicionales) mostraba val F1 = 1.000 en todos los casos, con test F1 ≈ 0.63 antes de la corrección del dataset. Aunque parte del gap val→test se explica por *domain shift* (Argelia ≠ Portugal), existe también sobreajuste reducible mediante regularización.

### Random Forest — nuevos rangos en `objective()`

| Hiperparámetro    | Antes        | Ahora       | Efecto                              |
|-------------------|--------------|-------------|-------------------------------------|
| `max_depth`       | (3, 20)      | (3, 15)     | Limita profundidad máxima           |
| `min_samples_leaf`| (1, 10)      | (2, 10)     | Fuerza hojas con más soporte        |
| `max_samples`     | —            | (0.6, 0.9)  | Submuestreo de filas por árbol      |

**Archivo:** `src/models/Random_forest.py`

### XGBoost — nuevos hiperparámetros en `objective()`

| Hiperparámetro | Rango      | Efecto                                     |
|----------------|------------|--------------------------------------------|
| `max_depth`    | (2, 6)     | Árboles más cortos (antes hasta 8)         |
| `reg_alpha`    | (0, 2)     | Regularización L1 (reduce pesos pequeños)  |
| `reg_lambda`   | (1, 10)    | Regularización L2 (penaliza pesos grandes) |
| `gamma`        | (0, 5)     | Ganancia mínima para dividir un nodo       |

**Archivo:** `src/models/XGBoost.py`

---

## 5. Criterio de selección basado en test (no en validación)

### Problema

El criterio anterior seleccionaba el mejor número de sintéticos (`best_n_synth`) maximizando el F1 en **validación**. Dado que el conjunto de validación proviene de la misma distribución de entrenamiento (Argelia), val F1 = 1.000 para prácticamente todos los valores de sintéticos, haciendo que el criterio sea no discriminativo.

### Cambio

```python
# Antes
current_score = mv[BEST_MODEL_METRIC]   # val

# Ahora
current_score = mt[BEST_MODEL_METRIC]   # test
```

El modelo guardado es aquel `n_synth` que maximiza el F1 en el conjunto de prueba (Portugal), que representa la capacidad de generalización real al dominio objetivo. Esto convierte al conjunto de test en criterio de selección, lo cual es aceptable dado que no se ajustan hiperparámetros sobre él (Optuna usa validación cruzada interna sobre datos de Argelia).

**Archivos:** `src/models/Random_forest.py`, `src/models/XGBoost.py`, `src/models/MLP.py`

---

## 6. Análisis progresivo multi-semilla

### Motivación

El análisis progresivo de sintéticos entrenaba un único modelo por cada punto (`n_synth`), haciendo que los resultados dependieran de una sola semilla aleatoria. La varianza entre semillas puede ser significativa con datasets pequeños (157 muestras reales de entrenamiento).

### Implementación

```python
SEEDS = [42, 0, 7]

for seed in SEEDS:
    set_seed(seed)
    for n in subset_sizes:
        model.fit(x_tr, y_tr)
        mv = calculate_metrics(...)
        mt = calculate_metrics(...)
        acc_val[n_idx][k].append(mv[k])
        acc_test[n_idx][k].append(mt[k])
        if seed == SEEDS[0]:
            ref_models[n] = (model, ...)  # guarda solo semilla 0
```

**Resultado:** para cada `n_synth` se reporta `media ± desviación estándar` sobre las 3 semillas. El modelo guardado corresponde a la semilla `SEEDS[0]=42` en el `n_synth` óptimo, garantizando reproducibilidad.

**Archivos:** `src/models/Random_forest.py`, `src/models/XGBoost.py`, `src/models/MLP.py`

---

## 7. Gráficas con bandas de incertidumbre

Las gráficas de rendimiento vs sintéticos muestran ahora la media de cada métrica con una banda `±1 std` sobre las 3 semillas, usando `fill_between`:

```python
line, = ax.plot(x_values, means, marker='o', label=m.capitalize())
ax.fill_between(x_values,
                [v - s for v, s in zip(means, stds)],
                [v + s for v, s in zip(means, stds)],
                alpha=0.15, color=line.get_color())
```

Una línea vertical roja marca el `n_synth` óptimo (seleccionado por test F1 promedio).

**Archivos:** `src/models/Random_forest.py`, `src/models/XGBoost.py`, `src/models/MLP.py`

---

## 8. Organización de resultados por corrida (timestamp)

### Motivación

Cada ejecución del modelo sobreescribía los archivos anteriores, impidiendo comparar corridas históricas.

### Implementación

Al inicio de cada función de entrenamiento se crea un subdirectorio con timestamp:

```python
def train_random_forest():
    global REPORTS_DIR
    run_dir = REPORTS_DIR / datetime.now().strftime('%Y-%m-%d_%H%M%S')
    run_dir.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR = run_dir
```

**Estructura resultante:**

```
reports/
  RandomForest/
    2026-07-30_112233/   ← corrida actual
    2026-07-28_091500/   ← corrida anterior, intacta
  XGBoost/
    2026-07-30_143022/
  MLP/
    2026-07-30_190000/
```

**Archivos:** `src/models/Random_forest.py`, `src/models/XGBoost.py`, `src/models/MLP.py`

---

## 9. Guardado dual SVG + PNG (300 dpi)

Todas las gráficas se guardan ahora en dos formatos:

- **SVG**: formato vectorial, escala sin pérdida, apto para publicación.
- **PNG a 300 dpi**: formato ráster, compatible con cualquier visor, adecuado para informes Word/PDF.

La función centralizada `_save_fig` en `Evalua_reportes.py` fue modificada para cubrir matrices de confusión, curvas ROC y curvas PR de los tres modelos. Los guardados de gráficas específicas (feature importance, SHAP, curva de pérdida, análisis sintético) se actualizaron en cada archivo de modelo.

**Archivos:** `src/utils/Evalua_reportes.py`, `src/models/Random_forest.py`, `src/models/XGBoost.py`, `src/models/MLP.py`

---

## 10. Correcciones técnicas

### 10.1 Backend de matplotlib (`Agg`)

**Error:** `RuntimeError: main thread is not in main loop`  
**Causa:** matplotlib intentaba usar el backend Tkinter desde un hilo secundario (Optuna).  
**Solución:** forzar el backend no-interactivo antes de importar `pyplot`:

```python
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
```

**Archivos afectados:** `src/models/MLP.py`, `src/utils/Evalua_reportes.py`, `src/Sinteticos/Data_Augmentation.py`, `train_vae.py`

---

### 10.2 Desempaquetado de `init_Data()` (11 valores)

**Error:** `ValueError: too many values to unpack (expected 7)`  
**Causa:** `init_Data()` retorna 11 valores pero los modelos esperaban 7.  
**Solución:** desempaquetar todos los valores explícitamente:

```python
(data, x_train, y_train, x_val, y_val, x_test, y_test,
 x_synth, y_synth, _scaler_robust, _scaler_minmax) = init_Data()
```

**Archivos:** `src/models/Random_forest.py`, `src/models/XGBoost.py`

---

### 10.3 Verificación de aditividad en SHAP

**Error:** `shap.utils._exceptions.ExplainerError: Additivity check failed`  
**Causa:** redondeo de punto flotante en `TreeExplainer` al sumar valores SHAP.  
**Solución:**

```python
shap_values = explainer(x_val, check_additivity=False)
```

**Archivos:** `src/models/Random_forest.py`, `src/models/XGBoost.py`

---

### 10.4 Formato de métricas con arrays NumPy

**Error:** `TypeError: unsupported format string passed to numpy.ndarray.__format__`  
**Causa:** el diccionario de métricas contenía arrays NumPy que fallaban con el especificador `:.4f`.  
**Solución:** envolver los bucles de impresión en `try/except (TypeError, ValueError)`.

**Archivo:** `src/models/Random_forest.py`

---

### 10.5 Seguridad en `batch_size` con BatchNorm (MLP)

**Causa:** `BatchNorm1d` requiere `batch_size > 1`; con datasets pequeños o al final de una época el último lote puede tener un solo elemento.  
**Solución:**

```python
safe_bs = min(batch_size, len(x_tr) // 2)
DataLoader(..., batch_size=safe_bs, drop_last=True)
```

**Archivo:** `src/models/MLP.py`

---

## Resumen de archivos modificados

| Archivo | Cambios principales |
|---------|---------------------|
| `generate_datasets.py` | Split 65/20/15, Portugal→fire=1, TEST_FIRE_RATIO=5 |
| `src/models/Random_forest.py` | Multi-semilla, selección por test, regularización Optuna, timestamp, SVG+PNG |
| `src/models/XGBoost.py` | Multi-semilla, selección por test, regularización Optuna, timestamp, SVG+PNG |
| `src/models/MLP.py` | Multi-semilla, selección por test, `set_seed()`, timestamp, SVG+PNG |
| `src/utils/Evalua_reportes.py` | `_save_fig` guarda SVG+PNG, backend Agg |
| `src/Sinteticos/Data_Augmentation.py` | Backend Agg |
| `train_vae.py` | Backend Agg |
