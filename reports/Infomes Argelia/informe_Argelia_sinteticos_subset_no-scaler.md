# Informe de Rendimiento: Argelia con Subset, CON Sintéticos y SIN Scaler

Análisis generado a partir de los siguientes parámetros:
- **Base de datos:** Argelia
- **Características:** `rh`, `t`, `rain`, `ws` (subconjunto)
- **Datos Sintéticos:** 8000
- **Escalado:** No

---

## Conclusión General: Rendimiento Bajo por Falta de Features

Al igual que en otras ejecuciones con el subconjunto de características, esta configuración demuestra que **dicho subconjunto es insuficiente para un modelo de predicción robusto**. El rendimiento de todos los modelos es bajo. Dentro de este escenario, **XGBoost** vuelve a ser el modelo que mejor gestiona la escasez de información, aunque sus resultados están lejos de ser óptimos.

---

## Análisis del Modelo: XGBoost (El "mejor" de los tres)

### Análisis de Resultados (Test)
XGBoost es el modelo con el rendimiento más alto en esta configuración, alcanzando un **Accuracy de 0.7025** y un **F1-Score de 0.7143**.

### Análisis de Matriz de Confusión
La matriz `[[40, 13], [23, 45]]` muestra un número elevado de errores de ambos tipos. Tiene **23 Falsos Negativos** (incendios no detectados) y **13 Falsos Positivos** (falsas alarmas), lo que lo hace poco fiable.

### Desglose por Clase (Test)
Para la **clase 1 (incendio)**, el modelo muestra un modesto equilibrio entre **precisión (0.78)** y **recall (0.66)**. Es ligeramente mejor prediciendo correctamente cuando se arriesga, que encontrando todos los incendios.

### Métricas Completas (Test)
```text
Accuracy: 0.7025
F1: 0.7143
Auc: 0.7754
Precision: 0.7759
Recall: 0.6618

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.63      0.75      0.69        53
           1       0.78      0.66      0.71        68

Matriz de confusión (TEST):
[[40 13]
 [23 45]]
```

---

## Análisis del Modelo: MLP (Multi-Layer Perceptron)

### Análisis de Resultados (Test)
El rendimiento del MLP es bajo, con un **Accuracy de 0.6529** y un **F1-Score de 0.6769**. Se ve superado por XGBoost en todas las métricas principales.

### Análisis de Matriz de Confusión
La matriz `[[35, 18], [24, 44]]` muestra un alto número de errores, destacando los **24 Falsos Negativos** y **18 Falsos Positivos**. El modelo es propenso a equivocarse en ambas direcciones.

### Desglose por Clase (Test)
Para la **clase 1.0 (incendio)**, el modelo tiene un **recall bajo de 0.65**, fallando en detectar más de un tercio de los incendios. Su **precisión es de 0.71**.

### Métricas Completas (Test)
```text
Accuracy: 0.6529
F1: 0.6769
Auc: 0.7259
Precision: 0.7097
Recall: 0.6471

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

         0.0       0.59      0.66      0.62        53
         1.0       0.71      0.65      0.68        68

Matriz de confusión (TEST):
[[35 18]
 [24 44]]
```

---

## Análisis del Modelo: Random Forest

### Análisis de Resultados (Test)
Random Forest es el modelo con el peor rendimiento. Su **Accuracy es de 0.6198** y su **F1-Score de 0.5893** lo sitúan en último lugar.

### Análisis de Matriz de Confusión
La matriz `[[42, 11], [35, 33]]` revela la principal debilidad del modelo: un número muy elevado de **Falsos Negativos (35)**. Es el peor modelo para detectar incendios.

### Desglose por Clase (Test)
El **recall** para la **clase 1 (incendio)** es de apenas **0.49**. Esto significa que el modelo **no detecta más de la mitad de los incendios reales**, lo que lo hace inviable para esta tarea.

### Métricas Completas (Test)
```text
Accuracy: 0.6198
F1: 0.5893
Auc: 0.7346
Precision: 0.7500
Recall: 0.4853

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.55      0.79      0.65        53
           1       0.75      0.49      0.59        68

Matriz de confusión (TEST):
[[42 11]
 [35 33]]
```
