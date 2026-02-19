# Informe de Rendimiento: Argelia con Subset de Features

Análisis generado a partir de los siguientes parámetros:
- **Base de datos:** Argelia
- **Características:** `rh`, `t`, `rain`, `ws` (subconjunto)
- **Datos Sintéticos:** 8000
- **Escalado:** MinMaxScaler

---

## Conclusión General: Rendimiento Insuficiente por Falta de Features

Esta configuración, que utiliza solo 4 de las características disponibles, demuestra que **las features excluidas son vitales para un buen rendimiento**. Todos los modelos sufren una caída drástica en su capacidad predictiva. Los resultados no son lo suficientemente fiables para una aplicación práctica. Dentro de este escenario, **XGBoost** es el que mejor logra gestionar la falta de información.

---

## Análisis del Modelo: XGBoost (El "mejor" de los tres)

### Análisis de Resultados (Test)
Aunque muy inferior a las ejecuciones con todas las características, XGBoost es el modelo con el rendimiento más alto en este escenario. Obtiene un **Accuracy de 0.6612** y un **F1-Score de 0.7007**.

### Análisis de Matriz de Confusión
La matriz `[[32, 21], [20, 48]]` revela un comportamiento interesante: es el único modelo que detecta más incendios de los que omite (48 TP vs 20 FN). Sin embargo, lo hace a costa de generar un **número muy elevado de Falsos Positivos (21)**, es decir, de falsas alarmas.

### Desglose por Clase (Test)
Es el único modelo que mantiene un equilibrio entre **precisión (0.70)** y **recall (0.71)** para la **clase 1 (incendio)**, aunque ambos valores son modestos.

### Métricas Completas (Test)
```text
Accuracy: 0.6612
F1: 0.7007
Auc: 0.7181
Precision: 0.6957
Recall: 0.7059

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.62      0.60      0.61        53
           1       0.70      0.71      0.70        68

Matriz de confusión (TEST):
[[32 21]
 [20 48]]
```

---

## Análisis del Modelo: MLP (Multi-Layer Perceptron)

### Análisis de Resultados (Test)
El rendimiento del MLP cae notablemente, con un **Accuracy de 0.6529** y un **F1-Score de 0.6379**. Se ve claramente afectado por la falta de información.

### Análisis de Matriz de Confusión
La matriz `[[42, 11], [31, 37]]` muestra que el modelo se vuelve muy propenso a los **Falsos Negativos (31)**. Omite una gran cantidad de incendios reales.

### Desglose por Clase (Test)
El **recall** para la **clase 1.0 (incendio)** se desploma a **0.54**. Esto significa que el modelo solo es capaz de encontrar poco más de la mitad de los incendios que ocurren.

### Métricas Completas (Test)
```text
Accuracy: 0.6529
F1: 0.6379
Auc: 0.7522
Precision: 0.7708
Recall: 0.5441

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

         0.0       0.58      0.79      0.67        53
         1.0       0.77      0.54      0.64        68

Matriz de confusión (TEST):
[[42 11]
 [31 37]]
```

---

## Análisis del Modelo: Random Forest

### Análisis de Resultados (Test)
Random Forest es el modelo con el peor rendimiento en esta configuración. Su **Accuracy (0.5868)** y **F1-Score (0.5370)** son muy bajos.

### Análisis de Matriz de Confusión
La matriz `[[42, 11], [39, 29]]` muestra que es el modelo que más **Falsos Negativos (39)** genera. Es el menos fiable para detectar incendios.

### Desglose por Clase (Test)
Su **recall** para la **clase 1 (incendio)** es de solo **0.43**, el más bajo de todos. Falla en detectar casi el 60% de los incendios, lo que lo hace inviable.

### Métricas Completas (Test)
```text
Accuracy: 0.5868
F1: 0.5370
Auc: 0.7096
Precision: 0.7250
Recall: 0.4265

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.52      0.79      0.63        53
           1       0.72      0.43      0.54        68

Matriz de confusión (TEST):
[[42 11]
 [39 29]]
```
