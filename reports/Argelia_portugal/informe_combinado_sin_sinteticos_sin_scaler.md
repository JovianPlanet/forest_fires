# Informe de Rendimiento: Bases de Datos Combinadas (Argelia + Portugal) - Sin Sintéticos y Sin Escalar

Análisis generado a partir de los siguientes parámetros:
- **Base de datos:** Argelia + Portugal
- **Datos Sintéticos:** No
- **Escalado:** No
- **Características:** Todas

---

## Conclusión General: Random Forest Lidera en un Escenario de Rendimiento Modesto y Sesgado

En esta configuración, sin el uso de datos sintéticos ni escalado, **Random Forest se posiciona como el modelo con el mejor rendimiento**, alcanzando un **Accuracy de 0.6404**. Sin embargo, el rendimiento de todos los modelos sigue siendo modesto y revela un problema común: un fuerte sesgo hacia la predicción de incendios.

Todos los modelos exhiben un **recall muy alto para la clase "incendio"** a costa de un **recall muy bajo para la clase "no incendio"**. Esto se traduce en un número elevado de **Falsos Positivos**, lo que significa que, aunque los modelos son buenos para no omitir incendios reales, generan una gran cantidad de falsas alarmas. Este comportamiento sugiere que la heterogeneidad de los datos entre Argelia y Portugal sigue siendo un desafío importante para la generalización.

---

## Análisis del Modelo: Random Forest (Ganador)

### Análisis de Resultados (Test)
Random Forest es el modelo más equilibrado dentro de esta configuración. Obtiene el **Accuracy más alto (0.6404)**, un **F1-Score de 0.6963** y el segundo mejor **AUC (0.7605)**.

### Análisis de Matriz de Confusión
La matriz `[[26, 31], [10, 47]]` muestra un comportamiento más balanceado que los otros modelos. Aunque todavía genera un número considerable de **Falsos Positivos (31)**, es el que menos lo hace. Su número de **Falsos Negativos (10)** es bajo, confirmando su buena capacidad de detección.

### Desglose por Clase (Test)
Es el modelo que mejor equilibra el rendimiento entre clases. Para la **clase 0 (no incendio)**, tiene el **recall más alto (0.46)**, y para la **clase 1 (incendio)**, mantiene un **recall fuerte de 0.82**.

### Métricas Completas (Test)
```text
Accuracy: 0.6404
F1: 0.6963
Auc: 0.7605
Precision: 0.6026
Recall: 0.8246

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.72      0.46      0.56        57
           1       0.60      0.82      0.70        57

Matriz de confusión (TEST):
[[26 31]
 [10 47]]
```

---

## Análisis del Modelo: MLP (Multi-Layer Perceptron)

### Análisis de Resultados (Test)
El MLP obtiene un **Accuracy de 0.6053**, ligeramente inferior al de Random Forest. Su principal problema es un sesgo extremo hacia la predicción de incendios.

### Análisis de Matriz de Confusión
La matriz `[[16, 41], [4, 53]]` es muy reveladora. El modelo tiene un número bajísimo de **Falsos Negativos (4)**, lo que significa que casi nunca omite un incendio real. Sin embargo, esto lo logra a costa de un número masivo de **Falsos Positivos (41)**.

### Desglose por Clase (Test)
El sesgo es evidente en el desglose por clase. Para la **clase 1 (incendio)**, el **recall es altísimo (0.93)**, pero para la **clase 0 (no incendio)**, el **recall es de solo 0.28**, lo que lo hace ineficaz para identificar correctamente los casos negativos.

### Métricas Completas (Test)
```text
Accuracy: 0.6053
F1: 0.7020
Auc: 0.6993
Precision: 0.5638
Recall: 0.9298

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

         0.0       0.80      0.28      0.42        57
         1.0       0.56      0.93      0.70        57

Matriz de confusión (TEST):
[[16 41]
 [ 4 53]]
```

---

## Análisis del Modelo: XGBoost

### Análisis de Resultados (Test)
XGBoost obtiene el **Accuracy más bajo (0.5965)**, pero el **AUC más alto (0.7918)**, lo que sugiere que tiene potencial de discriminación si se ajustara el umbral de decisión. Sin embargo, con el umbral por defecto, sufre del mismo sesgo que el MLP.

### Análisis de Matriz de Confusión
La matriz `[[15, 42], [4, 53]]` es casi idéntica a la del MLP. Un número muy bajo de **Falsos Negativos (4)** y un número muy alto de **Falsos Positivos (42)**.

### Desglose por Clase (Test)
El comportamiento es el mismo que el del MLP: un **recall altísimo para la clase incendio (0.93)** y un **recall muy bajo para la clase no incendio (0.26)**.

### Métricas Completas (Test)
```text
Accuracy: 0.5965
F1: 0.6974
Auc: 0.7918
Precision: 0.5579
Recall: 0.9298

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.79      0.26      0.39        57
           1       0.56      0.93      0.70        57

Matriz de confusión (TEST):
[[15 42]
 [ 4 53]]
```
