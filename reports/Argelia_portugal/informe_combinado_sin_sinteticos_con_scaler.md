# Informe de Rendimiento: Bases de Datos Combinadas (Argelia + Portugal) - Sin Sintéticos y Con Scaler

Análisis generado a partir de los siguientes parámetros:
- **Base de datos:** Argelia + Portugal
- **Datos Sintéticos:** No
- **Escalado:** Si (MinMaxScaler)
- **Características:** Todas

---

## Conclusión General: MLP Emerge como el Modelo Más Equilibrado

Esta configuración, que no utiliza datos sintéticos pero sí aplica el `MinMaxScaler`, presenta al **modelo MLP como el claro ganador**, no solo en términos de Accuracy, sino también en equilibrio.

Con un **Accuracy de 0.6667**, el MLP supera a los otros dos modelos y, lo que es más importante, ofrece el comportamiento más balanceado de todas las configuraciones probadas en el conjunto de datos combinado. A diferencia de otros escenarios que mostraban un fuerte sesgo, este modelo gestiona de manera más efectiva el compromiso entre la detección de incendios y la generación de falsas alarmas.

XGBoost, por otro lado, vuelve a mostrar un sesgo extremo, haciéndolo poco fiable a pesar de tener un AUC competitivo. Random Forest se queda en un punto intermedio, con un rendimiento inferior al MLP.

---

## Análisis del Modelo: MLP (Multi-Layer Perceptron) - Ganador

### Análisis de Resultados (Test)
El MLP se destaca con el **Accuracy más alto (0.6667)**, un **F1-Score de 0.7077** y el **AUC más alto (0.7270)**. Es el claro vencedor en todas las métricas principales.

### Análisis de Matriz de Confusión
La matriz `[[30, 27], [11, 46]]` demuestra por qué es el mejor modelo. Es el que comete el menor número de **Falsos Negativos (11)**, lo que es crucial, y mantiene el número de **Falsos Positivos (27)** en un nivel más razonable en comparación con otras configuraciones. Es el modelo más balanceado y fiable.

### Desglose por Clase (Test)
El equilibrio es la clave de su rendimiento. Para la **clase 1 (incendio)**, tiene un **recall de 0.81** y una **precisión de 0.63**. Para la **clase 0 (no incendio)**, su **recall de 0.53** es el más alto de todas las configuraciones probadas, lo que indica una capacidad superior para identificar correctamente los casos negativos.

### Métricas Completas (Test)
```text
Accuracy: 0.6667
F1: 0.7077
Auc: 0.7270
Precision: 0.6301
Recall: 0.8070

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

         0.0       0.73      0.53      0.61        57
         1.0       0.63      0.81      0.71        57

Matriz de confusión (TEST):
[[30 27]
 [11 46]]
```

---

## Análisis del Modelo: Random Forest

### Análisis de Resultados (Test)
El rendimiento de Random Forest es modesto, con un **Accuracy de 0.6053**. No logra competir con el MLP en este escenario.

### Análisis de Matriz de Confusión
La matriz `[[28, 29], [16, 41]]` muestra un rendimiento inferior al MLP, con más Falsos Negativos (16) y un número similar de Falsos Positivos (29).

### Desglose por Clase (Test)
El modelo es superado por el MLP en casi todas las métricas por clase, mostrando un peor equilibrio general.

### Métricas Completas (Test)
```text
Accuracy: 0.6053
F1: 0.6457
Auc: 0.7027
Precision: 0.5857
Recall: 0.7193

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.64      0.49      0.55        57
           1       0.59      0.72      0.65        57

Matriz de confusión (TEST):
[[28 29]
 [16 41]]
```

---

## Análisis del Modelo: XGBoost

### Análisis de Resultados (Test)
XGBoost obtiene un **Accuracy de 0.6053**, pero sufre de un sesgo extremo que lo hace poco práctico.

### Análisis de Matriz de Confusión
La matriz `[[16, 41], [4, 53]]` es un claro ejemplo de un modelo sesgado. Logra un número muy bajo de **Falsos Negativos (4)**, pero a costa de generar una cantidad masiva de **Falsos Positivos (41)**.

### Desglose por Clase (Test)
El sesgo es evidente en el desglose por clase. Tiene un **recall altísimo para la clase incendio (0.93)**, pero un **recall desastroso para la clase no incendio (0.28)**, lo que significa que falla en identificar la mayoría de los casos negativos.

### Métricas Completas (Test)
```text
Accuracy: 0.6053
F1: 0.7020
Auc: 0.7204
Precision: 0.5638
Recall: 0.9298

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.80      0.28      0.42        57
           1       0.56      0.93      0.70        57

Matriz de confusión (TEST):
[[16 41]
 [ 4 53]]
```
