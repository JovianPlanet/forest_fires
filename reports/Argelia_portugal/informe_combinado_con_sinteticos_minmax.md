# Informe de Rendimiento: Bases de Datos Combinadas (Argelia + Portugal)

Análisis generado a partir de los siguientes parámetros:
- **Base de datos:** Argelia + Portugal
- **Datos Sintéticos:** Si
- **Escalado:** MinMaxScaler
- **Características:** Todas

---

## Conclusión General: MLP Lidera en un Escenario de Rendimiento Modesto

Al combinar las bases de datos de Argelia y Portugal, se observa un rendimiento general modesto. **El modelo MLP emerge como el claro ganador**, superando significativamente a Random Forest y XGBoost. Sin embargo, su **Accuracy de 0.6816** indica que, aunque funcional, el modelo no alcanza la robustez vista en los experimentos exclusivos con la base de datos de Argelia.

Este resultado sugiere que el modelo lucha por encontrar patrones comunes que generalicen bien a través de las dos regiones geográficas, que probablemente tengan características de incendios muy diferentes. Los datos de Portugal, que individualmente resultaron en un rendimiento muy bajo, parecen estar "lastrando" la capacidad predictiva del modelo combinado.

Random Forest y XGBoost no logran adaptarse a esta heterogeneidad de datos, con un rendimiento apenas superior al azar.

---

## Análisis del Modelo: MLP (Multi-Layer Perceptron) - Ganador

### Análisis de Resultados (Test)
El MLP es el único modelo que ofrece un rendimiento aceptable. Alcanza un **Accuracy de 0.6816** y un **F1-Score de 0.7515**. Su **AUC de 0.7146** confirma una capacidad de discriminación moderada, pero muy superior a los otros modelos.

### Análisis de Matriz de Confusión
La matriz `[[76, 96], [25, 183]]` revela el comportamiento del modelo. Su principal fortaleza es la detección de incendios, logrando **183 Verdaderos Positivos**. Sin embargo, esto viene a costa de un número muy elevado de **Falsos Positivos (96)**, lo que significa que genera una cantidad considerable de falsas alarmas. Su punto más fuerte es el bajo número de **Falsos Negativos (25)**, indicando que rara vez omite un incendio real.

### Desglose por Clase (Test)
El modelo está claramente sesgado hacia la detección. Para la **clase 1 (incendio)**, tiene un **recall muy alto de 0.88**, pero una **precisión baja de 0.66**. Esto lo hace útil para asegurar la detección de la mayoría de los incendios, pero a un coste elevado de falsas alarmas.

### Métricas Completas (Test)
```text
Accuracy: 0.6816
F1: 0.7515
Auc: 0.7146
Precision: 0.6559
Recall: 0.8798

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

         0.0       0.75      0.44      0.56       172
         1.0       0.66      0.88      0.75       208

Matriz de confusión (TEST):
[[ 76  96]
 [ 25 183]]
```

---

## Análisis del Modelo: XGBoost

### Análisis de Resultados (Test)
El rendimiento de XGBoost es bajo, con un **Accuracy de 0.5789** y un **F1-Score de 0.6330**. Su rendimiento es ligeramente superior al de Random Forest, pero sigue siendo insuficiente.

### Análisis de Matriz de Confusión
La matriz `[[82, 90], [70, 138]]` muestra un modelo con un alto número de errores en ambas direcciones. Genera **90 Falsos Positivos** y **70 Falsos Negativos**.

### Desglose por Clase (Test)
Las métricas por clase son pobres y rondan el 0.60, lo que indica un modelo con poca capacidad de generalización.

### Métricas Completas (Test)
```text
Accuracy: 0.5789
F1: 0.6330
Auc: 0.5651
Precision: 0.6053
Recall: 0.6635

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.54      0.48      0.51       172
           1       0.61      0.66      0.63       208

Matriz de confusión (TEST):
[[ 82  90]
 [ 70 138]]
```

---

## Análisis del Modelo: Random Forest

### Análisis de Resultados (Test)
Random Forest es el modelo con el peor rendimiento, con un **Accuracy de 0.5263**, lo que lo sitúa al nivel del azar. Su **AUC de 0.5791** confirma su nula capacidad de clasificación.

### Análisis de Matriz de Confusión
La matriz `[[100, 72], [108, 100]]` muestra un comportamiento casi completamente aleatorio, con un número de aciertos muy similar al de errores.

### Desglose por Clase (Test)
Todas las métricas (precisión, recall, f1-score) para ambas clases se sitúan en torno a 0.5, lo que confirma que el modelo no tiene ninguna capacidad predictiva en este escenario.

### Métricas Completas (Test)
```text
Accuracy: 0.5263
F1: 0.5263
Auc: 0.5791
Precision: 0.5814
Recall: 0.4808

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.48      0.58      0.53       172
           1       0.58      0.48      0.53       208

Matriz de confusión (TEST):
[[100  72]
 [108 100]]
```
