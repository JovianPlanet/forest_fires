# Informe de Rendimiento: Bases de Datos Combinadas (Argelia + Portugal) - Con Sintéticos y Sin Escalar

Análisis generado a partir de los siguientes parámetros:
- **Base de datos:** Argelia + Portugal
- **Datos Sintéticos:** Si
- **Escalado:** No
- **Características:** Todas

---

## Conclusión General: MLP se Consolida como la Mejor Opción para Datos Combinados

En esta configuración, que utiliza datos sintéticos pero no aplica escalado, **el modelo MLP se consolida como la única opción viable**, alcanzando un **Accuracy de 0.6868**. Este resultado es muy similar al obtenido en la configuración con escalador, lo que sugiere que para el MLP, el uso de `MinMaxScaler` no es un factor determinante cuando se trabaja con datos sintéticos en este conjunto de datos combinado.

Random Forest y XGBoost continúan mostrando un rendimiento muy bajo, con métricas que apenas superan el 55%, lo que los descarta como modelos fiables en este escenario. El MLP, aunque con un rendimiento modesto, demuestra una vez más ser el más robusto y capaz de manejar la heterogeneidad de los datos de Argelia y Portugal.

Este modelo es notablemente más equilibrado que la versión sin datos sintéticos, logrando reducir la cantidad de falsas alarmas.

---

## Análisis del Modelo: MLP (Multi-Layer Perceptron) - Ganador

### Análisis de Resultados (Test)
El MLP obtiene el mejor rendimiento con un **Accuracy de 0.6868**, un **F1-Score de 0.7314** y un **AUC de 0.6923**. Estas métricas, aunque modestas, son significativamente superiores a las de los otros dos modelos.

### Análisis de Matriz de Confusión
La matriz `[[99, 73], [46, 162]]` muestra un modelo más equilibrado en comparación con las versiones sin datos sintéticos. Logra un buen número de **Verdaderos Positivos (162)**, y aunque el número de **Falsos Positivos (73)** sigue siendo alto, es una mejora respecto a otras configuraciones. El número de **Falsos Negativos (46)** es aceptable.

### Desglose por Clase (Test)
El modelo presenta un equilibrio razonable. Para la **clase 1 (incendio)**, tiene un **recall de 0.78** y una **precisión de 0.69**. Para la **clase 0 (no incendio)**, el **recall es de 0.58**, lo que indica una capacidad moderada para identificar correctamente los casos negativos.

### Métricas Completas (Test)
```text
Accuracy: 0.6868
F1: 0.7314
Auc: 0.6923
Precision: 0.6894
Recall: 0.7788

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

         0.0       0.68      0.58      0.62       172
         1.0       0.69      0.78      0.73       208

Matriz de confusión (TEST):
[[ 99  73]
 [ 46 162]]
```

---

## Análisis del Modelo: XGBoost

### Análisis de Resultados (Test)
El rendimiento de XGBoost es muy bajo, con un **Accuracy de 0.5605** y un **AUC de 0.5036**, lo que indica que su capacidad de discriminación es prácticamente nula.

### Análisis de Matriz de Confusión
La matriz `[[79, 93], [74, 134]]` muestra un comportamiento casi aleatorio, con un número de errores muy elevado en ambas direcciones.

### Desglose por Clase (Test)
Las métricas por clase son muy pobres, rondando el 0.5-0.6, lo que confirma la incapacidad del modelo para aprender patrones útiles.

### Métricas Completas (Test)
```text
Accuracy: 0.5605
F1: 0.6161
Auc: 0.5036
Precision: 0.5903
Recall: 0.6442

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.52      0.46      0.49       172
           1       0.59      0.64      0.62       208

Matriz de confusión (TEST):
[[ 79  93]
 [ 74 134]]
```

---

## Análisis del Modelo: Random Forest

### Análisis de Resultados (Test)
Random Forest tiene el segundo peor rendimiento, con un **Accuracy de 0.5526**. Al igual que XGBoost, su rendimiento es cercano al azar.

### Análisis de Matriz de Confusión
La matriz `[[81, 91], [79, 129]]` también refleja un comportamiento muy pobre, con un alto número de errores.

### Desglose por Clase (Test)
Las métricas por clase son consistentemente bajas, confirmando que el modelo no es funcional en este escenario.

### Métricas Completas (Test)
```text
Accuracy: 0.5526
F1: 0.6028
Auc: 0.5499
Precision: 0.5864
Recall: 0.6202

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.51      0.47      0.49       172
           1       0.59      0.62      0.60       208

Matriz de confusión (TEST):
[[ 81  91]
 [ 79 129]]
```
