# Informe de Rendimiento: Portugal CON Datos Sintéticos y CON MinMaxScaler

Análisis generado a partir de los siguientes parámetros:
- **Base de datos:** Portugal
- **Características:** Todas
- **Datos Sintéticos:** Si
- **Escalado:** MinMaxScaler

---

## Conclusión General: Configuración de Bajo Rendimiento

Esta configuración ha resultado ser **ineficaz**, generando un rendimiento extremadamente bajo en todos los modelos, similar o incluso inferior al azar. El uso de datos sintéticos y el escalado con `MinMaxScaler` no han aportado ninguna mejora. Ninguno de los modelos es funcional con estos parámetros.

---

## Análisis del Modelo: MLP (Multi-Layer Perceptron)

### Análisis de Resultados (Test)
El modelo MLP obtiene un rendimiento muy pobre. Su **Accuracy (0.5328)** y **F1-Score (0.5600)** están apenas por encima del 0.5, indicando un comportamiento casi aleatorio. El **AUC de 0.5437** confirma su nula capacidad para discriminar entre clases.

### Análisis de Matriz de Confusión
La matriz `[[61, 62], [59, 77]]` muestra un número de errores casi igual al de aciertos. Con **62 Falsos Positivos** y **59 Falsos Negativos**, el modelo es completamente inestable y sus predicciones no son de fiar.

### Desglose por Clase (Test)
El desglose no muestra ningún punto fuerte. Para la **clase 1.0 (incendio)**, la **precisión es de solo 0.55**, lo que significa que casi la mitad de sus alarmas de incendio son falsas. El **recall de 0.57** es igualmente mediocre.

### Métricas Completas (Test)
```text
Accuracy: 0.5328
F1: 0.5600
Auc: 0.5437
Precision: 0.5540
Recall: 0.5662

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

         0.0       0.51      0.50      0.50       123
         1.0       0.55      0.57      0.56       136

Matriz de confusión (TEST):
[[61 62]
 [59 77]]
```

---

## Análisis del Modelo: Random Forest

### Análisis de Resultados (Test)
Random Forest presenta un rendimiento alarmantemente bajo, con un **Accuracy de 0.4826** (equivalente a lanzar una moneda) y un **AUC de 0.5115**. Su F1-Score es de 0.3232.

### Análisis de Matriz de Confusión
La matriz `[[93, 30], [104, 32]]` revela un comportamiento anómalo. El modelo acierta muchos casos de no incendio (93) pero a costa de fallar en la mayoría de los incendios, con **104 Falsos Negativos**.

### Desglose por Clase (Test)
El modelo está completamente roto. Para la **clase 1 (incendio)**, tiene un **recall de solo 0.24**, fallando en identificar correctamente la gran mayoría de los casos positivos.

### Métricas Completas (Test)
```text
Accuracy: 0.4826
F1: 0.3232
Auc: 0.5115
Precision: 0.5161
Recall: 0.2353

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.47      0.76      0.58       123
           1       0.52      0.24      0.32       136

Matriz de confusión (TEST):
[[ 93  30]
 [104  32]]
```

---

## Análisis del Modelo: XGBoost

### Análisis de Resultados (Test)
XGBoost tiene un **Accuracy de 0.5212**, lo que significa que su rendimiento es prácticamente azaroso. Su **AUC de 0.5334** confirma su total incapacidad de clasificación.

### Análisis de Matriz de Confusión
La matriz `[[67, 56], [68, 68]]` es un claro indicador de un modelo inservible. Falla en la gran mayoría de los casos, con un número de aciertos (67+68=135) casi igual al de errores (56+68=124).

### Desglose por Clase (Test)
El rendimiento por clase es desastroso. Para la **clase 1 (incendio)**, el **recall es de apenas 0.50**, lo que significa que es incapaz de identificar correctamente la mitad de los incendios.

### Métricas Completas (Test)
```text
Accuracy: 0.5212
F1: 0.5231
Auc: 0.5334
Precision: 0.5484
Recall: 0.5000

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.50      0.54      0.52       123
           1       0.55      0.50      0.52       136

Matriz de confusión (TEST):
[[67 56]
 [68 68]]
```
