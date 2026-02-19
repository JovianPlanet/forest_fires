# Informe de Rendimiento: Portugal SIN Sintéticos y CON MinMaxScaler

Análisis generado a partir de los siguientes parámetros:
- **Base de datos:** Portugal
- **Características:** Todas
- **Datos Sintéticos:** No
- **Escalado:** MinMaxScaler

---

## Conclusión General: Configuración de Bajo Rendimiento

Esta configuración ha resultado ser **ineficaz**, generando un rendimiento extremadamente bajo en todos los modelos, similar o incluso inferior al azar. La eliminación de los datos sintéticos y el uso de `MinMaxScaler` no han aportado ninguna mejora; de hecho, el rendimiento parece haber empeorado en comparación con la configuración anterior. Ninguno de los modelos es funcional con estos parámetros.

---

## Análisis del Modelo: MLP (Multi-Layer Perceptron)

### Análisis de Resultados (Test)
El modelo MLP obtiene un rendimiento muy pobre. Su **Accuracy (0.5256)** y **F1-Score (0.5647)** están apenas por encima del 0.5, indicando un comportamiento casi aleatorio. El **AUC de 0.5273** confirma su nula capacidad para discriminar entre clases.

### Análisis de Matriz de Confusión
La matriz `[[17, 23], [14, 24]]` muestra un número de errores casi igual al de aciertos. Con **23 Falsos Positivos** y **14 Falsos Negativos**, el modelo es completamente inestable y sus predicciones no son de fiar.

### Desglose por Clase (Test)
El desglose no muestra ningún punto fuerte. Para la **clase 1.0 (incendio)**, la **precisión es de solo 0.51**, lo que significa que casi la mitad de sus alarmas de incendio son falsas. El **recall de 0.63** es igualmente mediocre.

### Métricas Completas (Test)
```text
Accuracy: 0.5256
F1: 0.5647
Auc: 0.5273
Precision: 0.5106
Recall: 0.6316

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

         0.0       0.55      0.42      0.48        40
         1.0       0.51      0.63      0.56        38

Matriz de confusión (TEST):
[[17 23]
 [14 24]]
```

---

## Análisis del Modelo: Random Forest

### Análisis de Resultados (Test)
Random Forest presenta un rendimiento alarmantemente bajo, con un **Accuracy de 0.5000** (equivalente a lanzar una moneda) y un **AUC de 0.5082**. Aunque su F1-Score es de 0.6061, esto se debe a un sesgo extremo.

### Análisis de Matriz de Confusión
La matriz `[[9, 31], [8, 30]]` revela un comportamiento anómalo. El modelo acierta muy pocos casos de no incendio (solo 9) y genera una cantidad masiva de **Falsos Positivos (31)**. Su comportamiento es errático y disfuncional.

### Desglose por Clase (Test)
El modelo está completamente roto. Para la **clase 0 (no incendio)**, tiene un **recall de solo 0.23**, fallando en identificar correctamente la gran mayoría de los casos negativos. Para la **clase 1 (incendio)**, el recall es más alto (0.79) pero a costa de una precisión terrible de 0.49.

### Métricas Completas (Test)
```text
Accuracy: 0.5000
F1: 0.6061
Auc: 0.5082
Precision: 0.4918
Recall: 0.7895

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.53      0.23      0.32        40
           1       0.49      0.79      0.61        38

Matriz de confusión (TEST):
[[ 9 31]
 [ 8 30]]
```

---

## Análisis del Modelo: XGBoost

### Análisis de Resultados (Test)
XGBoost es el modelo con el peor **Accuracy (0.4872)**, lo que significa que su rendimiento es inferior al azar. Su **AUC de 0.5069** confirma su total incapacidad de clasificación.

### Análisis de Matriz de Confusión
La matriz `[[6, 34], [6, 32]]` es un claro indicador de un modelo inservible. Falla en la gran mayoría de los casos, con un número de aciertos (6+32=38) casi igual al de errores (34+6=40). El número de **Falsos Positivos (34)** es desorbitado.

### Desglose por Clase (Test)
El rendimiento por clase es desastroso. Para la **clase 0 (no incendio)**, el **recall es de apenas 0.15**, lo que significa que es incapaz de identificar correctamente los casos negativos. El modelo está completamente sesgado a predecir "incendio", y lo hace mal.

### Métricas Completas (Test)
```text
Accuracy: 0.4872
F1: 0.6154
Auc: 0.5069
Precision: 0.4848
Recall: 0.8421

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.50      0.15      0.23        40
           1       0.48      0.84      0.62        38

Matriz de confusión (TEST):
[[ 6 34]
 [ 6 32]]
```