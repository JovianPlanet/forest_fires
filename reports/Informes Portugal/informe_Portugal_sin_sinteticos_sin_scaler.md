# Informe de Rendimiento: Portugal SIN Datos Sintéticos y SIN Escalar

Análisis generado a partir de los siguientes parámetros:
- **Base de datos:** Portugal
- **Características:** Todas
- **Datos Sintéticos:** No
- **Escalado:** No

---

## Conclusión General: Configuración de Bajo Rendimiento

Esta configuración ha resultado ser **ineficaz**, generando un rendimiento extremadamente bajo en todos los modelos, similar o incluso inferior al azar. La eliminación de los datos sintéticos y la no utilización de un escalador no han aportado ninguna mejora. Ninguno de los modelos es funcional con estos parámetros.

---

## Análisis del Modelo: MLP (Multi-Layer Perceptron)

### Análisis de Resultados (Test)
El modelo MLP obtiene un rendimiento muy pobre. Su **Accuracy (0.4872)** y **F1-Score (0.6000)** están apenas por encima del 0.5, indicando un comportamiento casi aleatorio. El **AUC de 0.5128** confirma su nula capacidad para discriminar entre clases.

### Análisis de Matriz de Confusión
La matriz `[[8, 32], [8, 30]]` muestra un número de errores casi igual al de aciertos. Con **32 Falsos Positivos** y **8 Falsos Negativos**, el modelo es completamente inestable y sus predicciones no son de fiar.

### Desglose por Clase (Test)
El desglose no muestra ningún punto fuerte. Para la **clase 1.0 (incendio)**, la **precisión es de solo 0.48**, lo que significa que más de la mitad de sus alarmas de incendio son falsas. El **recall de 0.79** es igualmente mediocre.

### Métricas Completas (Test)
```text
Accuracy: 0.4872
F1: 0.6000
Auc: 0.5128
Precision: 0.4839
Recall: 0.7895

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

         0.0       0.50      0.20      0.29        40
         1.0       0.48      0.79      0.60        38

Matriz de confusión (TEST):
[[ 8 32]
 [ 8 30]]
```

---

## Análisis del Modelo: Random Forest

### Análisis de Resultados (Test)
Random Forest presenta el "mejor" rendimiento de los tres, aunque sigue siendo muy bajo, con un **Accuracy de 0.5513** y un **AUC de 0.5444**. Su F1-Score es de 0.5882.

### Análisis de Matriz de Confusión
La matriz `[[18, 22], [13, 25]]` revela un comportamiento anómalo. El modelo genera una cantidad masiva de **Falsos Positivos (22)**.

### Desglose por Clase (Test)
Para la **clase 1 (incendio)**, el recall es de 0.66 a costa de una precisión de 0.53.

### Métricas Completas (Test)
```text
Accuracy: 0.5513
F1: 0.5882
Auc: 0.5444
Precision: 0.5319
Recall: 0.6579

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.58      0.45      0.51        40
           1       0.53      0.66      0.59        38

Matriz de confusión (TEST):
[[18 22]
 [13 25]]
```

---

## Análisis del Modelo: XGBoost

### Análisis de Resultados (Test)
XGBoost tiene un **Accuracy de 0.5256**, lo que significa que su rendimiento es prácticamente azaroso. Su **AUC de 0.5293** confirma su total incapacidad de clasificación.

### Análisis de Matriz de Confusión
La matriz `[[10, 30], [7, 31]]` es un claro indicador de un modelo inservible. Falla en la gran mayoría de los casos, con un número de aciertos (10+31=41) casi igual al de errores (30+7=37). El número de **Falsos Positivos (30)** es desorbitado.

### Desglose por Clase (Test)
El rendimiento por clase es desastroso. Para la **clase 0 (no incendio)**, el **recall es de apenas 0.25**, lo que significa que es incapaz de identificar correctamente los casos negativos. El modelo está completamente sesgado a predecir "incendio", y lo hace mal.

### Métricas Completas (Test)
```text
Accuracy: 0.5256
F1: 0.6263
Auc: 0.5293
Precision: 0.5082
Recall: 0.8158

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.59      0.25      0.35        40
           1       0.51      0.82      0.63        38

Matriz de confusión (TEST):
[[10 30]
 [ 7 31]]
```
