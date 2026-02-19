# Informe de Rendimiento: Portugal con Datos Sintéticos

Análisis generado a partir de los siguientes parámetros:
- **Base de datos:** Portugal
- **Características:** Todas
- **Datos Sintéticos:** 8000 muestras (solo en conjunto de entrenamiento)
- **Nota sobre datos:** Los conjuntos de validación y test contienen únicamente datos reales.

---

## Análisis del Modelo: MLP (Multi-Layer Perceptron)

### Análisis de Resultados (Test)
El modelo MLP muestra un rendimiento bajo, cercano al azar. Con un **Accuracy de 0.5058** y un **F1-Score de 0.5115**, su capacidad de clasificación es muy limitada. El **AUC de 0.5136** confirma una pobre capacidad para distinguir entre clases.

### Análisis de Gráficas (Interpretación basada en Métricas)

**1. Análisis Concreto de la Matriz de Confusión (`mlp_confusion_matrix_test.png`)**
La matriz numérica `[[64, 59], [69, 67]]` muestra un alto número de errores. Los **Falsos Negativos** (69) y los **Falsos Positivos** (59) son muy elevados, indicando que el modelo se equivoca frecuentemente en ambas direcciones.

**2. Interpretación Esperada de la Curva de Pérdida (`mlp_loss_curve.png`)**
Dado el bajo rendimiento, **se esperaría que la gráfica muestre** problemas de aprendizaje, como curvas de pérdida que no convergen o una gran brecha entre la pérdida de entrenamiento y validación (sobreajuste).

**3. Interpretación de la Curva ROC a partir del AUC (`mlp_roc_curve_test.png`)**
El **AUC de 0.5136** es muy cercano a 0.5 (azar). Esto **implica que la curva ROC debería estar** muy pegada a la diagonal, demostrando una capacidad de discriminación casi nula.

**4. Interpretación de la Curva Precisión-Recall (`mlp_pr_curve_test.png`)**
El bajo F1-Score **sugiere que la curva probablemente se mantendrá** en valores bajos tanto de precisión como de recall, indicando un pobre desempeño general.

### Desglose por Clase (Test)
El rendimiento es pobre y muy similar para ambas clases, con métricas de precisión, recall y f1-score rondando el 0.50, lo que refuerza la idea de un comportamiento similar al azar.

### Métricas Completas
```text
--- TEST ---
Accuracy: 0.5058
F1: 0.5115
Auc: 0.5136
Precision: 0.5317
Recall: 0.4926
Specificity: 0.5203

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

         0.0       0.48      0.52      0.50       123
         1.0       0.53      0.49      0.51       136

Matriz de confusión (TEST):
[[64 59]
 [69 67]]
```

---

## Análisis del Modelo: Random Forest

### Análisis de Resultados (Test)
Este es el modelo con el peor rendimiento. Alcanza un **Accuracy de 0.4517** y un **F1-Score de 0.3302**. Su **AUC de 0.4945** (ligeramente por debajo de 0.5) sugiere que su desempeño es peor que el azar.

### Análisis de Matriz de Confusión
La matriz `[[82, 41], [101, 35]]` revela un problema masivo de **Falsos Negativos (101)**. El modelo falla en detectar la gran mayoría de los incendios reales.

### Desglose por Clase (Test)
El modelo está completamente sesgado. Para la **clase 1 (incendio)**, tiene un **recall catastrófico de 0.26**, fallando en detectar casi el 75% de los incendios. Para la **clase 0 (no incendio)**, el recall es más alto (0.67) pero a costa de una precisión muy baja (0.45).

### Métricas Completas
```text
--- TEST ---
Accuracy: 0.4517
F1: 0.3302
Auc: 0.4945
Precision: 0.4605
Recall: 0.2574
Specificity: 0.6667

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.45      0.67      0.54       123
           1       0.46      0.26      0.33       136

Matriz de confusión (TEST):
[[ 82  41]
 [101  35]]
```

---

## Análisis del Modelo: XGBoost

### Análisis de Resultados (Test)
El rendimiento de XGBoost es también muy bajo, con un **Accuracy de 0.4826** y un F1-Score de 0.4640. Al igual que los otros modelos, su performance es cercana al azar.

### Análisis de Matriz de Confusión
La matriz `[[67, 56], [78, 58]]` muestra un número muy elevado de errores, destacando los **78 Falsos Negativos**. El modelo falla en detectar una cantidad muy significativa de incendios.

### Desglose por Clase (Test)
El desglose muestra un rendimiento muy pobre en ambas clases. Para la **clase 1 (incendio)**, el **recall es de solo 0.43**, lo que significa que no detecta más de la mitad de los incendios reales.

### Métricas Completas
```text
--- TEST ---
Accuracy: 0.4826
F1: 0.4640
Auc: 0.4951
Precision: 0.5088
Recall: 0.4265
Specificity: 0.5447

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.46      0.54      0.50       123
           1       0.51      0.43      0.46       136

Matriz de confusión (TEST):
[[67 56]
 [78 58]]
```

---

## Conclusión Comparativa de Matrices de Confusión

- **MLP:** El modelo más "equilibrado" dentro del bajo rendimiento general, aunque con una cantidad similar y elevada de Falsos Positivos y Falsos Negativos.
- **Random Forest:** El peor modelo. Presenta una cantidad alarmante de Falsos Negenos, haciéndolo inútil para la detección de incendios.
- **XGBoost:** Rendimiento muy deficiente, con una fuerte tendencia a no detectar incendios reales (Falsos Negativos).

En general, ninguno de los modelos entrenados con esta configuración es aceptable para la base de datos de Portugal, ya que su rendimiento es cercano o incluso inferior al azar.
