# Informe de Rendimiento: Argelia con Datos Sintéticos

Análisis generado a partir de los siguientes parámetros:
- **Base de datos:** Argelia
- **Características:** Todas
- **Datos Sintéticos:** 8000 muestras (solo en conjunto de entrenamiento)
- **Nota sobre datos:** Los conjuntos de validación y test contienen únicamente datos reales.

---

## Análisis del Modelo: MLP (Multi-Layer Perceptron)

### Análisis de Resultados (Test)
El modelo MLP presenta el rendimiento general más equilibrado y alto. Con un **Accuracy de 0.8264** y un **F1-Score de 0.8397**, demuestra una buena capacidad de clasificación. Su **AUC de 0.8951** es el más alto, indicando una excelente capacidad para distinguir entre clases.

### Análisis de Gráficas (Interpretación basada en Métricas)

**1. Análisis Concreto de la Matriz de Confusión (`mlp_confusion_matrix_test.png`)**
La matriz numérica `[[45, 8], [13, 55]]` permite un análisis directo. Muestra que el modelo es bastante equilibrado. Su principal debilidad son los 13 **Falsos Negativos** (incendios reales no detectados). El número de **Falsos Positivos** (falsas alarmas) es más bajo (8), lo cual es positivo.

**2. Interpretación Esperada de la Curva de Pérdida (`mlp_loss_curve.png`)**
Esta gráfica es vital para el diagnóstico del entrenamiento. Dado el buen resultado del modelo en test, **se esperaría que la gráfica muestre** un descenso suave y convergente en las curvas de pérdida de entrenamiento y validación, indicando un aprendizaje correcto y sin sobreajuste severo.

**3. Interpretación de la Curva ROC a partir del AUC (`mlp_roc_curve_test.png`)**
El valor numérico del **AUC es 0.8951**, un resultado excelente. Este número **implica que la curva en la gráfica debería estar** muy pegada a la esquina superior izquierda, lo que demuestra una alta capacidad para discriminar entre clases con diferentes umbrales de decisión.

**4. Interpretación de la Curva Precisión-Recall (`mlp_pr_curve_test.png`)**
El F1-Score (casi 0.84) es una métrica que resume el equilibrio Precisión-Recall. Este buen resultado **sugiere que la curva en la gráfica probablemente mantiene** un alto nivel de precisión a medida que el recall aumenta, lo que es característico de un modelo robusto.

### Desglose por Clase (Test)
El modelo muestra un comportamiento diferenciado. Para la **clase 1.0 (incendio)**, tiene una alta **precisión (0.87)**, lo que significa que sus predicciones positivas son fiables. Sin embargo, su **recall (0.81)** indica que omite casi un 19% de los incendios reales. Para la **clase 0.0 (no incendio)**, la situación se invierte: tiene un **recall muy alto (0.85)**, siendo muy bueno para identificar correctamente los casos negativos, pero una **precisión más baja (0.78)**.

### Métricas Completas
```text
--- TEST ---
Accuracy: 0.8264
F1: 0.8397
Auc: 0.8951
Precision: 0.8730
Recall: 0.8088
Specificity: 0.8491

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

         0.0       0.78      0.85      0.81        53
         1.0       0.87      0.81      0.84        68

Matriz de confusión (TEST):
[[45  8]
 [13 55]]
```

---

## Análisis del Modelo: Random Forest

### Análisis de Resultados (Test)
Alcanza un **Accuracy de 0.8099** y un **F1-Score de 0.8160**. Su **AUC de 0.8633** es bueno. Su principal característica, revelada por la matriz de confusión, es que es un modelo "cauteloso".

### Análisis de Matriz de Confusión
La matriz `[[47, 6], [17, 51]]` muestra que es el **mejor modelo para evitar falsas alarmas**, con solo 6 Falsos Positivos. Sin embargo, lo consigue a costa de tener un número más alto de Falsos Negativos (17), lo que significa que omite más incendios reales que el MLP.

### Desglose por Clase (Test)
Este modelo acentúa su perfil "conservador". Para la **clase 1 (incendio)**, logra la **precisión más alta de todos los modelos (0.89)**, haciendo que sus alarmas de incendio sean extremadamente fiables. No obstante, esto es a costa de un **recall más bajo (0.75)**, lo que confirma que prefiere omitir un incendio antes que dar una falsa alarma. Su rendimiento en la **clase 0 (no incendio)** es excelente, con un **recall del 0.89**.

### Métricas Completas
```text
--- TEST ---
Accuracy: 0.8099
F1: 0.8160
Auc: 0.8633
Precision: 0.8947
Recall: 0.7500
Specificity: 0.8868

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.73      0.89      0.80        53
           1       0.89      0.75      0.82        68

Matriz de confusión (TEST):
[[47  6]
 [17 51]]
```

---

## Análisis del Modelo: XGBoost

### Análisis de Resultados (Test)
Es el modelo con el rendimiento más bajo, con un **Accuracy de 0.7107**. Aunque su AUC es respetable (0.8350), su utilidad práctica es cuestionable debido a su principal debilidad.

### Análisis de Matriz de Confusión
La matriz `[[46, 7], [28, 40]]` revela un problema severo: un total de **28 Falsos Negativos**. Esto significa que falla en detectar una porción muy grande de los incendios reales, lo que lo hace poco fiable para una aplicación crítica de detección.

### Desglose por Clase (Test)
El desglose por clase confirma la debilidad del modelo. Para la **clase 1 (incendio)**, el **recall es muy bajo (0.59)**, lo que significa que falla en detectar más del 40% de los incendios reales. Aunque su precisión para esta clase es alta (0.85), es un resultado engañoso, ya que se basa en las pocas veces que se atreve a predecir un incendio. Para la **clase 0 (no incendio)**, su recall es alto (0.87), indicando que su fortaleza reside en identificar correctamente los casos negativos.

### Métricas Completas
```text
--- TEST ---
Accuracy: 0.7107
F1: 0.6957
Auc: 0.8350
Precision: 0.8511
Recall: 0.5882
Specificity: 0.8679

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.62      0.87      0.72        53
           1       0.85      0.59      0.70        68

Matriz de confusión (TEST):
[[46  7]
 [28 40]]
```

---

## Conclusión Comparativa de Matrices de Confusión

- **MLP:** El más balanceado en su rendimiento.
- **Random Forest:** El más conservador, ideal si la prioridad es evitar falsas alarmas, pero se debe aceptar que omitirá más incendios.
- **XGBoost:** El menos efectivo, su alta tasa de incendios no detectados (Falsos Negativos) lo hace poco recomendable para esta tarea.