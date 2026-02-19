# Informe de Rendimiento: Argelia SIN Datos Sintéticos

Análisis generado a partir de los siguientes parámetros:
- **Base de datos:** Argelia
- **Características:** Todas
- **Datos Sintéticos:** No

---

## Análisis del Modelo: MLP (Multi-Layer Perceptron)

### Análisis de Resultados (Test)
Sin el uso de datos sintéticos, el modelo MLP se establece como el **mejor de los tres**, alcanzando un rendimiento excelente y muy equilibrado. Logra un **Accuracy de 0.9167**, un **F1-Score de 0.9302** y un **AUC de 0.9683**, las mejores métricas en todas las categorías principales.

### Análisis de Matriz de Confusión
La matriz `[[13, 2], [1, 20]]` muestra un rendimiento excepcional. Solo comete 3 errores en total en el conjunto de test: 
- **2 Falsos Positivos** (falsas alarmas).
- **1 Falso Negativo** (un único incendio no detectado).
Esta es una mejora drástica respecto a la ejecución con datos sintéticos.

### Desglose por Clase (Test)
El desglose confirma su superioridad. Para la **clase 1.0 (incendio)**, obtiene una **precisión de 0.91** y un **recall de 0.95**. Esto indica que no solo es muy fiable cuando predice un incendio, sino que también es extremadamente bueno para encontrar casi todos los incendios existentes en los datos de prueba.

### Métricas Completas (Test)
```text
Accuracy: 0.9167
F1: 0.9302
Auc: 0.9683
Precision: 0.9091
Recall: 0.9524

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

         0.0       0.93      0.87      0.90        15
         1.0       0.91      0.95      0.93        21

Matriz de confusión (TEST):
[[13  2]
 [ 1 20]]
```

---

## Análisis del Modelo: Random Forest

### Análisis de Resultados (Test)
El modelo Random Forest muestra un rendimiento muy fuerte, con un **Accuracy de 0.8889** y un **F1-Score de 0.9000**. Sus resultados son idénticos a los del modelo XGBoost en esta configuración.

### Análisis de Matriz de Confusión
La matriz `[[14, 1], [3, 18]]` revela un perfil muy conservador y preciso. Es el mejor modelo para evitar falsas alarmas, con solo **1 Falso Positivo**. Sin embargo, esto lo logra a costa de no detectar **3 incendios reales** (Falsos Negativos), más que el modelo MLP.

### Desglose por Clase (Test)
Su perfil se confirma aquí. Para la **clase 1 (incendio)**, tiene la **precisión más alta (0.95)**, lo que hace que sus predicciones positivas sean casi infalibles. No obstante, su **recall (0.86)** es el más bajo de los tres modelos, confirmando que es el que más incendios omite.

### Métricas Completas (Test)
```text
Accuracy: 0.8889
F1: 0.9000
Auc: 0.9429
Precision: 0.9474
Recall: 0.8571

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.82      0.93      0.88        15
           1       0.95      0.86      0.90        21

Matriz de confusión (TEST):
[[14  1]
 [ 3 18]]
```

---

## Análisis del Modelo: XGBoost

### Análisis de Resultados (Test)
En esta configuración, el modelo XGBoost obtiene un resultado **idéntico al de Random Forest**, con un **Accuracy de 0.8889** y un **F1-Score de 0.9000**. Curiosamente, su AUC (0.9683) es más alto que el de Random Forest y empata con el de MLP.

### Análisis de Matriz de Confusión
La matriz `[[14, 1], [3, 18]]` es la misma que la de Random Forest. Muestra un excelente control de las falsas alarmas (**1 Falso Positivo**), pero a cambio de un mayor número de incendios no detectados (**3 Falsos Negativos**).

### Desglose por Clase (Test)
El comportamiento es el mismo que el de Random Forest. Una **precisión altísima (0.95)** para la clase incendio, pero un **recall más bajo (0.86)**, lo que lo hace muy fiable pero no exhaustivo en la detección.

### Métricas Completas (Test)
```text
Accuracy: 0.8889
F1: 0.9000
Auc: 0.9683
Precision: 0.9474
Recall: 0.8571

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.82      0.93      0.88        15
           1       0.95      0.86      0.90        21

Matriz de confusión (TEST):
[[14  1]
 [ 3 18]]
```

---

## Conclusión General (Argelia Sin Sintéticos)

- **No usar datos sintéticos mejora drásticamente el rendimiento de todos los modelos en este escenario.**
- **MLP** es el claro ganador, con el mejor rendimiento general y un excelente equilibrio entre detectar incendios y evitar falsas alarmas.
- **Random Forest y XGBoost** quedan empatados en un segundo lugar, ambos con un rendimiento muy fuerte. Son la mejor opción si la prioridad absoluta es minimizar las falsas alarmas, aun a riesgo de omitir algunos incendios.
