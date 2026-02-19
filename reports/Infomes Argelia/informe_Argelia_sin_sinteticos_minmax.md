# Informe de Rendimiento: Argelia SIN Sintéticos y CON MinMaxScaler

Análisis generado a partir de los siguientes parámetros:
- **Base de datos:** Argelia
- **Características:** Todas
- **Datos Sintéticos:** No
- **Escalado:** MinMaxScaler

---

## Conclusión General: Configuración de Alto Rendimiento

Esta configuración ha resultado ser **muy eficaz**, generando un rendimiento alto y competitivo en todos los modelos. A diferencia de la ejecución con datos sintéticos, `MinMaxScaler` parece ser beneficioso en este escenario. **XGBoost emerge como el modelo con el mejor rendimiento general**, aunque por un margen estrecho.

---

## Análisis del Modelo: XGBoost (Ganador)

### Análisis de Resultados (Test)
En esta configuración, XGBoost se posiciona como el modelo superior. Alcanza el **Accuracy más alto (0.9167)** y el **mejor F1-Score (0.9268)**, lo que indica un excelente equilibrio entre precisión y recall.

### Análisis de Matriz de Confusión
La matriz `[[14, 1], [2, 19]]` demuestra su eficacia. Comete muy pocos errores: solo **1 Falso Positivo** (falsa alarma) y **2 Falsos Negativos** (incendios no detectados). Es un rendimiento muy robusto.

### Desglose por Clase (Test)
Para la **clase 1 (incendio)**, obtiene una **precisión altísima de 0.95** y un **recall fuerte de 0.90**. Esto lo convierte en un modelo que es a la vez muy fiable en sus predicciones positivas y muy bueno para encontrar la mayoría de los incendios.

### Métricas Completas (Test)
```text
Accuracy: 0.9167
F1: 0.9268
Auc: 0.9651
Precision: 0.9500
Recall: 0.9048

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.88      0.93      0.90        15
           1       0.95      0.90      0.93        21

Matriz de confusión (TEST):
[[14  1]
 [ 2 19]]
```

---

## Análisis del Modelo: MLP (Multi-Layer Perceptron)

### Análisis de Resultados (Test)
El modelo MLP obtiene un rendimiento excelente y notable por su equilibrio. Su **Accuracy (0.8889)** y **F1-Score (0.9048)** son ligeramente inferiores a los de XGBoost, pero sus métricas de clase son perfectamente simétricas.

### Análisis de Matriz de Confusión
La matriz `[[13, 2], [2, 19]]` muestra un balance ideal en los errores: **2 Falsos Positivos** y **2 Falsos Negativos**. No tiene un sesgo particular hacia un tipo de error.

### Desglose por Clase (Test)
Es el modelo más equilibrado. Para la **clase 1.0 (incendio)**, logra una **precisión de 0.90** y un **recall de 0.90**. Es igual de bueno prediciendo incendios correctamente como encontrándolos todos.

### Métricas Completas (Test)
```text
Accuracy: 0.8889
F1: 0.9048
Auc: 0.9714
Precision: 0.9048
Recall: 0.9048

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

         0.0       0.87      0.87      0.87        15
         1.0       0.90      0.90      0.90        21

Matriz de confusión (TEST):
[[13  2]
 [ 2 19]]
```

---

## Análisis del Modelo: Random Forest

### Análisis de Resultados (Test)
Random Forest también tiene un rendimiento fuerte y muy similar al de MLP, con un **Accuracy de 0.8889** y un **F1-Score de 0.9000**. Mantiene su característico perfil de alta precisión.

### Análisis de Matriz de Confusión
La matriz `[[14, 1], [3, 18]]` confirma su perfil "conservador". Vuelve a ser el modelo con el **menor número de Falsos Positivos (1)**, pero a costa de tener el mayor número de **Falsos Negativos (3)**.

### Desglose por Clase (Test)
Para la **clase 1 (incendio)**, alcanza la **precisión más alta (0.95)**, igualando a XGBoost. Sin embargo, su **recall (0.86)** es el más bajo de los tres, lo que significa que es el que más incendios omite, aunque por un margen pequeño.

### Métricas Completas (Test)
```text
Accuracy: 0.8889
F1: 0.9000
Auc: 0.9714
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
