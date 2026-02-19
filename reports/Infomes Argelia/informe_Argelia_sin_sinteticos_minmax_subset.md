# Informe de Rendimiento: Argelia con Subset, SIN Sintéticos y CON MinMaxScaler

Análisis generado a partir de los siguientes parámetros:
- **Base de datos:** Argelia
- **Características:** `rh`, `t`, `rain`, `ws` (subconjunto)
- **Datos Sintéticos:** No
- **Escalado:** MinMaxScaler

---

## Conclusión General: Random Forest Domina con Features Limitadas

En esta configuración, con un conjunto reducido de características y sin datos sintéticos, emerge un claro ganador: **Random Forest**. Mientras que MLP falla en generalizar, Random Forest no solo se adapta bien, sino que logra un rendimiento excelente, comparable a las mejores ejecuciones con el conjunto completo de features. Esto sugiere que Random Forest es un modelo mucho más robusto cuando el conjunto de datos es más pequeño y simple.

---

## Análisis del Modelo: Random Forest (Ganador)

### Análisis de Resultados (Test)
Random Forest es el claro vencedor, alcanzando un **Accuracy de 0.8889** y un **F1-Score de 0.9048**. Su rendimiento es notablemente superior al de los otros dos modelos.

### Análisis de Matriz de Confusión
La matriz `[[13, 2], [2, 19]]` es excelente y muy equilibrada. Solo comete 4 errores en total (2 Falsos Positivos y 2 Falsos Negativos), demostrando una gran capacidad de generalización incluso con información limitada.

### Desglose por Clase (Test)
El modelo alcanza un equilibrio perfecto para la **clase 1 (incendio)**, con una **precisión de 0.90** y un **recall de 0.90**. Es tan bueno evitando falsas alarmas como detectando incendios reales.

### Métricas Completas (Test)
```text
Accuracy: 0.8889
F1: 0.9048
Auc: 0.9556
Precision: 0.9048
Recall: 0.9048

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.87      0.87      0.87        15
           1       0.90      0.90      0.90        21

Matriz de confusión (TEST):
[[13  2]
 [ 2 19]]
```

---

## Análisis del Modelo: XGBoost

### Análisis de Resultados (Test)
XGBoost se posiciona en un segundo lugar claro, con un buen **Accuracy de 0.8333** y un **F1-Score de 0.8636**. Aunque es un buen resultado, no alcanza la robustez de Random Forest.

### Análisis de Matriz de Confusión
La matriz `[[11, 4], [2, 19]]` muestra que, si bien detecta casi la misma cantidad de incendios que RF (19), genera el doble de falsas alarmas (**4 Falsos Positivos**).

### Desglose por Clase (Test)
Su **recall** para la **clase 1 (incendio)** es muy bueno (0.90), pero su **precisión** es más baja (0.83), lo que confirma que tiende a generar más falsas alarmas que los otros modelos en esta configuración.

### Métricas Completas (Test)
```text
Accuracy: 0.8333
F1: 0.8636
Auc: 0.9175
Precision: 0.8261
Recall: 0.9048

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.85      0.73      0.79        15
           1       0.83      0.90      0.86        21

Matriz de confusión (TEST):
[[11  4]
 [ 2 19]]
```

---

## Análisis del Modelo: MLP (Multi-Layer Perceptron)

### Análisis de Resultados (Test)
El modelo MLP tiene un rendimiento deficiente en este escenario. Su **Accuracy es de 0.6944** y su **F1-Score de 0.6857**. Parece ser el modelo más perjudicado por la reducción de características.

### Análisis de Matriz de Confusión
La matriz `[[13, 2], [9, 12]]` revela el problema: un alto número de **Falsos Negativos (9)**. El modelo es incapaz de identificar una gran parte de los incendios.

### Desglose por Clase (Test)
El **recall** para la **clase 1.0 (incendio)** es de solo **0.57**. Esto significa que el modelo falla en detectar casi la mitad de los incendios, haciéndolo poco fiable.

### Métricas Completas (Test)
```text
Accuracy: 0.6944
F1: 0.6857
Auc: 0.8762
Precision: 0.8571
Recall: 0.5714

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

         0.0       0.59      0.87      0.70        15
         1.0       0.86      0.57      0.69        21

Matriz de confusión (TEST):
[[13  2]
 [ 9 12]]
```
