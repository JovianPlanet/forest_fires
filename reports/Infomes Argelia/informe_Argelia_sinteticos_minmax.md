# Informe de Rendimiento: Argelia con Sintéticos y MinMaxScaler

Análisis generado a partir de los siguientes parámetros:
- **Base de datos:** Argelia
- **Características:** Todas
- **Datos Sintéticos:** 8000
- **Escalado:** MinMaxScaler

---

## Conclusión General: Impacto Negativo del Escalado

**El uso de `MinMaxScaler` en esta configuración ha degradado notablemente el rendimiento de todos los modelos.** La caída es especialmente drástica en Random Forest y XGBoost, cuya capacidad para identificar incendios reales (recall) se ha desplomado, haciéndolos ineficaces. El modelo MLP, aunque también empeora, se mantiene como el único con un rendimiento mínimamente aceptable.

---

## Análisis del Modelo: MLP (Multi-Layer Perceptron)

### Análisis de Resultados (Test)
Aunque su rendimiento es inferior a las configuraciones anteriores, el MLP es el mejor modelo en este escenario. Obtiene un **Accuracy de 0.7521** y un **F1-Score de 0.7458**. Su AUC se mantiene relativamente alto en **0.8793**.

### Análisis de Matriz de Confusión
La matriz `[[47, 6], [24, 44]]` muestra un aumento considerable de los errores. El número de **Falsos Negativos** se dispara a **24**, lo que significa que casi un tercio de los incendios no son detectados. 

### Desglose por Clase (Test)
El problema principal se observa en el recall de la **clase 1.0 (incendio)**, que cae a **0.65**. Aunque su **precisión (0.88)** sigue siendo alta (cuando dice que hay un incendio, suele acertar), falla en encontrar una gran cantidad de ellos.

### Métricas Completas (Test)
```text
Accuracy: 0.7521
F1: 0.7458
Auc: 0.8793
Precision: 0.8800
Recall: 0.6471

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

         0.0       0.66      0.89      0.76        53
         1.0       0.88      0.65      0.75        68

Matriz de confusión (TEST):
[[47  6]
 [24 44]]
```

---

## Análisis del Modelo: Random Forest

### Análisis de Resultados (Test)
El rendimiento de Random Forest colapsa en esta configuración. Su **Accuracy baja a 0.5868** y su **F1-Score se desploma a 0.4565**, lo cual es apenas mejor que una predicción aleatoria.

### Análisis de Matriz de Confusión
La matriz `[[50, 3], [47, 21]]` revela la causa: un número catastrófico de **47 Falsos Negativos**. El modelo es prácticamente incapaz de identificar la clase 'incendio'.

### Desglose por Clase (Test)
El **recall** para la **clase 1 (incendio)** es de solo **0.31**. Esto significa que el modelo **falla en detectar el 69% de los incendios reales**. Aunque mantiene una precisión alta (0.88), es un dato engañoso, ya que apenas predice incendios.

### Métricas Completas (Test)
```text
Accuracy: 0.5868
F1: 0.4565
Auc: 0.8568
Precision: 0.8750
Recall: 0.3088

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.52      0.94      0.67        53
           1       0.88      0.31      0.46        68

Matriz de confusión (TEST):
[[50  3]
 [47 21]]
```

---

## Análisis del Modelo: XGBoost

### Análisis de Resultados (Test)
El modelo XGBoost sufre una caída de rendimiento similar a la de Random Forest, obteniendo los peores resultados. Su **Accuracy es de 0.5785** y su **F1-Score es de 0.4516**.

### Análisis de Matriz de Confusión
La matriz `[[49, 4], [47, 21]]` es casi idéntica a la de Random Forest y muestra el mismo problema: **47 Falsos Negativos**, lo que lo inutiliza para la detección de incendios.

### Desglose por Clase (Test)
Al igual que Random Forest, el **recall** para la **clase 1 (incendio)** es de **0.31**. Falla en detectar el 69% de los incendios, haciendo que su alta precisión (0.84) sea irrelevante en la práctica.

### Métricas Completas (Test)
```text
Accuracy: 0.5785
F1: 0.4516
Auc: 0.7926
Precision: 0.8400
Recall: 0.3088

Reporte de clasificación (TEST):
              precision    recall  f1-score   support

           0       0.51      0.92      0.66        53
           1       0.84      0.31      0.45        68

Matriz de confusión (TEST):
[[49  4]
 [47 21]]
```
