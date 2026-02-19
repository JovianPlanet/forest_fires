# Informe Final de Rendimiento: Base de Datos de Argelia

## Resumen Ejecutivo

El análisis de los modelos de Machine Learning (MLP, Random Forest y XGBoost) en la base de datos de incendios de Argelia ha revelado varias configuraciones de alto rendimiento, en marcado contraste con los resultados obtenidos en la base de datos de Portugal. Los hallazgos clave son:

1.  **Alto Rendimiento General:** A diferencia de otros conjuntos de datos, la base de datos de Argelia ha demostrado ser muy predecible con los modelos utilizados, alcanzando métricas de Accuracy y F1-Score superiores a 0.90 en las configuraciones óptimas.

2.  **Impacto Negativo de los Datos Sintéticos:** El uso de datos sintéticos ha demostrado ser perjudicial para el rendimiento de los modelos en este conjunto de datos. Las mejores configuraciones son aquellas que utilizan exclusivamente los datos originales.

3.  **Importancia Crítica de las Características:** Los experimentos que utilizaron un subconjunto de características (`rh`, `t`, `rain`, `ws`) tuvieron una caída drástica en el rendimiento, lo que demuestra que las características excluidas son vitales para la predicción de incendios en esta región.

4.  **Dos Configuraciones Óptimas:** Se han identificado dos configuraciones que producen resultados excelentes y muy similares, convirtiéndolas en las más recomendables para una aplicación práctica.

Este informe consolida los resultados de todos los experimentos y presenta una recomendación clara sobre la mejor estrategia de modelado para este conjunto de datos.

---

## Análisis por Configuración Experimental

### Configuraciones de Alto Rendimiento (Recomendadas)

**1. Escenario: SIN Datos Sintéticos y SIN Escalar (Todas las Features)**
- **Conclusión:** **Configuración excelente.** Mejora drásticamente el rendimiento de todos los modelos.
- **Mejor Modelo:** **MLP**, con un **Accuracy de 0.9167** y un **F1-Score de 0.9302**. Este modelo destaca por su excepcional equilibrio, cometiendo solo 1 Falso Negativo.

**2. Escenario: SIN Datos Sintéticos y CON `MinMaxScaler` (Todas las Features)**
- **Conclusión:** **Configuración excelente.** Rendimiento muy alto y competitivo.
- **Mejor Modelo:** **XGBoost**, con un **Accuracy de 0.9167** y un **F1-Score de 0.9268**. Este modelo destaca por su altísima precisión (0.95), cometiendo solo 1 Falso Positivo.

### Configuraciones de Rendimiento Degradado (No Recomendadas)

**3. Escenario: CON Datos Sintéticos (Todas las Features)**
- **Conclusión:** Rendimiento bueno pero inferior a no usar datos sintéticos. El uso de `MinMaxScaler` en este escenario degrada aún más los resultados.
- **Observación:** Los datos sintéticos parecen introducir ruido o patrones que no generalizan bien, afectando negativamente la robustez de los modelos.

**4. Escenario: Subconjunto de Características**
- **Conclusión:** **Rendimiento insuficiente.** La eliminación de características clave provoca una caída drástica del rendimiento en todos los modelos, independientemente del uso de datos sintéticos o escalado.
- **Observación:** Demuestra que el conjunto completo de características es indispensable para predecir incendios de manera fiable en este conjunto de datos.

---

## Conclusión y Recomendaciones Finales

El análisis exhaustivo de la base de datos de Argelia ha sido exitoso, llevando a la identificación de configuraciones de modelado muy robustas y de alto rendimiento.

La conclusión principal es que **el uso de datos sintéticos debe ser descartado para este conjunto de datos**, ya que consistentemente empeora los resultados. Por otro lado, el preprocesamiento de los datos (utilizando todas las características) es la estrategia a seguir.

Se recomiendan dos configuraciones finales, cuya elección dependerá del objetivo específico de la aplicación:

1.  **Para Máxima Detección de Incendios (Minimizar Falsos Negativos):**
    -   **Configuración:** Todas las características, **sin datos sintéticos** y **sin escalador**.
    -   **Modelo Recomendado:** **MLP**.
    -   **Justificación:** En esta configuración, el MLP logró el F1-Score más alto y el menor número de incendios no detectados (solo 1 Falso Negativo), lo que lo hace ideal si la prioridad es no pasar por alto ningún incendio.

2.  **Para Máxima Fiabilidad de Alarma (Minimizar Falsos Positivos):**
    -   **Configuración:** Todas las características, **sin datos sintéticos** y **con `MinMaxScaler`**.
    -   **Modelo Recomendado:** **XGBoost**.
    -   **Justificación:** En esta configuración, XGBoost alcanzó la precisión más alta (0.95) y el menor número de falsas alarmas (solo 1 Falso Positivo), lo que lo hace perfecto para situaciones donde el coste de una falsa alarma es muy alto.

Ambos enfoques son viables y ofrecen un rendimiento excelente. La elección final dependerá de los requisitos del caso de uso específico. No se recomienda realizar más experimentos con datos sintéticos o subconjuntos de características, ya que se ha demostrado que son estrategias subóptimas para este problema.
