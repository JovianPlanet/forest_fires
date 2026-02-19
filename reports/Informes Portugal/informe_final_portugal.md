# Informe Final de Rendimiento: Base de Datos de Portugal

## Resumen Ejecutivo

Tras un análisis exhaustivo de los modelos de Machine Learning (MLP, Random Forest y XGBoost) en la base de datos de incendios de Portugal, se ha llegado a una conclusión clara y consistente: **ninguna de las configuraciones probadas ha sido capaz de generar un modelo de clasificación funcional.**

En todos los escenarios, el rendimiento de los modelos ha sido extremadamente bajo, con métricas de Accuracy, F1-Score y AUC que se sitúan en niveles cercanos al 50%, lo que equivale a un comportamiento aleatorio (como lanzar una moneda). Ni el uso de datos sintéticos ni la aplicación de técnicas de escalado de características (MinMaxScaler) han producido mejoras significativas. Por el contrario, en algunos casos, el rendimiento incluso ha empeorado.

Este informe resume los hallazgos de cada configuración experimental y ofrece una conclusión unificada sobre la viabilidad del enfoque actual.

---

## Análisis por Configuración Experimental

A continuación, se detalla el resultado general de cada uno de los escenarios probados.

### 1. Escenario: SIN Datos Sintéticos y SIN Escalar

- **Conclusión:** Ineficaz. El rendimiento de todos los modelos fue extremadamente bajo y similar al azar.
- **Observación:** La ausencia de preprocesamiento (escalado) y de aumento de datos no permitió a los modelos encontrar patrones útiles en los datos.

### 2. Escenario: SIN Datos Sintéticos y CON `MinMaxScaler`

- **Conclusión:** Ineficaz. El rendimiento no mejoró y, en algunos casos, empeoró en comparación con no usar escalador.
- **Observación:** El escalado de características por sí solo no fue suficiente para que los modelos aprendieran a discriminar entre las clases. El rendimiento siguió siendo aleatorio.

### 3. Escenario: CON Datos Sintéticos y SIN Escalar

- **Conclusión:** Ineficaz y, en algunos casos, contraproducente (rendimiento inferior al azar).
- **Observación:** La introducción de datos sintéticos sin un escalado adecuado parece haber introducido ruido o patrones no generalizables, llevando a los modelos a un estado de confusión y a un rendimiento incluso peor que el aleatorio.

### 4. Escenario: CON Datos Sintéticos y CON `MinMaxScaler`

- **Conclusión:** Ineficaz. A pesar de ser la configuración más compleja, el resultado fue igualmente un rendimiento aleatorio.
- **Observación:** Ni la combinación de aumento de datos y escalado de características logró que los modelos extrajeran información relevante. El MLP se mostró como el modelo más "estable", pero aun así completamente inútil en la práctica.

---

## Conclusión y Recomendaciones Finales

El análisis de las cuatro configuraciones experimentales demuestra de manera concluyente que el enfoque actual de modelado no es adecuado para la base de datos de Portugal. Los resultados consistentes y pobres a través de todos los escenarios sugieren que el problema no reside en un único hiperparámetro o en una técnica de preprocesamiento específica, sino probablemente en la naturaleza de los datos mismos o en la idoneidad de los modelos seleccionados para este problema particular.

Se recomienda **detener la optimización de hiperparámetros y la generación de más informes con el enfoque actual** y, en su lugar, proceder con las siguientes acciones:

1.  **Análisis Exploratorio de Datos (EDA) Profundo:** Realizar una nueva y profunda investigación de la base de datos de Portugal para identificar posibles problemas como:
    -   Bajo poder predictivo de las características actuales.
    -   Desbalance de clases implícito o ruido en las etiquetas.
    -   Necesidad de una ingeniería de características (feature engineering) más sofisticada.

2.  **Revisión de la Calidad de los Datos:** Asegurar que los datos no contengan errores, valores atípicos extremos o inconsistencias que puedan estar afectando negativamente al aprendizaje de los modelos.

3.  **Exploración de Otros Modelos:** Considerar la posibilidad de que los modelos MLP, Random Forest y XGBoost no sean los más adecuados para este conjunto de datos. Se podría investigar el uso de otros algoritmos, como Support Vector Machines (SVM) con diferentes kernels o modelos más robustos al ruido.

En resumen, la evidencia sugiere que la solución no se encontrará ajustando los modelos actuales, sino **dando un paso atrás para reevaluar los datos y la estrategia de modelado desde una perspectiva más fundamental.**
