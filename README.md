![Institución Universitaria de Envigado - IUE](assets/logo_iue.png)

# Forest Fire Classification Using Neural Networks and VAE Data Augmentation

## Project developed by the "GITESI Research Group" of the University of Envigado - IUE

Este proyecto utiliza redes neuronales y un Autoencoder Variacional (VAE) para la clasificación de incendios forestales, utilizando conjuntos de datos de Argelia y Portugal.

## Flujo de Trabajo del Proyecto

El proyecto se centra en un pipeline que utiliza aumento de datos para mejorar la clasificación de incendios forestales. El flujo de trabajo es el siguiente:

1.  **Análisis y Preparación de Datos**: Se exploran y limpian los datos originales de incendios forestales.
2.  **Aumento de Datos con CVAE**: Se entrena un Autoencoder Variacional Condicional (CVAE) para generar datos sintéticos y así balancear el conjunto de entrenamiento.
3.  **Entrenamiento del Modelo Principal (Red Neuronal)**: Se utilizan los datos aumentados para entrenar y evaluar el modelo principal del proyecto, una red neuronal de tipo Perceptrón Multicapa (MLP).
4.  **Evaluación y Reportes**: Se generan métricas de rendimiento y gráficos para evaluar la efectividad del modelo final.

## Puesta en Marcha

### Prerrequisitos

Asegúrate de tener Python 3.x instalado en tu sistema.

### Instalación

1.  Clona este repositorio en tu máquina local.
2.  Navega al directorio raíz del proyecto.
3.  Instala las dependencias del proyecto ejecutando el siguiente comando en tu terminal:

    ```bash
    pip install -r requirements.txt
    ```

## Cómo Ejecutar el Proyecto

### Opción 1: Ejecutar el Pipeline Completo con el Modelo Principal (MLP)

Este comando ejecuta todo el proceso: genera los datos sintéticos, entrena el modelo de red neuronal (MLP), guarda el modelo final y crea todos los reportes de evaluación. El script te pedirá que elijas el conjunto de datos (Argelia o Portugal).

```bash
python -m src.models.MLP
```

#### Archivos Generados

Al finalizar, se creará una carpeta con la fecha y hora de la ejecución (ej. `data/processed/argelia/YYYY-MM-DD/HH-MM-SS/`) que contendrá:

*   **`dataset_train_final.csv`**: El conjunto de datos de entrenamiento, que incluye tanto los datos reales como los sintéticos generados por el VAE.
*   **`dataset_val_real.csv`**: El conjunto de datos para validación, compuesto únicamente por datos reales.
*   **`dataset_test_real.csv`**: El conjunto de datos para pruebas, también compuesto únicamente por datos reales.
*   **`analisis_sinteticos_... .pdf`**: Un reporte detallado que analiza la calidad de los datos sintéticos. Incluye comparativas estadísticas, pruebas de similitud de distribuciones (Kolmogorov-Smirnov) y gráficos de histogramas y boxplots para cada variable, comparando los datos reales con los sintéticos.

Además, se guardarán los siguientes archivos del modelo:
- El **modelo entrenado** en `models/MLP/mlp_classifier_best.pth`.
- Los **reportes gráficos y de métricas** en `reports/MLP/`.

### Modelos Alternativos para Comparación

Además del modelo principal (MLP), el proyecto incluye implementaciones de XGBoost y Random Forest que pueden ser utilizados para comparar resultados.

**Opción 2: Ejecutar el modelo XGBoost**
```bash
python -m src.models.XGBoost
```

**Opción 3: Ejecutar el modelo Random Forest**
```bash
python -m src.models.random_forest
```
*Nota: El script de Random Forest también te pedirá interactivamente que elijas un conjunto de datos.*

## Interpretación de los Reportes Generados

Al ejecutar un modelo, se generan varios archivos gráficos en la carpeta `reports/{nombre-del-modelo}/` que te ayudarán a evaluar su rendimiento:

*   **Matriz de Confusión (`..._confusion_matrix_...png`)**: Muestra cuántas predicciones fueron correctas e incorrectas para cada clase ("Fuego" vs "No Fuego"). Es ideal para ver si el modelo confunde una clase con otra.
*   **Curva ROC (`..._roc_curve_...png`)**: Ilustra la capacidad del modelo para distinguir entre las clases. Un área bajo la curva (AUC) cercana a 1.0 indica un excelente rendimiento.
*   **Curva de Precisión-Recall (`..._pr_curve_...png`)**: Es útil para evaluar el rendimiento en conjuntos de datos desbalanceados. Muestra el balance entre la precisión (qué tan confiables son las predicciones positivas) y el recall o sensibilidad (cuántos positivos reales fueron capturados).
*   **Curva de Pérdida (`mlp_loss_curve.png`)**: Específica del MLP, esta gráfica muestra cómo el error del modelo disminuye a lo largo de las épocas de entrenamiento. Una curva descendente y estable indica un buen aprendizaje.

## Estructura del Proyecto
```
.
├── assets/
│   └── logo_iue.png
├── data/
│   ├── processed/
│   │   ├── argelia/
│   │   └── portugal/
│   └── raw/
│       └── Portugal/
├── models/
│   ├── MLP/
│   ├── RandomForest/
│   └── XGBoost/
├── notebooks/
│   ├── argelia/
│   └── portugal/
├── reports/
│   ├── MLP/
│   ├── RandomForest/
│   └── XGBoost/
├── src/
│   ├── Sinteticos/
│   ├── models/
│   └── utils/
├── requirements.txt
└── README.md
```

## Cuadernos de Exploración

La carpeta `notebooks/` contiene los Jupyter Notebooks utilizados para el análisis exploratorio de datos y el desarrollo inicial de los modelos. Son un excelente recurso para entender el proceso de investigación y el razonamiento detrás del código final.

## Modelos Utilizados

### 🔹 Autoencoder Variacional (VAE)
El **Autoencoder Variacional (VAE)** es un tipo de red neuronal generativa que aprende a representar los datos en un espacio latente y luego reconstruirlos. Su principal uso en este proyecto es la **generación de datos sintéticos**, lo cual permite realizar *data augmentation* para aumentar el conjunto de entrenamiento. Esto ayuda a mejorar la capacidad de generalización de los modelos cuando se dispone de pocos datos.

### 🔹 XGBoost (Extreme Gradient Boosting)
**XGBoost** es un algoritmo basado en árboles de decisión que utiliza la técnica de **gradient boosting** para mejorar el rendimiento predictivo. Es eficiente, escalable y suele ofrecer resultados de alta precisión en problemas de clasificación y regresión.

### 🔹 Red Neuronal Artificial (ANN / MLP)
Una **Red Neuronal Artificial** o **Perceptrón Multicapa (MLP)** es un modelo inspirado en el cerebro humano. Se compone de capas de neuronas interconectadas que procesan la información de manera jerárquica. Es especialmente útil para problemas complejos de clasificación y regresión, donde las relaciones entre las variables no son lineales.

### 🔹 Random Forest
**Random Forest** es un modelo de ensamble que combina múltiples **árboles de decisión** para realizar predicciones más robustas y evitar el sobreajuste. Cada árbol se entrena con una muestra aleatoria de los datos y, al combinar sus resultados, se obtiene un modelo estable y preciso. Es ampliamente utilizado por su facilidad de uso y buen rendimiento en distintos tipos de datos.