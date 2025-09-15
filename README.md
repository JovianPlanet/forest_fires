![Institución Universitaria de Envigado - IUE](assets/logo_iue.png)

# Forest Fire Classification Using Neural Networks and VAE Data Augmentation

## Project developed by the "GITESI Research Group" of the University of Envigado - IUE

Este proyecto utiliza redes neuronales y un Autoencoder Variacional (VAE) para la clasificación de incendios forestales, utilizando conjuntos de datos de Argelia y Portugal.

## Flujo de Trabajo del Proyecto

El proyecto sigue un flujo de trabajo estructurado para garantizar la reproducibilidad y la calidad de los modelos:

1.  **Análisis y Preparación de Datos**: Se exploran y limpian los datos originales de incendios forestales de Argelia.
2.  **Aumento de Datos con CVAE**: Se entrena un Autoencoder Variacional Condicional (CVAE) para generar nuevos datos sintéticos (muestras de "fuego" y "no fuego") y así balancear y enriquecer el conjunto de entrenamiento.
3.  **Entrenamiento de Modelos**: Se utilizan los datos aumentados para entrenar y evaluar un modelo de clasificación **XGBoost** con búsqueda de hiperparámetros.
4.  **Evaluación y Reportes**: Se generan métricas de rendimiento, matrices de confusión y otros gráficos para evaluar la efectividad del modelo final.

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

Tienes dos opciones para ejecutar el código, dependiendo de tu objetivo.

### Opción 1: Ejecutar el Pipeline Completo (Recomendado)

Este comando ejecuta todo el proceso en un solo paso: genera los datos sintéticos, entrena el modelo XGBoost con ellos, guarda el modelo final y crea todos los reportes de evaluación.

```bash
python -m src.models.XGBoost
```

Al finalizar, encontrarás:
- El **modelo entrenado** en `models/XGBoost/xgboost_classifier_tuned.joblib`.
- Los **reportes gráficos y de métricas** en `reports/XGBoost/`.
- Los **datasets generados** en `data/processed/argelia/`.
- Un **reporte en PDF** sobre la calidad de los datos sintéticos en `data/processed/argelia/reports/`.

### Opción 2: Generar Datos Sintéticos Únicamente

Si solo te interesa el proceso de aumento de datos y su análisis, puedes ejecutar este script.

```bash
python -m src.Sinteticos.Data_Augmentation
```
Este script realizará los siguientes pasos:
- Cargará y procesará los datos de Argelia.
- Entrenará el modelo CVAE.
- Generará 500 nuevas muestras sintéticas (250 de cada clase).
- Guardará los nuevos conjuntos de datos en `data/processed/argelia/`.
- Creará un **reporte en PDF** comparando los datos reales y sintéticos en la carpeta `data/processed/argelia/reports/`.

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
│   ├── VAE/
│   └── XGBoost/
├── notebooks/
│   ├── argelia/
│   └── portugal/
├── reports/
│   ├── MLP/
│   ├── RandomForest/
│   ├── VAE/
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
