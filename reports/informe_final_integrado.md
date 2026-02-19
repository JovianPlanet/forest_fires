# Informe Integrado de Resultados

- Fecha: 20-11-2025
- Conjunto de datos: Argelia (según salidas de los modelos)
- Modelos evaluados: MLP, Random Forest, XGBoost

---

## Diagrama de la Red Neuronal (MLP)

Estructura según `src/models/MLP.py`:

```
Input (10 features)
  └─ Linear(10 → H) + BatchNorm + LeakyReLU + Dropout(0.3)
      └─ Linear(H → 2H) + BatchNorm + LeakyReLU + Dropout(0.3)
          └─ Linear(2H → H) + BatchNorm + LeakyReLU + Dropout(0.3)
              └─ Linear(H → 1)  (salida logits)
```

- Activación: LeakyReLU(0.2) en capas ocultas
- Capa de salida: logits (se aplica Sigmoid en evaluación)
- Pérdida: BCEWithLogitsLoss


## Función de Costo (mejor MLP)

Curva de pérdida en entrenamiento del mejor MLP:

- Figura: `reports/MLP/mlp_loss_curve.svg`

Definición de la pérdida (BCE con logits). Sea $z$ el logit y $y\in\{0,1\}$ la etiqueta:

$\displaystyle \text{BCEWithLogits}(z,y) = -\big[y\cdot \log(\sigma(z)) + (1-y)\cdot \log(1-\sigma(z))\big]$,

con $\sigma(z)=\frac{1}{1+e^{-z}}$. En PyTorch se implementa de forma estable numéricamente.


## Gráficas de Entrenamiento con Sintéticos

- MLP:
  - Validación: `reports/MLP/mlp_synthetic_vs_metrics_val.png`
  - Test: `reports/MLP/mlp_synthetic_vs_metrics_test.png`
- Random Forest:
  - Validación: `reports/RandomForest/random_forest_synthetic_vs_metrics_val.svg`
  - Test: `reports/RandomForest/random_forest_synthetic_vs_metrics_test.svg`
- XGBoost:
  - Consolidada: `reports/XGBoost/xgboost_synthetic_analysis.svg`


## Matrices de Confusión (Test)

- MLP: `reports/MLP/mlp_confusion_matrix_test.png`
- Random Forest: `reports/RandomForest/random forest_confusion_matrix_test.png`
- XGBoost: `reports/XGBoost/xgboost_confusion_matrix_test.png`


## Tabla Comparativa de Resultados

Valores reportados por cada modelo (Validación / Test):

| Modelo        | Acc (Val/Test) | F1 (Val/Test) | AUC (Val/Test) | Prec (Val/Test) | Recall (Val/Test) | Spec (Val/Test) |
|---------------|-----------------|---------------|----------------|-----------------|-------------------|-----------------|
| MLP           | 0.980 / 0.8869  | 0.9796 / 0.9390 | 0.9920 / 0.9890 | 1.0000 / 1.0000 | 0.9600 / 0.8851   | 1.0000 / 1.0000 |
| Random Forest | 0.960 / 0.9735  | 0.9615 / 0.9864 | 0.9968 / 1.0000 | 0.9259 / 1.0000 | 1.0000 / 0.9731   | 0.9200 / 1.0000 |
| XGBoost       | 0.980 / 0.9576  | 0.9804 / 0.9780 | 0.9984 / 1.0000 | 0.9615 / 1.0000 | 1.0000 / 0.9569   | 0.9600 / 1.0000 |

Fuentes:
- `reports/MLP/mlp_metrics.txt`
- `reports/RandomForest/random_forest_metrics_tuned.txt`
- `reports/XGBoost/xgboost_metrics_tuned.txt`


## Diagrama del VAE (CVAE)

Basado en `src/Sinteticos/Data_Augmentation.py`:

```
Condición (y) ─┐                      ┌─> μ
               ├─ concat [x, y] ─▶ Encoder ┤
Entrada (x) ───┘                      └─> logσ²
                           \         
                            \ reparametrización (z = μ + σ ⊙ ε)
                             \
Condición (y) ────────────────┴─ concat [z, y] ─▶ Decoder ─▶ x̂ (reconstrucción)
```

- Encoder: MLP (Linear → ReLU → Linear → ReLU) → μ, logσ²
- Decoder: MLP (Linear → ReLU → Linear → ReLU → Linear → Sigmoid)
- Pérdida: $\mathcal{L}=\text{MSE}(x,\hat x) + \beta\,\text{KL}\big(\mathcal{N}(\mu,\sigma^2)\,\|\,\mathcal{N}(0, I)\big)$


## Tecnologías para la Prueba de Concepto

- FastAPI
  - API REST para inferencia de incendios: endpoint `POST /predict` con features normalizados.
  - Ventajas: rendimiento alto, documentación automática (OpenAPI), tipado Pydantic.
- Flask
  - Alternativa ligera para exponer el mismo endpoint.
  - Ventajas: simplicidad y ecosistema amplio.

Sugerencia: empaquetar el mejor modelo (por F1 en Test) y exponer los tres como variantes (`model=mlp|rf|xgb`) en el endpoint.


## Referencias de Archivos Clave

- MLP modelos y reportes: `reports/MLP/`, `models/MLP/`
- Random Forest reportes: `reports/RandomForest/`, `models/RandomForest/`
- XGBoost reportes: `reports/XGBoost/`, `models/XGBoost/`
- Sintéticos (CVAE): `src/Sinteticos/Data_Augmentation.py`
