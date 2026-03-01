# ML · Predicción de precio de coches de segunda mano
Predicción del **precio recomendado** de un coche de segunda mano a partir de las características del anuncio (marca, modelo, kms, antigüedad, combustible, potencia, tipo de cambio, etc.) mediante aprendizaje supervisado de regresión.

---

## Problema de negocio

Estimar automáticamente el precio de un coche de segunda mano aporta valor en tres escenarios clave:

- **Fijación de precio** para vendedores y marketplaces: saber si un anuncio está bien o mal valorado.
- **Detección de anomalías**: identificar anuncios con precios muy alejados del mercado.
- **Priorización de oportunidades**: encontrar coches infravalorados de forma sistemática.

---

## Enfoque técnico

**Aprendizaje supervisado — regresión**, porque disponemos de un histórico de anuncios con precio real etiquetado.

| Elemento | Decisión |
|----------|----------|
| Métrica principal | **MAE** (error medio absoluto en euros) |
| Métricas complementarias | RMSE · R² |
| Transformación del target | `log1p(price)` para estabilizar la distribución sesgada |
| Tratamiento de outliers | Winsorización IQR × 1.5 (solo en train) |
| Validación | KFold 5-fold con shuffle |

---

## Resultados

Comparación de **7 modelos** mediante validación cruzada de 5 folds sobre el conjunto de entrenamiento (67 000 anuncios):

| Modelo | MAE cv (€) | R² cv |
|--------|-----------|-------|
| Dummy (mediana) — caso base | ~8 800 | −0.04 |
| Lasso | ~2 890 | 0.72 |
| Ridge | ~2 354 | 0.78 |
| XGBoost | ~2 114 | 0.83 |
| RandomForest | ~1 983 | 0.82 |
| CatBoost | ~1 950 | 0.84 |
| **LightGBM (optimizado)** ★ | **~1 650** | **0.87** |

El modelo final (**LightGBM** con `RandomizedSearchCV`, 30 iteraciones × 5 folds) se evalúa en test:

- **MAE ≈ 1 650 €** · RMSE ≈ 5 800 € · R² ≈ 0.87
- Mejora del **81 %** sobre el caso base · **17 %** sobre RandomForest

---

## Estructura del repositorio

```
ML_used_cars_price/
│
├── main.ipynb                        # Notebook principal (pipeline completo)
├── Presentacion.pdf       			  # Presentación del proyecto
├── README.md
│
├── data.csv                          # Dataset completo — A pesar de ser mayor a (>5 MB) subido al Repo
│
└── src/
    ├── data_sample/
    │   └── used_cars_sample.csv      # Muestra del dataset (0.71 MB)
    │
    ├── img/
    │   ├── hist_price_train.png      # Distribución del precio (raw y log)
    │   ├── heatmap_corr_train.png    # Heatmap de correlaciones (train)
    │   ├── comparacion_modelos_cv.png# Comparativa MAE y R² de los 7 modelos
    │   ├── evaluacion_test_lgbm.png  # Real vs predicho + distribución de error
    │   ├── top20_feature_importance.png
    │   └── top20_feature_importance.csv
    │
    ├── models/
    │   └── used_cars_price_model.joblib  # Pipeline completo serializado (LightGBM)
    │
    ├── notebooks/
    │   └── main_ant.ipynb            # Notebook de desarrollo previo (borrador)
    │
    └── utils/
        ├── __init__.py
        └── helpers.py                # Función clip_iqr y utilidades auxiliares
```

---

## Cómo ejecutar

### Requisitos

```bash
pip install scikit-learn lightgbm xgboost catboost joblib numpy pandas matplotlib seaborn
```

### Pasos

1. Coloca el dataset completo como `data.csv` en la raíz del repositorio.
2. Ejecuta `main.ipynb` en secuencial de primero a último.
3. El modelo final se guarda automáticamente en `src/models/used_cars_price_model.joblib`.

> El notebook genera todas las imágenes de `src/img/` durante la ejecución.

### Cargar el modelo para predicciones

```python
import joblib
import pandas as pd

model = joblib.load("src/models/used_cars_price_model.joblib")

# X_new debe tener las mismas columnas que X_train antes del feature engineering
# (el pipeline aplica preprocesado y FE internamente)
precio_estimado = model.predict(X_new)
```


## Decisiones de diseño destacadas

- **Split train/test antes del EDA** para evitar *data leakage*.
- **Feature engineering** sobre el texto libre de `version`: extracción de turbo, cabriolet, versiones GT/RS, caja PDK, frenos de cerámica y cilindrada mediante regex.
- **`TransformedTargetRegressor`**: los modelos entrenan sobre `log1p(price)` y predicen en euros reales vía `expm1`, sin necesidad de transformar manualmente el target.
- **Pipeline serializable**: garantizando preprocesado idéntico en otras máquinas.
- **`num_owners`** tiene un 75 % de valores nulos, se asigna con mediana dentro del pipeline en lugar de eliminar filas.
