"""Funciones auxiliares (opcional)."""

import numpy as np

def clip_iqr(series, k=1.5):
    """Clip a outliers usando IQR"""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    low = q1 - k * iqr
    high = q3 + k * iqr
    return series.clip(low, high)
