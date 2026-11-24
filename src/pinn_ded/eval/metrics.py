from __future__ import annotations

import numpy as np


def regression_metrics(y_true, y_pred, mape_min: float = 0.05) -> dict:
    """MAE/RMSE in target units, R2, and MAPE over rows with |y_true| >= mape_min (count reported)."""
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = p - y
    ss_res = float((err**2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    m = np.abs(y) >= mape_min
    return dict(
        n=int(len(y)),
        mae=float(np.abs(err).mean()),
        rmse=float(np.sqrt((err**2).mean())),
        r2=float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        mape=float((np.abs(err[m]) / np.abs(y[m])).mean() * 100) if m.any() else float("nan"),
        mape_n=int(m.sum()),
    )
