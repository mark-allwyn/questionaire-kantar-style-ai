
from typing import Dict
import numpy as np
import pandas as pd

def rim_weight(df: pd.DataFrame, targets: Dict[str, Dict[str, float]], max_iters: int = 50, tol: float = 1e-4) -> pd.Series:
    w = np.ones(len(df), dtype=float)
    for _ in range(max_iters):
        max_delta = 0.0
        for col, target_map in targets.items():
            cats = list(target_map.keys())
            if "__MISSING__" not in cats:
                cats.append("__MISSING__")
            s = df[col]
            cur_cat = s.astype("category").cat.set_categories(cats)
            cur = cur_cat.fillna("__MISSING__")
            denom = w.sum()
            if denom <= 0:
                continue
            cur_weights = pd.Series(w, index=df.index)
            cur_totals = cur_weights.groupby(cur).sum()
            cur_props = cur_totals / denom
            adj = {}
            for k, tgt in target_map.items():
                cur_p = float(cur_props.get(k, 0.0))
                factor = (tgt / cur_p) if cur_p > 0 else 1.0
                adj[k] = factor
            factors = cur.map(lambda x: adj.get(x, 1.0)).to_numpy()
            w_new = w * factors
            delta = np.max(np.abs(w_new - w))
            w = w_new
            max_delta = max(max_delta, delta)
        if max_delta < tol:
            break
    return pd.Series(w, index=df.index)
