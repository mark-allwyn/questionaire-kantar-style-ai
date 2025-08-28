import pandas as pd
from .models import Survey

def augment_with_metrics(df: pd.DataFrame, survey: Survey) -> pd.DataFrame:
    """
    Minimal augmentation:
    - add q_order for stable sorting
    - keep chosen_prob and top_prob as-is (no legacy metric columns)
    """
    if df is None or df.empty:
        return df
    order_map = {q.id: i for i, q in enumerate(survey.questions if survey else [], start=1)}
    out = df.copy()
    out["q_order"] = out["question_id"].map(order_map)
    # Ensure the new columns exist even if missing in some rows
    if "chosen_prob" not in out.columns:
        out["chosen_prob"] = None
    if "top_prob" not in out.columns:
        out["top_prob"] = None
    return out
