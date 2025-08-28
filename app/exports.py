from typing import Tuple, Dict, Any
from datetime import datetime
import pandas as pd
import numpy as np
from .models import Survey
from .config import make_zip_from_frames, sha1, slugify


def _qmeta_defaults(q, q_index: int):
    var = q.variable or f"Q{q_index}_{slugify(q.text)[:12] or 'VAR'}"
    var_main = q.variable_main or (q.construct_tag or "general")
    label = q.label or (q.text[:120] if q.text else f"Question {q_index}")
    return var, var_main, label


def build_kantar_dimensions(survey: Survey, country: str = "UK", language: str = "en"):
    q_rows = []
    qloc_rows = []
    a_rows = []
    answer_lookup: Dict[tuple, Dict[str, Any]] = {}
    for idx, q in enumerate(survey.questions, start=1):
        var, var_main, label = _qmeta_defaults(q, idx)
        q_rows.append({
            "question_id": q.id,
            "variable": var,
            "variable_main": var_main,
            "label": label,
            "attribute_1": q.attribute_1,
            "attribute_2": q.attribute_2,
            "type_of_question": q.qtype,
            "study": q.study,
            "reason_of_inclusion": q.reason_of_inclusion,
            "max_value": q.max_value,
            "min_value": q.min_value,
        })
        qloc_rows.append({
            "question_id": q.id,
            "country": country,
            "language": language,
            "question_text_en": q.text,
            "question_text_local": q.text,
            "max_value": q.max_value,
            "min_value": q.min_value,
            "id": f"{q.id}:{country}:{language}",
        })
        if q.options:
            for pos, opt in enumerate(q.options, start=1):
                answer_id = f"{q.id}:{opt.code}"
                a_rows.append({
                    "answer_id": answer_id,
                    "question_id": q.id,
                    "type_of_question": q.qtype,
                    "value": pos,
                    "answer_text_en": opt.label,
                })
                answer_lookup[(q.id, opt.code)] = {
                    "answer_id": answer_id,
                    "value": pos,
                    "answer_text_en": opt.label
                }
    return (
        pd.DataFrame(q_rows),
        pd.DataFrame(qloc_rows),
        pd.DataFrame(a_rows),
        answer_lookup
    )


def build_kantar_respondents(personas, responses_df: pd.DataFrame, country: str = "UK") -> pd.DataFrame:
    w_map = responses_df.groupby("respondent_id")["weight"].first() if not responses_df.empty else pd.Series(dtype=float)
    today = datetime.utcnow().date().isoformat()
    rows = []
    for p in personas:
        rows.append({
            "respondents_id": p.id,
            "gender": p.gender,
            "age": p.age,
            "region": p.region,
            "area_population": None,
            "education": None,
            "population_weight": float(w_map.get(p.id, 1.0)),
            "lottery_weight": float(w_map.get(p.id, 1.0)),
            "categorization": p.group_name,
            "household_income_mnt": None,
            "household_members": None,
            "dependent_children": None,
            "smoker": None,
            "date": today,
            "country": country,
            "study": None,
            "occupation": None,
            "size_of_residence": None,
        })
    return pd.DataFrame(rows)


def build_kantar_responses(survey: Survey, responses_df: pd.DataFrame, answer_lookup: Dict[tuple, Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for _, r in responses_df.iterrows():
        qid = r["question_id"]
        rid = r["respondent_id"]

        # Multi-select answers
        if bool(r.get("is_multi")) and isinstance(r.get("answers_multi"), list):
            for code in r["answers_multi"]:
                lk = answer_lookup.get((qid, code))
                if lk:
                    rows.append({
                        "response_id": sha1(f"{rid}|{qid}|{lk['answer_id']}"),
                        "respondent_id": rid,
                        "question_id": qid,
                        "answer_id": lk["answer_id"],
                        "answer_value": lk["value"],
                        "attribute_id": None,
                        "creative_id": None,
                    })
            continue

        # Single-choice / Likert
        code = r.get("answer_code")
        if pd.notna(code):
            lk = answer_lookup.get((qid, code))
            if lk:
                rows.append({
                    "response_id": sha1(f"{rid}|{qid}|{lk['answer_id']}"),
                    "respondent_id": rid,
                    "question_id": qid,
                    "answer_id": lk["answer_id"],
                    "answer_value": lk["value"],
                    "attribute_id": None,
                    "creative_id": None,
                })
                continue

        # Verbatim (open-ended)
        free_text = r.get("free_text")
        if pd.notna(free_text) and str(free_text).strip():
            rows.append({
                "response_id": sha1(f"{rid}|{qid}|verbatim"),
                "respondent_id": rid,
                "question_id": qid,
                "answer_id": None,
                "answer_value": str(free_text),
                "attribute_id": None,
                "creative_id": None,
            })

    return pd.DataFrame(rows)


def build_answer_local(answer_list_df: pd.DataFrame, country: str = "UK", language: str = "en") -> pd.DataFrame:
    if answer_list_df.empty:
        return pd.DataFrame(columns=["answer_id","country","language","answer_text_local_en","answer_text_local","value","id"])
    out = answer_list_df.copy()
    out["country"] = country
    out["language"] = language
    out = out.rename(columns={"answer_text_en": "answer_text_local_en"})
    out["answer_text_local"] = out["answer_text_local_en"]
    out["id"] = out["answer_id"] + f":{country}:{language}"
    return out[[
        "answer_id","country","language","answer_text_local_en","answer_text_local","value","id"
    ]]


def build_single_long_table(survey: Survey, responses_aug: pd.DataFrame, country: str = "UK") -> pd.DataFrame:
    """
    Produces a single long-format table combining respondent weights, question metadata,
    selected answers (single & multi), and verbatims, suitable for downstream Kantar-style comparison.

    This version guards against non-unique columns during concat by de-duplicating and aligning columns.
    """
    # --- helper: ensure unique columns on any frame ---
    def _dedup_columns(df: pd.DataFrame) -> pd.DataFrame:
        if not df.columns.is_unique:
            # Keep first occurrence for duplicate-named columns
            df = df.loc[:, ~df.columns.duplicated()].copy()
        return df

    # --- build a question/answer lookup table (qmap_df) ---
    q_rows = []
    for idx, q in enumerate(survey.questions, start=1):
        var, var_main, _label = _qmeta_defaults(q, idx)
        if q.options:
            for pos, opt in enumerate(q.options, start=1):
                q_rows.append({
                    "question_id": q.id,
                    "variable": var,
                    "variable_main": var_main,
                    "type_of_question": q.qtype,
                    "question_text": q.text,
                    "code": opt.code,
                    "answer_id": f"{q.id}:{opt.code}",
                    "answer_text": opt.label,
                    "value": pos
                })
        else:
            q_rows.append({
                "question_id": q.id,
                "variable": var,
                "variable_main": var_main,
                "type_of_question": q.qtype,
                "question_text": q.text,
                "code": None,
                "answer_id": None,
                "answer_text": None,
                "value": None
            })
    qmap_df = pd.DataFrame(q_rows)

    # --- start from augmented responses and sanitize columns ---
    df = responses_aug.copy()
    df = _dedup_columns(df)

    # split single vs multi
    multi_mask = (df.get("is_multi", False) == True) & df.get("answers_multi").notna()
    single_df = df[~multi_mask].copy()
    multi_df = df[multi_mask].copy()

    # explode multi into one row per selected code
    if not multi_df.empty:
        multi_df = multi_df.explode("answers_multi")
        # rename exploded column to match the single-choice 'answer_code' column
        if "answers_multi" in multi_df.columns:
            multi_df = multi_df.rename(columns={"answers_multi": "answer_code"})

    # make columns unique on both frames
    single_df = _dedup_columns(single_df)
    multi_df = _dedup_columns(multi_df)

    # align columns before concat (union of both, fill missing)
    all_cols = list(pd.Index(single_df.columns).union(multi_df.columns))
    single_df = single_df.reindex(columns=all_cols)
    multi_df = multi_df.reindex(columns=all_cols)

    # safe concat now that columns are unique and aligned
    out = pd.concat([single_df, multi_df], ignore_index=True)

    # enrich with question metadata
    out = out.merge(
        qmap_df[[
            "question_id","code","answer_id","answer_text","value",
            "variable","variable_main","type_of_question","question_text"
        ]],
        left_on=["question_id","answer_code"],
        right_on=["question_id","code"],
        how="left"
    )

    # attach weights and export columns
    w_map = out.groupby("respondent_id")["weight"].first() if "weight" in out.columns else pd.Series(dtype=float)
    out["population_weight"] = out["respondent_id"].map(w_map).fillna(1.0)
    out["lottery_weight"] = out["population_weight"]
    out["date"] = datetime.utcnow().date().isoformat()
    out["country"] = country

    cols = [
        "respondent_id","population_weight","lottery_weight",
        "question_id","variable","variable_main","type_of_question","question_text",
        "answer_id","answer_code","value","answer_text",
        "is_multi","free_text",
        "group_id","group_name",
        "metric_label","metric_value","sources_json",
        "date","country"
    ]
    for c in cols:
        if c not in out.columns:
            out[c] = np.nan
    return out[cols]
