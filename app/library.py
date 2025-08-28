
import json
from typing import List
from .config import ensure_dirs, SURVEY_DIR, GROUPSET_DIR, slugify
from .models import Survey, GroupSet, Group

def coerce_group(g) -> Group:
    try:
        if isinstance(g, Group):
            return g
    except Exception:
        pass
    md = getattr(g, "model_dump", None)
    if callable(md):
        try:
            return Group(**md())
        except Exception:
            pass
    if isinstance(g, dict):
        return Group(**g)
    return Group(**getattr(g, "__dict__", {}))

def coerce_groups_list(groups_any) -> List[Group]:
    return [coerce_group(g) for g in (groups_any or [])]

def save_survey(s: Survey, name: str):
    ensure_dirs()
    path = SURVEY_DIR / f"{slugify(name)}__{s.id}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(s.model_dump(), f, indent=2)
    return path

def list_surveys():
    ensure_dirs()
    return sorted(SURVEY_DIR.glob("*.json"))

def load_survey_file(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return Survey(**data)

def save_groupset(gs: GroupSet):
    ensure_dirs()
    path = GROUPSET_DIR / f"{slugify(gs.name)}__{gs.id}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(gs.model_dump(), f, indent=2)
    return path

def list_groupsets():
    ensure_dirs()
    return sorted(GROUPSET_DIR.glob("*.json"))

def load_groupset_file(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return GroupSet(**data)
