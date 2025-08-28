
import os, io, uuid, zipfile, hashlib
from pathlib import Path
from typing import List, Tuple
import pandas as pd
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

APP_TITLE = "AI Survey Simulator"
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Optional web providers via env only
BING_KEY = os.getenv("BING_SUBSCRIPTION_KEY", "")
TAVILY_KEY = os.getenv("TAVILY_API_KEY", "")
SERPAPI_KEY = os.getenv("SERPAPI_API_KEY", "")
WEB_PROVIDER_ENV = os.getenv("WEB_PROVIDER", "auto")  # auto|bing|tavily|serpapi|none

# Library storage
DATA_DIR = Path(os.getenv("SURVEY_DATA_DIR", "./data"))
SURVEY_DIR = DATA_DIR / "surveys"
GROUPSET_DIR = DATA_DIR / "groupsets"

def ensure_dirs():
    SURVEY_DIR.mkdir(parents=True, exist_ok=True)
    GROUPSET_DIR.mkdir(parents=True, exist_ok=True)

def slugify(name: str) -> str:
    allowed = "abcdefghijklmnopqrstuvwxyz0123456789-_"
    s = name.lower().replace(" ", "-")
    return "".join(ch for ch in s if ch in allowed)

def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()

def download_df_button(df: pd.DataFrame, label: str, filename: str, key: str | None = None):
    csv = df.to_csv(index=False).encode("utf-8")
    if key is None:
        key = f"download_{filename}_{uuid.uuid4().hex}"
    st.download_button(label, csv, file_name=filename, mime="text/csv", key=key)

def download_bytes_button(buf: bytes, label: str, filename: str, key: str | None = None):
    if key is None:
        key = f"download_{filename}_{uuid.uuid4().hex}"
    st.download_button(label, buf, file_name=filename, mime="application/zip", key=key)

def make_zip_from_frames(named_frames: List[Tuple[str, pd.DataFrame]]) -> bytes:
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname, df in named_frames:
            data = df.to_csv(index=False).encode("utf-8")
            zf.writestr(fname, data)
    mem.seek(0)
    return mem.read()
