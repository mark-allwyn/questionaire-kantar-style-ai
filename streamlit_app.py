import asyncio
import json
from uuid import uuid4
from copy import deepcopy

import numpy as np
import pandas as pd
import streamlit as st

from app.config import (
    APP_TITLE,
    DEFAULT_MODEL,
    OPENAI_API_KEY,
    WEB_PROVIDER_ENV,
    DATA_DIR,
    download_df_button,
    download_bytes_button,
    ensure_dirs,
    BING_KEY,
    TAVILY_KEY,
    SERPAPI_KEY,
    make_zip_from_frames,  # fixed: direct import
)
from app.models import Survey, GroupSet, ResponseRecord, RunConfig, Group, Question, AnswerOption
from app.openai_client import OpenAIClient
from app.websearch import WebSearcher
from app.personas import sample_personas
from app.engine import run_simulation_async
from app.weighting import rim_weight
from app.starter import get_starter_survey
from app.library import (
    save_survey,
    list_surveys,
    load_survey_file,
    save_groupset,
    list_groupsets,
    load_groupset_file,
    coerce_groups_list,
)
from app.metrics import augment_with_metrics
from app.exports import (
    build_kantar_dimensions,
    build_kantar_responses,
    build_kantar_respondents,
    build_answer_local,
    build_single_long_table,
)

TUTORIAL_MD = """
# Welcome
Follow the tabs left-to-right:

1) **Library** — Load or start a survey; optionally load a saved Group Set.
2) **Groups** — Ask AI to propose realistic target groups; review & edit; save a Group Set.
3) **Survey** — Add questions. Mark any time-sensitive/factual ones with “Use web tool”.
4) **Agents** — Choose respondents per group, within-group variance, and concurrency.
5) **Run** — Simulate respondents answering the survey (web questions will fetch sources).
6) **Results** — See toplines; view **choice_probability** (likelihood of the *picked* choice).  
   We also keep **top_prob** (decisiveness = highest option probability among all options).
7) **Calibration** — Paste population targets (JSON) and run raking (rim weighting).
8) **Export** — Download Kantar-normalized bundle or a single long table for comparison.

Configuration is read from your `.env` file (no secrets in the Streamlit UI).
"""

GROUP_SCHEMA_HINT = """
{
  "groups": [
    {
      "name": "string",
      "quota_n": 100,
      "demo_spec": {"age_band": "25-34", "region": "UK", "gender": "mixed"},
      "psycho_spec": {"innovator": 0.6, "price_sensitivity": 0.4},
      "behavior_spec": {"purchase_freq": "monthly"},
      "rationale": "why relevant",
      "source_notes": ["short citations or signals"]
    }
  ]
}
"""


async def propose_groups_async(oa: OpenAIClient, topic: str, n_groups: int = 5, country: str = "UK"):
    user = f"""
Topic: {topic}
Country/Market focus: {country}
Please propose {n_groups} realistic, distinct target groups with:
- quota_n (suggested sizes)
- demographic anchors (age_band, region, gender)
- psychographic anchors (innovator, price_sensitivity, brand_loyalty 0-1)
- behavioral markers
- a short rationale and brief source_notes (public signals only)
"""
    js = await oa.json_complete(
        system=(
            "You are a senior insights researcher. Use public, generic market reasoning; "
            "avoid fabricating specific statistics."
        ),
        user=user,
        schema_hint=GROUP_SCHEMA_HINT,
        temperature=0.3,
    )
    out = []
    for i, g in enumerate(js.get("groups", [])[: n_groups]):
        out.append(
            Group(
                id=str(uuid4()),
                name=g.get("name", f"Group {i+1}"),
                quota_n=int(g.get("quota_n", 100)),
                demo_spec=g.get("demo_spec", {}),
                psycho_spec=g.get("psycho_spec", {}),
                behavior_spec=g.get("behavior_spec", {}),
                rationale=g.get("rationale", ""),
                source_notes=g.get("source_notes", []),
            )
        )
    return out


def ensure_session_state():
    if "groups" not in st.session_state:
        st.session_state.groups = []
    if "survey" not in st.session_state:
        st.session_state.survey = Survey(id=str(uuid4()), title="Untitled Survey", description="")
    if "personas" not in st.session_state:
        st.session_state.personas = []
    if "responses" not in st.session_state:
        st.session_state.responses = []
    if "responses_raw" not in st.session_state:
        st.session_state.responses_raw = []  # snapshot for pre-weight version
    if "run_cfg" not in st.session_state:
        st.session_state.run_cfg = RunConfig()
    if "country" not in st.session_state:
        st.session_state.country = "UK"


def main():
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    ensure_session_state()
    ensure_dirs()
    st.title(APP_TITLE)

    tabs = st.tabs(["Tutorial", "Library", "Groups", "Survey", "Agents", "Run", "Results", "Calibration", "Export"])

    # Tutorial
    with tabs[0]:
        st.markdown(TUTORIAL_MD)
        st.text(f"Model: {DEFAULT_MODEL}")
        st.text("OpenAI key present: " + ("yes" if bool(OPENAI_API_KEY) else "no"))
        st.text(f"Library folder: {DATA_DIR.resolve()}")

    # Library
    with tabs[1]:
        st.subheader("Survey and Group Set Library")
        colA, colB = st.columns(2)
        with colA:
            st.markdown("### Save current Survey")
            sname = st.text_input("Survey name", value=st.session_state.survey.title or "My Survey")
            if st.button("Save Survey"):
                path = save_survey(st.session_state.survey, sname)
                st.success(f"Saved survey to {path}")
            st.markdown("### Load a Survey")
            survey_files = list_surveys()
            if survey_files:
                sel = st.selectbox("Pick a saved survey", [str(p.name) for p in survey_files])
                if st.button("Load selected survey"):
                    s = load_survey_file(next(p for p in survey_files if p.name == sel))
                    st.session_state.survey = s
                    st.success(f"Loaded survey: {s.title}")
            else:
                st.info("No saved surveys yet.")
            if st.button("Load starter survey"):
                st.session_state.survey = get_starter_survey()
                st.success("Loaded starter survey into current session.")
        with colB:
            st.markdown("### Load a Group Set")
            gs_files = list_groupsets()
            if gs_files:
                selg = st.selectbox("Pick a saved group set", [str(p.name) for p in gs_files])
                if st.button("Load selected group set"):
                    gs = load_groupset_file(next(p for p in gs_files if p.name == selg))
                    st.session_state.groups = gs.groups
                    st.success(f"Loaded group set: {gs.name}")
            else:
                st.info("No saved group sets yet.")

    # Groups
    with tabs[2]:
        st.subheader("Design target groups (AI-assisted)")
        topic = st.text_input("Topic / Market focus", value=st.session_state.get("topic", "UK lottery players"))
        country = st.text_input("Country/Market", value=st.session_state.get("country", "UK"))
        n_groups = st.slider("How many groups to propose?", 2, 8, 5)
        if st.button("Suggest groups with AI"):
            if not OPENAI_API_KEY:
                st.error("Missing OPENAI_API_KEY.")
            else:
                try:
                    oa = OpenAIClient(OPENAI_API_KEY, DEFAULT_MODEL)
                    with st.spinner("Creating groups. This may take a moment."):
                        loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(loop)
                        groups = loop.run_until_complete(propose_groups_async(oa, topic, n_groups, country))
                        loop.close()
                        st.session_state.groups = groups
                    st.success("Groups proposed. You can edit them below.")
                except Exception as e:
                    st.error(f"OpenAI error: {e}")
        st.session_state.topic = topic
        st.session_state.country = country

        if st.session_state.groups:
            for g in st.session_state.groups:
                with st.expander(f"{g.name} (quota {g.quota_n})", expanded=False):
                    g.name = st.text_input(f"Name ({g.id[:6]})", value=g.name, key=f"name_{g.id}")
                    g.quota_n = st.number_input("Quota N", min_value=1, max_value=10000, value=int(g.quota_n), key=f"quota_{g.id}")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        age_band = st.text_input("Age band", value=str(g.demo_spec.get("age_band", "25-44")), key=f"age_{g.id}")
                        g.demo_spec["age_band"] = age_band
                    with col2:
                        region = st.text_input("Region", value=str(g.demo_spec.get("region", country)), key=f"reg_{g.id}")
                        g.demo_spec["region"] = region
                    with col3:
                        gender = st.text_input("Gender", value=str(g.demo_spec.get("gender", "mixed")), key=f"gen_{g.id}")
                        g.demo_spec["gender"] = gender

                    st.markdown("Psychographic anchors (0-1)")
                    for t in ["price_sensitivity", "brand_loyalty", "risk_aversion", "eco_values", "novelty_seeking", "promo_affinity"]:
                        g.psycho_spec[t] = float(st.slider(t, 0.0, 1.0, float(g.psycho_spec.get(t, 0.5)), 0.01, key=f"psy_{t}_{g.id}"))
                    g.rationale = st.text_area("Rationale", value=g.rationale, key=f"rat_{g.id}")
                    sn = st.text_area("Source notes (one per line)", value="\n".join(g.source_notes), key=f"src_{g.id}")
                    g.source_notes = [x.strip() for x in sn.splitlines() if x.strip()]

            total_quota = sum(g.quota_n for g in st.session_state.groups)
            st.info(f"Total quota across groups: {total_quota}")

            st.markdown("### Save Group Set")
            gname = st.text_input("Group set name", value="Default Group Set", key="gstab_gs_name")
            gdesc = st.text_input("Description", value="", key="gstab_gs_desc")
            if st.button("Save Group Set", key="gstab_gs_save"):
                try:
                    groups_current = coerce_groups_list(st.session_state.groups)
                    gs = GroupSet(id=str(uuid4()), name=gname, description=gdesc, groups=groups_current)
                    path = save_groupset(gs)
                    st.success(f"Saved group set to {path}")
                except Exception as e:
                    st.error(f"Failed to save group set: {e}")

    # Survey
    with tabs[3]:
        st.subheader("Build your questionnaire")
        s: Survey = st.session_state.survey
        s.title = st.text_input("Survey title", value=s.title)
        s.description = st.text_area("Description", value=s.description)

        st.markdown("---")
        st.markdown("### Add a new question")
        with st.form("add_q_form", clear_on_submit=True):
            q_text = st.text_area("Question text")
            q_type = st.selectbox("Type", ["single", "multi", "likert", "open"], index=0)
            construct = st.text_input("Construct tag (optional)")
            needs_web = st.checkbox("Use web tool to answer this question (time-sensitive/factual)")
            randomize = st.checkbox("Randomize options order")
            max_choices = st.number_input("Max choices (multi only)", min_value=1, value=2)

            st.markdown("Kantar metadata (optional)")
            var = st.text_input("Variable code (e.g., Q1_FREQ)")
            var_main = st.text_input("Variable main / theme (e.g., behavior)")
            short_label = st.text_input("Short label (for tables)")
            study = st.text_input("Study (optional)")
            roi = st.text_input("Reason of inclusion (optional)")
            minv = st.text_input("Min value (for scales)", value="")
            maxv = st.text_input("Max value (for scales)", value="")
            attr1 = st.text_input("Attribute_1 (optional)")
            attr2 = st.text_input("Attribute_2 (optional)")

            st.caption("Options (for single/multi/likert). For open, leave empty. One per line as 'code|label|valence'")
            options_raw = st.text_area("Options")

            submitted = st.form_submit_button("Add question")
            if submitted:
                qid = str(uuid4())
                opts = []
                if q_type != "open":
                    for i, line in enumerate(options_raw.splitlines()):
                        line = line.strip()
                        if not line:
                            continue
                        parts = [p.strip() for p in line.split("|")]
                        code = parts[0] if len(parts) > 0 else chr(65 + i)
                        label = parts[1] if len(parts) > 1 else parts[0]
                        valence = float(parts[2]) if len(parts) > 2 else None
                        opts.append(AnswerOption(code=code, label=label, valence=valence))
                q = Question(
                    id=qid,
                    text=q_text,
                    qtype=q_type,
                    construct_tag=construct or None,
                    options=opts,
                    max_choices=int(max_choices) if q_type == "multi" else None,
                    needs_research=bool(needs_web),
                    randomize=bool(randomize),
                    variable=var or None,
                    variable_main=var_main or None,
                    label=short_label or None,
                    study=study or None,
                    reason_of_inclusion=roi or None,
                    min_value=float(minv) if minv.strip() else None,
                    max_value=float(maxv) if maxv.strip() else None,
                    attribute_1=attr1 or None,
                    attribute_2=attr2 or None,
                )
                s.questions.append(q)
                st.success("Question added.")

        st.markdown("---")
        st.markdown("### Current question set")
        if s.questions:
            for idx, q in enumerate(s.questions, start=1):
                with st.expander(f"Q{idx}: {q.text}  ·  {q.qtype}"):
                    st.write(f"Use web: {q.needs_research} | Randomize: {q.randomize} | Construct: {q.construct_tag or '-'}")
                    q.variable = st.text_input("Variable", value=q.variable or "", key=f"var_{q.id}")
                    q.variable_main = st.text_input("Variable main", value=q.variable_main or (q.construct_tag or ""), key=f"varm_{q.id}")
                    q.label = st.text_input("Short label", value=q.label or (q.text[:80] if q.text else ""), key=f"lab_{q.id}")
                    q.study = st.text_input("Study", value=q.study or "", key=f"std_{q.id}")
                    q.reason_of_inclusion = st.text_input("Reason of inclusion", value=q.reason_of_inclusion or "", key=f"roi_{q.id}")
                    c1, c2 = st.columns(2)
                    with c1:
                        mv = st.text_input("Min value", value=str(q.min_value) if q.min_value is not None else "", key=f"min_{q.id}")
                        q.min_value = float(mv) if mv != "" else None
                    with c2:
                        xv = st.text_input("Max value", value=str(q.max_value) if q.max_value is not None else "", key=f"max_{q.id}")
                        q.max_value = float(xv) if xv != "" else None
                    q.attribute_1 = st.text_input("Attribute_1", value=q.attribute_1 or "", key=f"att1_{q.id}") or None
                    q.attribute_2 = st.text_input("Attribute_2", value=q.attribute_2 or "", key=f"att2_{q.id}") or None
                    if q.options:
                        st.table(pd.DataFrame([o.model_dump() for o in q.options]))
                    if st.button("Delete this question", key=f"del_{q.id}"):
                        s.questions = [qq for qq in s.questions if qq.id != q.id]
                        st.experimental_rerun()
        else:
            st.info("No questions yet. Use the form above to add your first one.")

    # Agents
    with tabs[4]:
        st.subheader("Configure synthetic respondents (Agents)")
        st.caption("Groups are the target segments; Agents are the synthetic people inside each group who answer the questionnaire.")
        cfg: RunConfig = st.session_state.run_cfg
        cfg.respondents_per_group = st.slider("Respondents per group", 10, 1000, cfg.respondents_per_group, 10)
        cfg.heterogeneity = st.slider("Heterogeneity (within-group variance)", 0.0, 1.0, cfg.heterogeneity, 0.05)
        cfg.randomness_temperature = st.slider("Randomness temperature (choice noise)", 0.2, 2.0, cfg.randomness_temperature, 0.05)
        cfg.web_enabled = st.checkbox("Enable web research for questions where 'Use web tool' is checked", value=cfg.web_enabled)
        cfg.web_budget_per_question = st.slider("Web results per question (budget)", 1, 5, cfg.web_budget_per_question)
        cfg.max_concurrency = st.slider("Max concurrency", 1, 16, cfg.max_concurrency)
        cfg.seed = st.number_input("Random seed", value=cfg.seed, step=1)
        st.session_state.run_cfg = cfg

        if st.button("Generate personas now"):
            if not st.session_state.groups:
                st.warning("Please create/approve groups first.")
            else:
                np.random.seed(cfg.seed)
                st.session_state.personas = sample_personas(st.session_state.groups, cfg, seed=cfg.seed)
                st.success(f"Generated {len(st.session_state.personas)} personas.")
                st.dataframe(pd.DataFrame([p.model_dump() for p in st.session_state.personas[:10]]))

    # Run
    with tabs[5]:
        st.subheader("Run the simulation")
        if st.button("Start run"):
            if not OPENAI_API_KEY:
                st.error("Missing OPENAI_API_KEY.")
            elif not st.session_state.personas:
                st.error("No personas. Generate in Agents tab.")
            elif not st.session_state.survey.questions:
                st.error("No questions in survey.")
            else:
                oa = OpenAIClient(OPENAI_API_KEY, DEFAULT_MODEL)
                cfg: RunConfig = st.session_state.run_cfg

                # Provider from .env (no st.secrets)
                web = None
                if cfg.web_enabled:
                    provider = WEB_PROVIDER_ENV
                    if provider == "auto":
                        provider = "bing" if BING_KEY else ("tavily" if TAVILY_KEY else ("serpapi" if SERPAPI_KEY else "none"))
                    if provider != "none":
                        try:
                            web = WebSearcher(provider=provider)
                        except Exception as e:
                            st.warning(f"Web search unavailable: {e}")
                            web = None

                total = len(st.session_state.personas) * len(st.session_state.survey.questions)
                prog = st.progress(0.0)
                done = 0
                BATCH = max(20, total // 100)

                def tick(n):
                    nonlocal done
                    done += n
                    if (done % BATCH == 0) or (done >= total):
                        prog.progress(min(1.0, done / max(1, total)))

                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    results = loop.run_until_complete(
                        run_simulation_async(oa, st.session_state.personas, st.session_state.survey, cfg, web, progress_cb=tick)
                    )
                    if web is not None:
                        loop.run_until_complete(web.aclose())
                finally:
                    loop.close()
                st.session_state.responses = results
                st.session_state.responses_raw = []  # clear any stale raw snapshot; fresh run
                st.success(f"Run complete. {len(results)} answers generated.")

        if st.session_state.responses:
            raw_df = pd.DataFrame([r.model_dump() for r in st.session_state.responses])
            aug_df = augment_with_metrics(raw_df, st.session_state.survey)
            st.dataframe(aug_df.head(50))
            download_df_button(aug_df, "Download responses CSV (current state)", "synthetic_survey_responses.csv", key="dl_responses_main")

    # Results
    with tabs[6]:
        st.subheader("Toplines and Crosstabs")
        if not st.session_state.responses:
            st.info("No results yet. Run the simulation first.")
        else:
            raw_df = pd.DataFrame([r.model_dump() for r in st.session_state.responses])
            df = augment_with_metrics(raw_df, st.session_state.survey)

            # Topline for single/likert questions (not multi)
            singles = df[(df.get("is_multi") == False) & df["answer_code"].notna()]
            if not singles.empty:
                survey_qs = st.session_state.survey.questions if "survey" in st.session_state else []
                qmeta = []
                for idx, q in enumerate(survey_qs, start=1):
                    if q.qtype in ("single", "likert"):
                        qmeta.append((q.id, idx, q.text))
                have_resp = set(singles["question_id"].unique().tolist())
                options = [(qid, idx, qtext) for (qid, idx, qtext) in qmeta if qid in have_resp]
                if not options:
                    seen = set()
                    fallback = []
                    for qid in singles["question_id"]:
                        if qid not in seen:
                            seen.add(qid)
                            qtext = singles.loc[singles["question_id"] == qid, "question_text"].iloc[0]
                            fallback.append((qid, len(fallback) + 1, qtext))
                    options = fallback

                selected = st.selectbox(
                    "Select question (single-choice/likert)",
                    options,
                    format_func=lambda t: f"Q{t[1]}: {t[2]}",
                )
                sel_qid, sel_idx, sel_text = selected
                st.markdown(f"**Question Q{sel_idx}:** {sel_text}")

                sub = singles[singles["question_id"] == sel_qid]
                ct = (
                    sub.pivot_table(index="answer_label", values="weight", aggfunc="sum")
                    .sort_values("weight", ascending=False)
                )
                st.bar_chart(ct)
                st.table((ct / ct.sum()).rename(columns={"weight": "share"}))

                # Choice probability summary
                st.markdown("#### Choice probability (mean likelihood of the *picked* option)")
                if "chosen_prob" in sub.columns:
                    prob_summary = (
                        sub[["answer_label", "chosen_prob"]]
                        .groupby("answer_label")
                        .chosen_prob.mean()
                        .sort_values(ascending=False)
                    )
                    st.table(prob_summary.rename("mean_chosen_prob"))

            st.markdown("---")

            # Web-researched verbatims (if any)
            research = df.dropna(subset=["free_text"])
            if not research.empty:
                show = research[["respondent_id", "group_name", "question_text", "free_text", "sources_json"]].copy()
                st.markdown("### Web-researched verbatims (with sources)")
                st.dataframe(show.head(100))

            download_df_button(df, "Download responses CSV (current state)", "synthetic_survey_responses.csv", key="dl_responses_results")

    # Calibration
    with tabs[7]:
        st.subheader("Calibrate to benchmarks (rim weighting)")
        if not st.session_state.responses:
            st.info("No responses yet. Run simulation first.")
        else:
            df_resp = pd.DataFrame([r.model_dump() for r in st.session_state.responses])
            pers_df = (
                pd.DataFrame([p.model_dump() for p in st.session_state.personas])[["id", "gender", "age", "region"]]
                .rename(columns={"id": "respondent_id"})
            )

            def age_band_fn(a: int):
                if a < 25:
                    return "<25"
                if a <= 34:
                    return "25-34"
                if a <= 44:
                    return "35-44"
                if a <= 54:
                    return "45-54"
                return "55+"

            pers_df["age_band"] = pers_df["age"].map(age_band_fn)
            base = df_resp.drop_duplicates("respondent_id")[["respondent_id"]].merge(pers_df, on="respondent_id", how="left")
            st.write("Respondent base for weighting:")
            st.dataframe(base.head(20))

            st.markdown("Targets JSON (column -> {category: share})")
            default_targets = {
                "gender": {"female": 0.5, "male": 0.48, "non-binary": 0.02},
                "age_band": {"<25": 0.15, "25-34": 0.25, "35-44": 0.25, "45-54": 0.2, "55+": 0.15},
            }
            targets_json = st.text_area("Targets JSON", value=json.dumps(default_targets, indent=2))
            try:
                targets = json.loads(targets_json)
            except Exception as e:
                st.error(f"Invalid JSON: {e}")
                targets = None

            c1, c2, c3 = st.columns(3)
            with c1:
                # Take RAW snapshot before raking, if not already taken this run
                take_snapshot = st.checkbox("Snapshot RAW before raking (if not already captured)", value=True)
            with c2:
                run_btn = st.button("Run raking")
            with c3:
                reset_btn = st.button("Reset all weights to 1.0")

            if reset_btn:
                # Reset current responses' weights to 1.0
                df = pd.DataFrame([r.model_dump() for r in st.session_state.responses])
                df["weight"] = 1.0
                st.session_state.responses = [ResponseRecord(**row) for row in df.to_dict(orient="records")]
                st.success("Weights reset to 1.0 for all responses.")

            if targets is not None and run_btn:
                # Take snapshot once (RAW = pre-weight)
                if take_snapshot and not st.session_state.get("responses_raw"):
                    st.session_state.responses_raw = deepcopy(st.session_state.responses)

                w = rim_weight(base, targets)
                weight_map = dict(zip(base["respondent_id"], w))
                df_resp["weight"] = df_resp["respondent_id"].map(weight_map).fillna(1.0)
                st.session_state.responses = [
                    ResponseRecord(**{**row, "weight": float(row["weight"])}) for row in df_resp.to_dict(orient="records")
                ]
                st.success("Weights applied to responses in session.")

                # Weighted download
                augmented_w = augment_with_metrics(
                    pd.DataFrame([r.model_dump() for r in st.session_state.responses]), st.session_state.survey
                )
                download_df_button(
                    augmented_w, "Download WEIGHTED responses CSV", "responses_weighted.csv", key="dl_weighted"
                )

                # RAW (pre-weight) download if snapshot exists
                if st.session_state.get("responses_raw"):
                    augmented_raw = augment_with_metrics(
                        pd.DataFrame([r.model_dump() for r in st.session_state.responses_raw]), st.session_state.survey
                    )
                    download_df_button(
                        augmented_raw, "Download RAW (pre-weight) responses CSV", "responses_raw.csv", key="dl_raw"
                    )

                # Show a small preview table
                st.dataframe(df_resp.head(30))

    # Export
    with tabs[8]:
        st.subheader("Export for Kantar comparison")
        if not st.session_state.responses:
            st.info("No results to export yet. Run a simulation first.")
        else:
            country = st.session_state.get("country", "UK")
            lang = "en"
            raw_df = pd.DataFrame([r.model_dump() for r in st.session_state.responses])
            aug_df = augment_with_metrics(raw_df, st.session_state.survey)

            q_df, qloc_df, ans_df, ans_lookup = build_kantar_dimensions(
                st.session_state.survey, country=country, language=lang
            )
            resp_fact_df = build_kantar_responses(st.session_state.survey, aug_df, ans_lookup)
            respondents_df = build_kantar_respondents(st.session_state.personas, aug_df, country=country)
            ans_local_df = build_answer_local(ans_df, country=country, language=lang)

            bundle = [
                ("Respondents.csv", respondents_df),
                ("Question.csv", q_df),
                ("Questions_Local.csv", qloc_df),
                ("Answer_List.csv", ans_df),
                ("Answer_list_Local.csv", ans_local_df),
                ("Responses.csv", resp_fact_df),
            ]
            zip_bytes = make_zip_from_frames(bundle)

            from datetime import datetime as _dt

            download_bytes_button(
                zip_bytes,
                "Download Kantar-normalized bundle (ZIP)",
                f"kantar_export_{_dt.utcnow().strftime('%Y%m%d')}.zip",
                key="dl_kantar_zip",
            )

            long_df = build_single_long_table(st.session_state.survey, aug_df, country=country)
            st.markdown("Preview — single long table")
            st.dataframe(long_df.head(50))
            download_df_button(
                long_df, "Download single long table CSV", f"kantar_long_{_dt.utcnow().strftime('%Y%m%d')}.csv", key="dl_long_csv"
            )


if __name__ == "__main__":
    main()
