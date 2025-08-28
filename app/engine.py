import time
import random
import asyncio
import json
from typing import List, Optional

import numpy as np

from .models import Persona, Question, AnswerOption, ResponseRecord, RunConfig
from .openai_client import OpenAIClient
from .websearch import WebSearcher


# Mapping from construct tag -> weighted influence of persona traits
CONSTRUCT_PRIORS = {
    "brand_affinity": {"brand_loyalty": +1.1, "novelty_seeking": +0.3, "price_sensitivity": -0.4},
    "value_for_money": {"price_sensitivity": +1.2, "promo_affinity": +0.5, "brand_loyalty": -0.2},
    "innovation": {"novelty_seeking": +1.3, "risk_aversion": -0.6},
    "sustainability": {"eco_values": +1.4, "price_sensitivity": -0.2},
}


def softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax with temperature."""
    x = np.array(x, dtype=float) / max(1e-9, temperature)
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def score_option(persona: Persona, option: AnswerOption, construct: Optional[str]) -> float:
    """
    Compute a 'liking score' for an option based on persona traits, the question's construct,
    option valence, and a small gaussian noise term to create within-group variety.
    """
    base = 0.0
    if construct and construct in CONSTRUCT_PRIORS:
        for k, w in CONSTRUCT_PRIORS[construct].items():
            base += w * float(persona.traits.get(k, 0.5) - 0.5)
    if option.valence is not None:
        base += 0.6 * float(option.valence)
    base += np.random.normal(0, 0.15)
    return float(base)


async def answer_question(
    oa: OpenAIClient,
    persona: Persona,
    q: Question,
    web: Optional[WebSearcher],
    cfg: RunConfig,
) -> ResponseRecord:
    """
    Generate one ResponseRecord for (persona, question).
    - single/likert: sample from softmax probabilities; store chosen_prob and top_prob.
    - multi: deterministic top-k; chosen_prob is the mean prob of chosen set; top_prob is max(prob).
    - open: short generative answer (no certainty).
    - needs_research: fetch sources; evidence strength becomes 'confidence'.
    """
    start = time.time()
    options = q.options[:]
    if q.randomize:
        random.shuffle(options)

    # Web-research path
    if q.needs_research and cfg.web_enabled and web is not None:
        sources = []
        results = await web.search(q.text, k=max(1, cfg.web_budget_per_question))
        gathered = []
        for res in results:
            url = res.get("url", "")
            if not url:
                continue
            txt = await web.fetch_text(url)
            if txt:
                gathered.append(txt[:4000])
                sources.append(url)
        context_blob = "\n\n---\n".join(gathered)[:12000]

        if gathered:
            resp_text = await oa.text_complete(
                system="You are a careful research assistant. Read the provided context and answer the question briefly. If uncertain, say so.",
                user=f"Question: {q.text}\n\nSources text (may be partial):\n{context_blob}\n\nAnswer with a short sentence.",
                temperature=0.2,
                max_tokens=150,
            )
            evidence_strength = min(1.0, 0.6 + 0.1 * len(gathered))
        else:
            resp_text = await oa.text_complete(
                system="You are a careful respondent. There is no source context available. Answer briefly based on general knowledge; if uncertain, say so.",
                user=f"Question: {q.text}\nNo sources were retrieved due to a network issue.",
                temperature=0.3,
                max_tokens=120,
            )
            evidence_strength = 0.4

        elapsed = int((time.time() - start) * 1000)
        return ResponseRecord(
            respondent_id=persona.id,
            group_id=persona.group_id,
            group_name=persona.group_name,
            question_id=q.id,
            question_text=q.text,
            free_text=(resp_text or "").strip(),
            is_multi=False,
            # For research questions we use 'confidence' to store evidence strength.
            confidence=float(evidence_strength),
            sources_json=json.dumps(sources),
            time_ms=elapsed,
        )

    # Single-choice / Likert path
    if q.qtype in ("single", "likert") and options:
        scores = [score_option(persona, opt, q.construct_tag) for opt in options]
        probs = softmax(np.array(scores), temperature=max(0.2, cfg.randomness_temperature))

        # Sample a choice (keeps human-like variability)
        pick = int(np.random.choice(len(options), p=probs))

        # Compute decisiveness and chosen probability
        top_idx = int(np.argmax(probs))
        top_prob = float(probs[top_idx])
        chosen_prob = float(probs[pick])

        elapsed = int((time.time() - start) * 1000)
        return ResponseRecord(
            respondent_id=persona.id,
            group_id=persona.group_id,
            group_name=persona.group_name,
            question_id=q.id,
            question_text=q.text,
            answer_code=options[pick].code,
            answer_label=options[pick].label,
            is_multi=False,
            # New richer metrics (ignored if not in model schema)
            chosen_prob=chosen_prob,
            top_prob=top_prob,
            top_answer_code=options[top_idx].code,
            top_answer_label=options[top_idx].label,
            # Back-compat: keep 'confidence' populated with chosen_prob
            time_ms=elapsed,
        )

    # Multi-select path (deterministic top-k)
    if q.qtype == "multi" and options:
        scores = np.array([score_option(persona, opt, q.construct_tag) for opt in options])
        probs = softmax(scores, temperature=max(0.2, cfg.randomness_temperature))

        k = q.max_choices or min(3, len(options))
        chosen_idx = list(np.argsort(-probs)[:k])  # deterministic top-k
        labels = [options[i].label for i in chosen_idx]

        top_idx = int(np.argmax(probs))
        top_prob = float(probs[top_idx])
        chosen_prob = float(np.mean(probs[chosen_idx]))

        elapsed = int((time.time() - start) * 1000)
        return ResponseRecord(
            respondent_id=persona.id,
            group_id=persona.group_id,
            group_name=persona.group_name,
            question_id=q.id,
            question_text=q.text,
            answers_multi=[options[i].code for i in chosen_idx],
            is_multi=True,
            answer_label=", ".join(labels),
            # Rich metrics (ignored if not in model schema)
            chosen_prob=chosen_prob,
            top_prob=top_prob,
            top_answer_code=options[top_idx].code,
            top_answer_label=options[top_idx].label,
            # Back-compat

            time_ms=elapsed,
        )

    # Open-ended path
    if q.qtype == "open":
        text = await oa.text_complete(
            system="You are a respondent in a survey. Answer naturally and briefly.",
            user=f"Persona: {persona.bio}\n\nQuestion: {q.text}\nPlease answer subjectively in 1-3 sentences and include a brief reason.",
            temperature=0.8,
            max_tokens=120,
        )
        elapsed = int((time.time() - start) * 1000)
        return ResponseRecord(
            respondent_id=persona.id,
            group_id=persona.group_id,
            group_name=persona.group_name,
            question_id=q.id,
            question_text=q.text,
            free_text=(text or "").strip(),
            is_multi=False,
            #confidence=None,
            time_ms=elapsed,
        )

    # Fallback (unknown qtype)
    elapsed = int((time.time() - start) * 1000)
    return ResponseRecord(
        respondent_id=persona.id,
        group_id=persona.group_id,
        group_name=persona.group_name,
        question_id=q.id,
        question_text=q.text,
        free_text=(resp_text or "").strip(),
        is_multi=False,
        evidence_strength=float(evidence_strength),     # <-- use this
        sources_json=json.dumps(sources),
        time_ms=elapsed,
    )


async def run_simulation_async(
    oa: OpenAIClient,
    personas: List[Persona],
    survey,
    cfg: RunConfig,
    web: Optional[WebSearcher],
    progress_cb=None,
) -> List[ResponseRecord]:
    """
    Run the full simulation asynchronously with bounded concurrency.
    progress_cb, if provided, is called with +1 per answered item.
    """
    responses: List[ResponseRecord] = []
    sem = asyncio.Semaphore(max(1, cfg.max_concurrency))

    async def run_persona(p: Persona):
        nonlocal responses
        async with sem:
            for q in survey.questions:
                r = await answer_question(oa, p, q, web, cfg)
                responses.append(r)
                if progress_cb:
                    progress_cb(1)

    tasks = [run_persona(p) for p in personas]
    for fut in asyncio.as_completed(tasks):
        await fut
    return responses
