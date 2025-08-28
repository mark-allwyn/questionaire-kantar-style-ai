
import numpy as np, random
from uuid import uuid4
from typing import List, Dict
from .models import Group, Persona, RunConfig

DEFAULT_TRAITS = [
    "price_sensitivity",
    "brand_loyalty",
    "risk_aversion",
    "eco_values",
    "novelty_seeking",
    "promo_affinity",
]

def sample_personas(groups: List[Group], cfg: RunConfig, seed: int) -> List[Persona]:
    rng = np.random.RandomState(seed)
    personas: List[Persona] = []
    for g in groups:
        n = int(g.quota_n) if cfg.respondents_per_group <= 0 else cfg.respondents_per_group
        age_band = g.demo_spec.get("age_band", "25-44")
        if "-" in age_band:
            try:
                age_low, age_high = [int(x) for x in age_band.split("-")[:2]]
            except Exception:
                age_low, age_high = 25, 44
        else:
            age_low, age_high = 25, 44
        for _ in range(n):
            age = int(rng.randint(age_low, age_high + 1))
            gender = g.demo_spec.get("gender") or random.choice(["female", "male", "non-binary"])
            region = g.demo_spec.get("region", "UK")
            income_band = random.choice(["low", "mid", "high"])
            traits: Dict[str, float] = {}
            for t in DEFAULT_TRAITS:
                base = float(g.psycho_spec.get(t, 0.5))
                noise = rng.normal(0, cfg.heterogeneity * 0.2)
                traits[t] = float(np.clip(base + noise, 0.0, 1.0))
            bio = (
                f"{g.name} persona, {age} in {region}, {income_band} income; values: "
                f"eco={traits['eco_values']:.2f}, brand={traits['brand_loyalty']:.2f}."
            )
            personas.append(
                Persona(
                    id=str(uuid4()),
                    group_id=g.id,
                    group_name=g.name,
                    age=age,
                    region=region,
                    gender=gender,
                    income_band=income_band,
                    traits=traits,
                    bio=bio,
                    web_profile={"prefers_official": traits["risk_aversion"] > 0.6},
                )
            )
    return personas
