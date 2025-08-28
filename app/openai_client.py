
import json
from typing import Optional, Dict, Any
from openai import AsyncOpenAI

class OpenAIClient:
    def __init__(self, api_key: str, model: str):
        if not api_key:
            raise ValueError("OPENAI_API_KEY env var is missing.")
        self.client = AsyncOpenAI(api_key=api_key)
        self.model = model

    async def json_complete(self, system: str, user: str, schema_hint: Optional[str] = None, temperature: float = 0.2) -> Dict[str, Any]:
        messages = [
            {"role": "system", "content": system + ("Return only valid JSON." if not schema_hint else f"\nReturn only valid JSON matching this schema:\n{schema_hint}")},
            {"role": "user", "content": user},
        ]
        completion = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        content = completion.choices[0].message.content or "{}"
        return json.loads(content)

    async def text_complete(self, system: str, user: str, temperature: float = 0.7, max_tokens: int = 400) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        completion = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return completion.choices[0].message.content or ""
