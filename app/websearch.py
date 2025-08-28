
import asyncio, contextlib, random
from typing import Optional, List, Dict
import httpx
try:
    import trafilatura
except Exception:
    trafilatura = None
from .config import BING_KEY, TAVILY_KEY, SERPAPI_KEY

class WebSearcher:
    def __init__(self, provider: str = "bing"):
        self.provider = provider
        self.aclient: Optional[httpx.AsyncClient] = None

    async def _client(self) -> httpx.AsyncClient:
        if self.aclient is None:
            self.aclient = httpx.AsyncClient(timeout=20)
        return self.aclient

    async def aclose(self):
        with contextlib.suppress(Exception):
            if self.aclient:
                await self.aclient.aclose()
                self.aclient = None

    async def _with_retries(self, func, *, max_retries: int = 4) -> Optional[httpx.Response]:
        delay = 0.5
        for _attempt in range(max_retries):
            try:
                resp = await func()
                resp.raise_for_status()
                return resp
            except httpx.HTTPStatusError as e:
                status = e.response.status_code
                if status == 429:
                    ra = e.response.headers.get("Retry-After")
                    try:
                        sleep_for = float(ra)
                    except Exception:
                        sleep_for = delay
                elif 500 <= status < 600:
                    sleep_for = delay
                else:
                    return None
            except httpx.RequestError:
                sleep_for = delay
            await asyncio.sleep(sleep_for + random.random() * 0.3)
            delay = min(delay * 2, 6.0)
        return None

    async def search(self, query: str, k: int = 5) -> List[Dict[str, str]]:
        c = await self._client()
        try:
            if self.provider == "bing":
                if not BING_KEY:
                    return []
                url = "https://api.bing.microsoft.com/v7.0/search"
                headers = {"Ocp-Apim-Subscription-Key": BING_KEY}
                params = {"q": query, "count": k, "mkt": "en-GB", "textDecorations": False}
                resp = await self._with_retries(lambda: c.get(url, headers=headers, params=params))
                if resp is None:
                    return []
                data = resp.json()
                return [{"title": it.get("name", ""), "url": it.get("url", ""), "snippet": it.get("snippet", "")}
                        for it in data.get("webPages", {}).get("value", [])[:k]]
            elif self.provider == "tavily":
                if not TAVILY_KEY:
                    return []
                url = "https://api.tavily.com/search"
                payload = {"api_key": TAVILY_KEY, "query": query, "max_results": k}
                resp = await self._with_retries(lambda: c.post(url, json=payload))
                if resp is None:
                    return []
                data = resp.json()
                return [{"title": x.get("title", ""), "url": x.get("url", ""), "snippet": x.get("content", "")[:200]}
                        for x in data.get("results", [])]
            elif self.provider == "serpapi":
                if not SERPAPI_KEY:
                    return []
                url = "https://serpapi.com/search.json"
                params = {"engine": "google", "q": query, "api_key": SERPAPI_KEY, "num": k}
                resp = await self._with_retries(lambda: c.get(url, params=params))
                if resp is None:
                    return []
                data = resp.json()
                return [{"title": it.get("title", ""), "url": it.get("link", ""), "snippet": it.get("snippet", "")}
                        for it in data.get("organic_results", [])[:k]]
        except Exception:
            return []
        return []

    async def fetch_text(self, url: str) -> str:
        if trafilatura is None:
            return ""
        c = await self._client()
        try:
            resp = await self._with_retries(lambda: c.get(url))
            if resp is None:
                return ""
            html = resp.text
            text = await asyncio.to_thread(trafilatura.extract, html, include_comments=False, include_tables=False)
            return text or ""
        except Exception:
            return ""
