import json
import httpx
from config import get_openrouter_api_key
from utils import api_retry

_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
_MODEL = "openai/gpt-4o-mini"


@api_retry
def _chat(messages: list[dict]) -> str:
    response = httpx.post(
        _BASE_URL,
        headers={"Authorization": f"Bearer {get_openrouter_api_key()}"},
        json={"model": _MODEL, "messages": messages},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def generate_tagline(product: str, audience: str, tone: str) -> str:
    messages = [
        {"role": "system", "content": "You are a creative copywriter. Reply with only the tagline, no extra text."},
        {"role": "user", "content": "Product: AquaPure, Audience: health-conscious adults, Tone: inspiring"},
        {"role": "assistant", "content": "Drink Pure. Live Better."},
        {"role": "user", "content": "Product: SwiftShoes, Audience: runners, Tone: energetic"},
        {"role": "assistant", "content": "Run Fast. Run Free."},
        {"role": "user", "content": f"Product: {product}, Audience: {audience}, Tone: {tone}"},
    ]
    return _chat(messages)


def generate_blog_intro(product: str, audience: str, tone: str) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                f"You are an expert content strategist writing in a {tone} tone. "
                "Write a compelling 3-sentence blog introduction that hooks the reader immediately."
            ),
        },
        {
            "role": "user",
            "content": f"Write a blog introduction for '{product}' targeting {audience}.",
        },
    ]
    return _chat(messages)


def generate_social_posts(product: str, audience: str, tone: str) -> dict:
    messages = [
        {
            "role": "system",
            "content": (
                "You are a social media expert. "
                "Return ONLY valid JSON with keys: twitter, instagram, linkedin. "
                "Each value is a ready-to-post string. No markdown, no extra text."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Create social media posts for '{product}' targeting {audience} "
                f"in a {tone} tone."
            ),
        },
    ]
    raw = _chat(messages)
    return json.loads(raw)
