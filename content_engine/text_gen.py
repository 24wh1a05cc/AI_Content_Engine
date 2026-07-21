"""
text_gen.py  —  Content generators (pure generation, no critic logic).

The self-critique loop is handled by app.py, which calls review_content()
after all assets are generated and selectively regenerates only failed ones.

Public API:
    generate_tagline(product, audience, tone, feedback="")    -> str
    generate_blog_intro(product, audience, tone, feedback="") -> str
    generate_social_posts(product, audience, tone, feedback="") -> dict

All three accept an optional `feedback` string.  When supplied it is appended
to the prompt so the LLM knows exactly what to fix on a retry.
"""

import json
import httpx
from config import get_openrouter_api_key
from utils import api_retry

_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
_MODEL = "openai/gpt-4o-mini"


# ── Internal HTTP helper ──────────────────────────────────────────────────────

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


# ── Tagline ───────────────────────────────────────────────────────────────────

def generate_tagline(product: str, audience: str, tone: str, feedback: str = "") -> str:
    """
    Generate a single marketing tagline.

    Parameters
    ----------
    feedback : If non-empty, appended as a revision instruction so the LLM
               knows what failed and what to fix.
    """
    messages = [
        {
            "role": "system",
            "content": "You are a creative copywriter. Reply with only the tagline, no extra text.",
        },
        {"role": "user",      "content": "Product: AquaPure, Audience: health-conscious adults, Tone: inspiring"},
        {"role": "assistant", "content": "Drink Pure. Live Better."},
        {"role": "user",      "content": "Product: SwiftShoes, Audience: runners, Tone: energetic"},
        {"role": "assistant", "content": "Run Fast. Run Free."},
        {"role": "user",      "content": f"Product: {product}, Audience: {audience}, Tone: {tone}"},
    ]
    if feedback:
        messages.append({
            "role": "user",
            "content": (
                f"The previous tagline was rejected for this reason: {feedback}\n"
                "Please write a revised tagline that fixes this issue."
            ),
        })
    return _chat(messages)


# ── Blog introduction ─────────────────────────────────────────────────────────

def generate_blog_intro(product: str, audience: str, tone: str, feedback: str = "") -> str:
    """
    Generate a 3-sentence blog introduction.

    Parameters
    ----------
    feedback : Revision instruction injected when a previous attempt failed.
    """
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
    if feedback:
        messages.append({
            "role": "user",
            "content": (
                f"The previous blog introduction was rejected for this reason: {feedback}\n"
                "Please write a revised version that fixes this issue."
            ),
        })
    return _chat(messages)


# ── Social posts ──────────────────────────────────────────────────────────────

def generate_social_posts(product: str, audience: str, tone: str, feedback: str = "") -> dict:
    """
    Generate social media posts for Twitter, Instagram, and LinkedIn.

    Returns
    -------
    dict with keys "twitter", "instagram", "linkedin".

    Parameters
    ----------
    feedback : Revision instruction injected when a previous attempt failed.
    """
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
    if feedback:
        messages.append({
            "role": "user",
            "content": (
                f"The previous social posts were rejected for this reason: {feedback}\n"
                "Please write revised posts that fix this issue. "
                "Return ONLY valid JSON with keys: twitter, instagram, linkedin."
            ),
        })
    raw = _chat(messages)
    return json.loads(raw)
