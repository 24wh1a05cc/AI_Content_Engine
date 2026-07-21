"""
critic.py  —  LLM-powered content reviewer.

Evaluates a tagline, blog intro, and social posts for:
  - Tone match
  - Audience relevance
  - Length appropriateness
  - Internal contradictions

Returns a parsed Python dict shaped as:
  {
    "tagline": {"pass": bool, "issue": str},
    "blog":    {"pass": bool, "issue": str},
    "social":  {"pass": bool, "issue": str},
  }

No Streamlit code — pure business logic only.
"""

import json
import re
import httpx
from config import get_openrouter_api_key
from utils import api_retry

_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
_MODEL = "openai/gpt-4o-mini"

# ── System prompt ────────────────────────────────────────────────────────────
_SYSTEM_PROMPT = """You are a strict marketing content reviewer.

You will receive:
  - product name
  - target audience
  - desired tone
  - a tagline
  - a blog introduction (3 sentences)
  - social media posts (twitter, instagram, linkedin)

Review each piece against ALL four criteria:
  1. Tone match      — does the writing style match the desired tone?
  2. Audience fit    — is the language and message right for the target audience?
  3. Length          — tagline ≤ 10 words; blog intro = 2-4 sentences; each social post ≤ 280 chars for Twitter, ≤ 2200 for Instagram, ≤ 700 for LinkedIn.
  4. Contradictions  — does any piece contradict the product name, audience, or tone stated?

Respond with ONLY valid JSON — no markdown fences, no extra text — in this exact shape:
{
  "tagline": {"pass": true,  "issue": ""},
  "blog":    {"pass": false, "issue": "One sentence describing the specific problem."},
  "social":  {"pass": true,  "issue": ""}
}

Rules:
  - "pass" is boolean true if ALL four criteria are satisfied, otherwise false.
  - "issue" is an empty string "" when pass is true.
  - "issue" must name the exact criterion that failed and give a short, actionable fix when pass is false.
  - Never include explanation outside the JSON object."""


# ── Internal HTTP helper ──────────────────────────────────────────────────────

@api_retry
def _chat(messages: list[dict]) -> str:
    """Send a chat completion request and return the raw content string."""
    response = httpx.post(
        _BASE_URL,
        headers={"Authorization": f"Bearer {get_openrouter_api_key()}"},
        json={"model": _MODEL, "messages": messages},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


# ── JSON parser with markdown-fence fallback ──────────────────────────────────

def _parse_json(raw: str) -> dict:
    """
    Parse the LLM response as JSON.
    Falls back to extracting a JSON object from a markdown code block
    in case the model wraps its output despite instructions.
    Raises ValueError if parsing fails completely.
    """
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
        if match:
            return json.loads(match.group(1))
        raise ValueError(
            f"critic: could not parse LLM response as JSON.\nRaw output:\n{raw}"
        )


# ── Schema validator ──────────────────────────────────────────────────────────

_EXPECTED_KEYS = {"tagline", "blog", "social"}
_INNER_KEYS = {"pass", "issue"}


def _validate(result: dict) -> dict:
    """
    Ensure the parsed dict has the required shape.
    Fills in safe defaults for any missing keys rather than crashing.
    """
    for section in _EXPECTED_KEYS:
        if section not in result:
            result[section] = {"pass": False, "issue": "Reviewer returned no data for this section."}
            continue
        inner = result[section]
        if "pass" not in inner:
            inner["pass"] = False
        if "issue" not in inner:
            inner["issue"] = ""
        # Coerce "pass" to bool in case the model returns "true"/"false" strings
        if isinstance(inner["pass"], str):
            inner["pass"] = inner["pass"].lower() == "true"
    return result


# ── Public API ────────────────────────────────────────────────────────────────

def review_content(
    product: str,
    audience: str,
    tone: str,
    tagline: str,
    blog: str,
    social: dict,
) -> dict:
    """
    Evaluate tagline, blog intro, and social posts using an LLM critic.

    Parameters
    ----------
    product  : Product name (e.g. "EcoBottle").
    audience : Target audience (e.g. "eco-conscious millennials").
    tone     : Desired brand tone (e.g. "playful", "professional").
    tagline  : Generated tagline string.
    blog     : Generated blog introduction string.
    social   : Dict with keys "twitter", "instagram", "linkedin".

    Returns
    -------
    dict with the shape:
        {
          "tagline": {"pass": bool, "issue": str},
          "blog":    {"pass": bool, "issue": str},
          "social":  {"pass": bool, "issue": str},
        }

    Raises
    ------
    ValueError      if the LLM response cannot be parsed as valid JSON.
    httpx.HTTPError if the API call fails after all retries.
    """
    # Format the social posts block for the prompt
    social_block = "\n".join(
        f"  [{platform.upper()}] {text}"
        for platform, text in social.items()
    )

    user_message = (
        f"Product: {product}\n"
        f"Target audience: {audience}\n"
        f"Desired tone: {tone}\n\n"
        f"Tagline:\n  {tagline}\n\n"
        f"Blog introduction:\n  {blog}\n\n"
        f"Social media posts:\n{social_block}"
    )

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user",   "content": user_message},
    ]

    raw = _chat(messages)
    result = _parse_json(raw)
    return _validate(result)
