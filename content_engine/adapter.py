"""
adapter.py  —  Channel adaptation for generated marketing content.

Rewrites tagline, blog intro, and social posts for a specific target channel
while leaving image and video completely untouched.

Supported channels
──────────────────
  "linkedin"  — LinkedIn B2B: formal, insight-driven, no emoji, professional vocabulary
  "tiktok"    — TikTok Gen-Z: casual, punchy, heavy emoji, trending slang, ultra-short
  "facebook"  — Parents Facebook: warm, conversational, light emoji, trust-building

Public API
──────────
  SUPPORTED_CHANNELS : tuple[str, ...] — the three valid channel keys
  adapt_campaign(tagline, blog, social, channel) -> dict
      Returns {"tagline": str, "blog": str, "social": {"twitter": str, "instagram": str, "linkedin": str}}
"""

import json
import re
import httpx
from config import get_openrouter_api_key
from utils import api_retry

_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
_MODEL    = "openai/gpt-4o-mini"

# ── Supported channels ────────────────────────────────────────────────────────

SUPPORTED_CHANNELS = ("linkedin", "tiktok", "facebook")

# ── Per-channel persona specs ─────────────────────────────────────────────────
#
# Each entry defines exactly what the LLM must do for that channel:
#   label       — human-readable name used in the prompt
#   audience    — who is reading/watching
#   tone        — overall writing tone
#   vocabulary  — word choice guidance
#   emoji       — emoji usage rule
#   extra       — any additional channel-specific rules

_CHANNEL_SPECS: dict[str, dict] = {
    "linkedin": {
        "label":      "LinkedIn (B2B professional)",
        "audience":   "business decision-makers, managers, and industry professionals",
        "tone":       "formal, authoritative, insight-driven",
        "vocabulary": "industry terminology, data-backed claims, avoid slang or colloquialisms",
        "emoji":      "no emoji whatsoever",
        "extra": (
            "Tagline: one crisp value proposition, ≤ 12 words. "
            "Blog: 3 polished sentences, lead with a business insight. "
            "Social posts: each ≤ 200 chars, professional call-to-action, no hashtag spam (max 2 hashtags per post)."
        ),
    },
    "tiktok": {
        "label":      "TikTok (Gen-Z)",
        "audience":   "Gen-Z users aged 16–24 who scroll fast and respond to energy and authenticity",
        "tone":       "casual, hyper-energetic, fun, authentic, slightly chaotic",
        "vocabulary": (
            "Gen-Z slang encouraged (e.g. 'no cap', 'lowkey', 'it's giving', 'slay', 'vibe', 'fr fr'); "
            "short punchy words; sentence fragments are fine"
        ),
        "emoji":      "heavy emoji use — 3 to 6 emoji per piece, placed naturally for emphasis",
        "extra": (
            "Tagline: ≤ 6 words, maximum hype. "
            "Blog: rewrite as a 2-sentence hook — imagine it as an on-screen caption. "
            "Social posts: each ≤ 150 chars, end with 3–4 trending hashtags."
        ),
    },
    "facebook": {
        "label":      "Facebook (Parents)",
        "audience":   "parents aged 28–45 who value family, safety, and trustworthy recommendations",
        "tone":       "warm, friendly, conversational, reassuring, community-focused",
        "vocabulary": (
            "everyday language, relatable parenting references, avoid jargon; "
            "words like 'family', 'safe', 'trusted', 'easy', 'together' resonate well"
        ),
        "emoji":      "light emoji use — 1 to 2 emoji per piece, warm and friendly only (e.g. ❤️ 😊 👨‍👩‍👧)",
        "extra": (
            "Tagline: ≤ 10 words, lead with a family benefit. "
            "Blog: 3 warm sentences, open with a relatable parent moment. "
            "Social posts: each ≤ 250 chars, end with a soft community CTA and 1–2 hashtags."
        ),
    },
}

# ── System prompt template ────────────────────────────────────────────────────

_SYSTEM_TEMPLATE = """\
You are an expert multi-channel content strategist.

Your task is to REWRITE the provided marketing content so it fits perfectly \
on {label}.

Target audience : {audience}
Tone            : {tone}
Vocabulary      : {vocabulary}
Emoji           : {emoji}
Format rules    : {extra}

CRITICAL rules:
  - Preserve the core product message and key benefit — do NOT invent new claims.
  - Do NOT modify any image or video — only rewrite text.
  - Respond with ONLY valid JSON, no markdown fences, no extra text.
  - The JSON must have exactly these keys:
      "tagline" : string
      "blog"    : string
      "social"  : object with keys "twitter", "instagram", "linkedin"
"""

# ── Internal helpers ──────────────────────────────────────────────────────────

@api_retry
def _chat(messages: list[dict]) -> str:
    """OpenRouter chat completion — same pattern as every other module."""
    response = httpx.post(
        _BASE_URL,
        headers={"Authorization": f"Bearer {get_openrouter_api_key()}"},
        json={"model": _MODEL, "messages": messages},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def _parse_json(raw: str) -> dict:
    """
    Parse LLM response as JSON.
    Falls back to extracting JSON from a markdown fence if the model
    wraps its output despite instructions.
    """
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
        if match:
            return json.loads(match.group(1))
        raise ValueError(
            f"adapter: could not parse LLM response as JSON.\nRaw output:\n{raw}"
        )


def _validate(result: dict) -> dict:
    """
    Ensure the returned dict has all required keys.
    Fills safe defaults for anything missing rather than crashing.
    """
    for key in ("tagline", "blog"):
        if key not in result or not isinstance(result[key], str):
            result[key] = ""

    if "social" not in result or not isinstance(result["social"], dict):
        result["social"] = {"twitter": "", "instagram": "", "linkedin": ""}
    else:
        for platform in ("twitter", "instagram", "linkedin"):
            if platform not in result["social"]:
                result["social"][platform] = ""

    return result


# ── Public API ────────────────────────────────────────────────────────────────

def adapt_campaign(
    tagline: str,
    blog: str,
    social: dict,
    channel: str,
) -> dict:
    """
    Rewrite tagline, blog intro, and social posts for a specific channel.

    Image and video are never touched.

    Parameters
    ----------
    tagline : Original tagline string.
    blog    : Original blog introduction string.
    social  : Original social posts dict with keys "twitter", "instagram", "linkedin".
    channel : One of "linkedin", "tiktok", "facebook".
              Case-insensitive. Raises ValueError for unknown channels.

    Returns
    -------
    dict:
        {
          "tagline": str,
          "blog":    str,
          "social":  {"twitter": str, "instagram": str, "linkedin": str}
        }

    Raises
    ------
    ValueError      if channel is not one of the supported channels.
    ValueError      if the LLM response cannot be parsed as JSON.
    httpx.HTTPError if the API call fails after all retries.
    """
    key = channel.strip().lower()
    if key not in _CHANNEL_SPECS:
        raise ValueError(
            f"Unsupported channel: '{channel}'. "
            f"Choose one of: {', '.join(SUPPORTED_CHANNELS)}"
        )

    spec = _CHANNEL_SPECS[key]

    system_prompt = _SYSTEM_TEMPLATE.format(
        label=spec["label"],
        audience=spec["audience"],
        tone=spec["tone"],
        vocabulary=spec["vocabulary"],
        emoji=spec["emoji"],
        extra=spec["extra"],
    )

    # Format the original social posts for the user message
    social_block = "\n".join(
        f"  [{platform.upper()}] {text}"
        for platform, text in social.items()
    )

    user_message = (
        f"Original tagline:\n  {tagline}\n\n"
        f"Original blog introduction:\n  {blog}\n\n"
        f"Original social media posts:\n{social_block}\n\n"
        f"Rewrite all of the above for {spec['label']}."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_message},
    ]

    raw    = _chat(messages)
    result = _parse_json(raw)
    return _validate(result)
