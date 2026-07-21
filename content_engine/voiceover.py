"""
voiceover.py  —  Blog-to-voiceover script adaptation + OpenAI TTS generation.

Two public functions:

    adapt_blog_to_script(blog_intro, product, audience, tone) -> str
        Rewrites a blog introduction into a voiceover-ready script:
        short sentences, comma pauses, ellipsis, no visual references.

    generate_voiceover(script, product) -> str
        Calls the OpenAI TTS API (tts-1 / nova voice), saves the MP3 under
        generated_assets/audio/, and returns the file path.
"""

import re
import httpx
from pathlib import Path
from openai import OpenAI
from config import get_openrouter_api_key, get_openai_api_key
from utils import api_retry

# ── Output directory ──────────────────────────────────────────────────────────
_AUDIO_DIR = Path("generated_assets/audio")
_AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# ── OpenRouter (script rewriting) ─────────────────────────────────────────────
_OR_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
_OR_MODEL    = "openai/gpt-4o-mini"

# ── OpenAI TTS ────────────────────────────────────────────────────────────────
_TTS_MODEL = "tts-1"
_TTS_VOICE = "nova"   # alloy | echo | fable | onyx | nova | shimmer


# ── Script rewriting system prompt ───────────────────────────────────────────
_SCRIPT_SYSTEM = """\
You are a professional voiceover scriptwriter.

Rewrite the provided blog introduction as a voiceover script.
Follow these rules strictly:

1. Short sentences — each sentence must be 10 words or fewer.
2. Comma pauses   — insert a comma wherever the narrator should pause briefly.
3. Ellipsis       — use "..." to signal a longer, dramatic pause before a key point.
4. No visual refs — remove any phrase that only makes sense visually
                    (e.g. "as you can see", "pictured here", "shown below",
                    "in the image", "click here", "watch the video").
5. Conversational — write for the ear, not the eye. Simple words only.
6. Length         — output must be 4–6 sentences. No more.

Return ONLY the voiceover script. No labels, no commentary, no markdown."""


# ── Internal: OpenRouter chat call ────────────────────────────────────────────

@api_retry
def _or_chat(messages: list[dict]) -> str:
    """Send a chat completion via OpenRouter and return the response text."""
    response = httpx.post(
        _OR_BASE_URL,
        headers={"Authorization": f"Bearer {get_openrouter_api_key()}"},
        json={"model": _OR_MODEL, "messages": messages},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


# ── Public: adapt blog to voiceover script ────────────────────────────────────

def adapt_blog_to_script(
    blog_intro: str,
    product: str,
    audience: str,
    tone: str,
) -> str:
    """
    Rewrite a blog introduction into a voiceover-ready script.

    The output uses short sentences, comma pauses, ellipsis for dramatic beats,
    and contains no visual references that would confuse an audio listener.

    Parameters
    ----------
    blog_intro : The raw blog introduction string from generate_blog_intro().
    product    : Product name — used to keep the script on-brand.
    audience   : Target audience — used to keep the tone appropriate.
    tone       : Brand tone (e.g. "playful", "professional", "inspiring").

    Returns
    -------
    str — the voiceover script, ready to pass to generate_voiceover().
    """
    messages = [
        {"role": "system", "content": _SCRIPT_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Product: {product}\n"
                f"Target audience: {audience}\n"
                f"Brand tone: {tone}\n\n"
                f"Blog introduction to rewrite:\n{blog_intro}"
            ),
        },
    ]
    return _or_chat(messages)


# ── Public: generate MP3 via OpenAI TTS ───────────────────────────────────────

@api_retry
def generate_voiceover(script: str, product: str) -> str:
    """
    Convert a voiceover script to speech using the OpenAI TTS API.

    Saves the MP3 file to generated_assets/audio/<product>_voiceover.mp3
    and returns the file path string.

    Parameters
    ----------
    script  : The voiceover script string (output of adapt_blog_to_script()).
    product : Product name — used to build a human-readable filename.

    Returns
    -------
    str — path to the saved MP3 file.

    Raises
    ------
    EnvironmentError  if OPENAI_API_KEY is not set.
    openai.APIError   if the TTS request fails (retried up to 3× by api_retry).
    """
    client = OpenAI(api_key=get_openai_api_key())

    safe_name = re.sub(r"[^\w]", "_", product.lower()).strip("_")
    output_path = _AUDIO_DIR / f"{safe_name}_voiceover.mp3"

    response = client.audio.speech.create(
        model=_TTS_MODEL,
        voice=_TTS_VOICE,
        input=script,
    )
    response.stream_to_file(output_path)

    return str(output_path)
