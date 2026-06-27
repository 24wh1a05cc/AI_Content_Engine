import base64
import httpx
from pathlib import Path
from config import get_openrouter_api_key
from utils import api_retry

_OUTPUT_DIR = Path("generated_assets/images")
_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

_BASE_URL = "https://openrouter.ai/api/v1/images"
_MODEL = "black-forest-labs/flux.2-pro"  # Flux 1.0 successor available on OpenRouter


def build_image_prompt(product: str, audience: str, tone: str) -> str:
    return (
        f"Subject: Hero promotional image for '{product}' targeting {audience}. "
        f"Style: modern, clean, {tone} visual aesthetic. "
        "Composition: centered product with negative space for text overlay. "
        "Lighting: bright, soft studio lighting with subtle shadows. "
        "Constraints: no text, no watermarks, photorealistic quality."
    )


@api_retry
def generate_image(product: str, audience: str, tone: str) -> str:
    prompt = build_image_prompt(product, audience, tone)

    response = httpx.post(
        _BASE_URL,
        headers={
            "Authorization": f"Bearer {get_openrouter_api_key()}",
            "Content-Type": "application/json",
        },
        json={"model": _MODEL, "prompt": prompt, "n": 1, "size": "1024x1024"},
        timeout=120,
    )
    response.raise_for_status()

    data = response.json()["data"][0]
    # OpenRouter returns either b64_json or url
    if "b64_json" in data and data["b64_json"]:
        image_bytes = base64.b64decode(data["b64_json"])
    else:
        image_bytes = httpx.get(data["url"], timeout=60).content

    filename = f"{product.replace(' ', '_').lower()}_hero.png"
    path = _OUTPUT_DIR / filename
    path.write_bytes(image_bytes)
    return str(path)
