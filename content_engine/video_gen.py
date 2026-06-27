import base64
import time
import httpx
from pathlib import Path
from config import get_openrouter_api_key
from utils import api_retry

_OUTPUT_DIR = Path("generated_assets/videos")
_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

_BASE_URL = "https://openrouter.ai/api/v1/videos"
_MODEL = "alibaba/wan-2.6"
_HEADERS = lambda: {
    "Authorization": f"Bearer {get_openrouter_api_key()}",
    "Content-Type": "application/json",
}


def _image_to_data_uri(image_path: str) -> str:
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


@api_retry
def generate_video(image_path: str) -> str:
    data_uri = _image_to_data_uri(image_path)

    # Submit
    payload = {
        "model": _MODEL,
        "prompt": "Smooth cinematic promotional reveal with gentle camera motion.",
        "duration": 5,
        "resolution": "720p",
        "aspect_ratio": "16:9",
        "frame_images": [
            {"type": "image_url", "image_url": {"url": data_uri}, "frame_type": "first_frame"}
        ],
    }
    submit = httpx.post(_BASE_URL, headers=_HEADERS(), json=payload, timeout=30)
    submit.raise_for_status()
    result = submit.json()
    polling_url = result["polling_url"]

    # Poll
    while True:
        time.sleep(15)
        poll = httpx.get(polling_url, headers=_HEADERS(), timeout=30)
        poll.raise_for_status()
        status = poll.json()
        if status["status"] == "completed":
            break
        if status["status"] == "failed":
            raise RuntimeError(f"Video generation failed: {status.get('error', 'unknown')}")

    # Download
    video_url = status["unsigned_urls"][0]
    video_bytes = httpx.get(video_url, headers=_HEADERS(), timeout=120).content

    filename = Path(image_path).stem + "_promo.mp4"
    output_path = _OUTPUT_DIR / filename
    output_path.write_bytes(video_bytes)
    return str(output_path)
