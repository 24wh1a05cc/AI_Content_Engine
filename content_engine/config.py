import os
from dotenv import load_dotenv

load_dotenv()

def _get(key: str) -> str:
    value = os.getenv(key)
    if not value:
        raise EnvironmentError(f"Missing required environment variable: {key}")
    return value

def get_openrouter_api_key() -> str:
    return _get("OPENROUTER_API_KEY")

def get_openai_api_key() -> str:
    return _get("OPENAI_API_KEY")
