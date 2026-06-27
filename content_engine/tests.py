import json
import pytest
from unittest.mock import patch, MagicMock


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_chat_response(content: str) -> MagicMock:
    """Build a minimal httpx Response mock that _chat() can parse."""
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": content}}]
    }
    return mock_resp


# ---------------------------------------------------------------------------
# config.py
# ---------------------------------------------------------------------------

class TestConfig:
    def test_returns_key_when_set(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
        from config import get_openrouter_api_key
        assert get_openrouter_api_key() == "test-or-key"

    def test_raises_when_missing(self, monkeypatch):
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        import importlib, config
        importlib.reload(config)
        with pytest.raises(EnvironmentError, match="OPENROUTER_API_KEY"):
            config.get_openrouter_api_key()


# ---------------------------------------------------------------------------
# text_gen.py
# ---------------------------------------------------------------------------

class TestTextGen:
    @patch("text_gen.httpx.post")
    @patch("text_gen.get_openrouter_api_key", return_value="fake-key")
    def test_generate_tagline_returns_string(self, _mock_key, mock_post):
        mock_post.return_value = _mock_chat_response("Just Do It.")
        from text_gen import generate_tagline
        result = generate_tagline("Nike", "athletes", "bold")
        assert result == "Just Do It."

    @patch("text_gen.httpx.post")
    @patch("text_gen.get_openrouter_api_key", return_value="fake-key")
    def test_generate_tagline_uses_few_shot_messages(self, _mock_key, mock_post):
        mock_post.return_value = _mock_chat_response("tagline")
        from text_gen import generate_tagline
        generate_tagline("X", "Y", "Z")
        messages = mock_post.call_args.kwargs["json"]["messages"]
        # system + 2 user/assistant pairs + final user = 6 messages
        assert len(messages) == 6
        assert messages[-1]["content"] == "Product: X, Audience: Y, Tone: Z"

    @patch("text_gen.httpx.post")
    @patch("text_gen.get_openrouter_api_key", return_value="fake-key")
    def test_generate_blog_intro_returns_string(self, _mock_key, mock_post):
        mock_post.return_value = _mock_chat_response("Great blog intro.")
        from text_gen import generate_blog_intro
        result = generate_blog_intro("Product", "Audience", "friendly")
        assert result == "Great blog intro."

    @patch("text_gen.httpx.post")
    @patch("text_gen.get_openrouter_api_key", return_value="fake-key")
    def test_generate_blog_intro_injects_tone(self, _mock_key, mock_post):
        mock_post.return_value = _mock_chat_response("intro")
        from text_gen import generate_blog_intro
        generate_blog_intro("P", "A", "witty")
        system_msg = mock_post.call_args.kwargs["json"]["messages"][0]["content"]
        assert "witty" in system_msg

    @patch("text_gen.httpx.post")
    @patch("text_gen.get_openrouter_api_key", return_value="fake-key")
    def test_generate_social_posts_returns_dict(self, _mock_key, mock_post):
        payload = {"twitter": "tw", "instagram": "ig", "linkedin": "li"}
        mock_post.return_value = _mock_chat_response(json.dumps(payload))
        from text_gen import generate_social_posts
        result = generate_social_posts("Brand", "Everyone", "casual")
        assert result == payload

    @patch("text_gen.httpx.post")
    @patch("text_gen.get_openrouter_api_key", return_value="fake-key")
    def test_generate_social_posts_raises_on_bad_json(self, _mock_key, mock_post):
        mock_post.return_value = _mock_chat_response("not json")
        from text_gen import generate_social_posts
        with pytest.raises(json.JSONDecodeError):
            generate_social_posts("X", "Y", "Z")

    @patch("text_gen.httpx.post")
    @patch("text_gen.get_openrouter_api_key", return_value="fake-key")
    def test_api_error_raises_after_retries(self, _mock_key, mock_post):
        import httpx
        mock_post.side_effect = httpx.HTTPError("connection error")
        from text_gen import generate_tagline
        with pytest.raises(httpx.HTTPError):
            generate_tagline("X", "Y", "Z")
        assert mock_post.call_count == 3


# ---------------------------------------------------------------------------
# image_gen.py — build_image_prompt (pure function, no API needed)
# ---------------------------------------------------------------------------

class TestImagePrompt:
    def test_contains_product(self):
        from image_gen import build_image_prompt
        assert "GlowSerum" in build_image_prompt("GlowSerum", "skincare lovers", "luxurious")

    def test_contains_audience(self):
        from image_gen import build_image_prompt
        assert "skincare lovers" in build_image_prompt("GlowSerum", "skincare lovers", "luxurious")

    def test_contains_tone(self):
        from image_gen import build_image_prompt
        assert "luxurious" in build_image_prompt("GlowSerum", "skincare lovers", "luxurious")

    def test_contains_all_five_components(self):
        from image_gen import build_image_prompt
        prompt = build_image_prompt("P", "A", "T")
        for keyword in ("Subject", "Style", "Composition", "Lighting", "Constraints"):
            assert keyword in prompt
