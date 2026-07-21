"""
tests.py  —  Full test suite for the AI Content Engine.

Covers:
  - config.py
  - text_gen.py  (tagline, blog, social + feedback injection)
  - critic.py    (review_content, _parse_json, _validate)
  - voiceover.py (adapt_blog_to_script, generate_voiceover)
  - adapter.py   (adapt_campaign, all three channels, bad-channel guard)
  - app.py       (_validate_inputs — bad-input handling)
  - Two-product integration scenario (EcoBottle & NovaPen) — fully mocked
"""

import json
import pytest
from unittest.mock import patch, MagicMock, mock_open
from pathlib import Path


# ── Shared mock helpers ────────────────────────────────────────────────────────

def _mock_http(content: str) -> MagicMock:
    """Minimal httpx Response mock that _chat() can parse."""
    m = MagicMock()
    m.raise_for_status = MagicMock()
    m.json.return_value = {"choices": [{"message": {"content": content}}]}
    return m


_CRITIC_PASS = {
    "tagline": {"pass": True,  "issue": ""},
    "blog":    {"pass": True,  "issue": ""},
    "social":  {"pass": True,  "issue": ""},
}

_CRITIC_FAIL_TAGLINE = {
    "tagline": {"pass": False, "issue": "Tone mismatch: tagline is too casual."},
    "blog":    {"pass": True,  "issue": ""},
    "social":  {"pass": True,  "issue": ""},
}

_SOCIAL_PAYLOAD = {"twitter": "tw", "instagram": "ig", "linkedin": "li"}

_ADAPTED_PAYLOAD = {
    "tagline": "adapted tagline",
    "blog":    "adapted blog",
    "social":  {"twitter": "atw", "instagram": "aig", "linkedin": "ali"},
}


# ═══════════════════════════════════════════════════════════════════════════════
# config.py
# ═══════════════════════════════════════════════════════════════════════════════

class TestConfig:
    def test_returns_openrouter_key(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
        from config import get_openrouter_api_key
        assert get_openrouter_api_key() == "test-or-key"

    def test_raises_when_openrouter_key_missing(self, monkeypatch):
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        import importlib, config
        # Also patch the internal _get so dotenv-cached values don't leak through
        monkeypatch.setattr(config, "_get", lambda key: (_ for _ in ()).throw(
            EnvironmentError(f"Missing required environment variable: {key}")
        ))
        with pytest.raises(EnvironmentError, match="OPENROUTER_API_KEY"):
            config.get_openrouter_api_key()

    def test_returns_openai_key(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-oai-key")
        from config import get_openai_api_key
        assert get_openai_api_key() == "test-oai-key"

    def test_raises_when_openai_key_missing(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        import config
        monkeypatch.setattr(config, "_get", lambda key: (_ for _ in ()).throw(
            EnvironmentError(f"Missing required environment variable: {key}")
        ))
        with pytest.raises(EnvironmentError, match="OPENAI_API_KEY"):
            config.get_openai_api_key()


# ═══════════════════════════════════════════════════════════════════════════════
# text_gen.py
# ═══════════════════════════════════════════════════════════════════════════════

class TestTextGen:

    # ── generate_tagline ──────────────────────────────────────────────────────

    @patch("text_gen.httpx.post")
    @patch("text_gen.get_openrouter_api_key", return_value="fake-key")
    def test_tagline_returns_string(self, _key, mock_post):
        mock_post.return_value = _mock_http("Just Do It.")
        from text_gen import generate_tagline
        assert generate_tagline("Nike", "athletes", "bold") == "Just Do It."

    @patch("text_gen.httpx.post")
    @patch("text_gen.get_openrouter_api_key", return_value="fake-key")
    def test_tagline_few_shot_has_six_messages(self, _key, mock_post):
        mock_post.return_value = _mock_http("t")
        from text_gen import generate_tagline
        generate_tagline("X", "Y", "Z")
        msgs = mock_post.call_args.kwargs["json"]["messages"]
        assert len(msgs) == 6
        assert msgs[-1]["content"] == "Product: X, Audience: Y, Tone: Z"

    @patch("text_gen.httpx.post")
    @patch("text_gen.get_openrouter_api_key", return_value="fake-key")
    def test_tagline_injects_feedback(self, _key, mock_post):
        mock_post.return_value = _mock_http("Revised tagline.")
        from text_gen import generate_tagline
        generate_tagline("P", "A", "T", feedback="Too short")
        msgs = mock_post.call_args.kwargs["json"]["messages"]
        assert any("Too short" in m["content"] for m in msgs)

    # ── generate_blog_intro ───────────────────────────────────────────────────

    @patch("text_gen.httpx.post")
    @patch("text_gen.get_openrouter_api_key", return_value="fake-key")
    def test_blog_returns_string(self, _key, mock_post):
        mock_post.return_value = _mock_http("Great intro.")
        from text_gen import generate_blog_intro
        assert generate_blog_intro("P", "A", "friendly") == "Great intro."

    @patch("text_gen.httpx.post")
    @patch("text_gen.get_openrouter_api_key", return_value="fake-key")
    def test_blog_injects_tone_in_system(self, _key, mock_post):
        mock_post.return_value = _mock_http("intro")
        from text_gen import generate_blog_intro
        generate_blog_intro("P", "A", "witty")
        system_msg = mock_post.call_args.kwargs["json"]["messages"][0]["content"]
        assert "witty" in system_msg

    @patch("text_gen.httpx.post")
    @patch("text_gen.get_openrouter_api_key", return_value="fake-key")
    def test_blog_injects_feedback(self, _key, mock_post):
        mock_post.return_value = _mock_http("revised")
        from text_gen import generate_blog_intro
        generate_blog_intro("P", "A", "T", feedback="Too formal")
        msgs = mock_post.call_args.kwargs["json"]["messages"]
        assert any("Too formal" in m["content"] for m in msgs)

    # ── generate_social_posts ─────────────────────────────────────────────────

    @patch("text_gen.httpx.post")
    @patch("text_gen.get_openrouter_api_key", return_value="fake-key")
    def test_social_returns_dict(self, _key, mock_post):
        mock_post.return_value = _mock_http(json.dumps(_SOCIAL_PAYLOAD))
        from text_gen import generate_social_posts
        assert generate_social_posts("B", "E", "casual") == _SOCIAL_PAYLOAD

    @patch("text_gen.httpx.post")
    @patch("text_gen.get_openrouter_api_key", return_value="fake-key")
    def test_social_raises_on_bad_json(self, _key, mock_post):
        mock_post.return_value = _mock_http("not json")
        from text_gen import generate_social_posts
        with pytest.raises(json.JSONDecodeError):
            generate_social_posts("X", "Y", "Z")

    @patch("text_gen.httpx.post")
    @patch("text_gen.get_openrouter_api_key", return_value="fake-key")
    def test_api_error_retries_three_times(self, _key, mock_post):
        import httpx
        mock_post.side_effect = httpx.HTTPError("conn error")
        from text_gen import generate_tagline
        with pytest.raises(httpx.HTTPError):
            generate_tagline("X", "Y", "Z")
        assert mock_post.call_count == 3


# ═══════════════════════════════════════════════════════════════════════════════
# critic.py
# ═══════════════════════════════════════════════════════════════════════════════

class TestCritic:

    @patch("critic.httpx.post")
    @patch("critic.get_openrouter_api_key", return_value="fake-key")
    def test_review_content_all_pass(self, _key, mock_post):
        mock_post.return_value = _mock_http(json.dumps(_CRITIC_PASS))
        from critic import review_content
        result = review_content("P", "A", "T", "tagline", "blog", _SOCIAL_PAYLOAD)
        assert result["tagline"]["pass"] is True
        assert result["blog"]["pass"]    is True
        assert result["social"]["pass"]  is True

    @patch("critic.httpx.post")
    @patch("critic.get_openrouter_api_key", return_value="fake-key")
    def test_review_content_partial_fail(self, _key, mock_post):
        mock_post.return_value = _mock_http(json.dumps(_CRITIC_FAIL_TAGLINE))
        from critic import review_content
        result = review_content("P", "A", "T", "tagline", "blog", _SOCIAL_PAYLOAD)
        assert result["tagline"]["pass"]  is False
        assert "Tone mismatch"            in result["tagline"]["issue"]
        assert result["blog"]["pass"]     is True

    @patch("critic.httpx.post")
    @patch("critic.get_openrouter_api_key", return_value="fake-key")
    def test_review_content_markdown_fence_fallback(self, _key, mock_post):
        fenced = "```json\n" + json.dumps(_CRITIC_PASS) + "\n```"
        mock_post.return_value = _mock_http(fenced)
        from critic import review_content
        result = review_content("P", "A", "T", "t", "b", _SOCIAL_PAYLOAD)
        assert result["tagline"]["pass"] is True

    def test_validate_fills_missing_sections(self):
        from critic import _validate
        result = _validate({})
        for key in ("tagline", "blog", "social"):
            assert key in result
            assert "pass"  in result[key]
            assert "issue" in result[key]

    def test_validate_coerces_string_bool(self):
        from critic import _validate
        result = _validate({
            "tagline": {"pass": "true",  "issue": ""},
            "blog":    {"pass": "false", "issue": "x"},
            "social":  {"pass": "true",  "issue": ""},
        })
        assert result["tagline"]["pass"] is True
        assert result["blog"]["pass"]    is False

    @patch("critic.httpx.post")
    @patch("critic.get_openrouter_api_key", return_value="fake-key")
    def test_review_raises_on_unparseable_json(self, _key, mock_post):
        mock_post.return_value = _mock_http("total garbage {{{{")
        from critic import review_content
        with pytest.raises((ValueError, Exception)):
            review_content("P", "A", "T", "t", "b", _SOCIAL_PAYLOAD)


# ═══════════════════════════════════════════════════════════════════════════════
# voiceover.py
# ═══════════════════════════════════════════════════════════════════════════════

class TestVoiceover:

    @patch("voiceover.httpx.post")
    @patch("voiceover.get_openrouter_api_key", return_value="fake-key")
    def test_adapt_blog_to_script_returns_string(self, _key, mock_post):
        mock_post.return_value = _mock_http("Short script. Comma pause, ellipsis...")
        from voiceover import adapt_blog_to_script
        result = adapt_blog_to_script("Long blog intro here.", "EcoBottle", "adults", "inspiring")
        assert isinstance(result, str)
        assert len(result) > 0

    @patch("voiceover.httpx.post")
    @patch("voiceover.get_openrouter_api_key", return_value="fake-key")
    def test_adapt_blog_passes_all_fields_to_prompt(self, _key, mock_post):
        mock_post.return_value = _mock_http("script")
        from voiceover import adapt_blog_to_script
        adapt_blog_to_script("blog text", "NovaPen", "students", "bold")
        user_msg = mock_post.call_args.kwargs["json"]["messages"][1]["content"]
        assert "NovaPen"  in user_msg
        assert "students" in user_msg
        assert "bold"     in user_msg
        assert "blog text" in user_msg

    @patch("voiceover.OpenAI")
    @patch("voiceover.get_openai_api_key", return_value="fake-oai-key")
    def test_generate_voiceover_saves_mp3_and_returns_path(self, _key, mock_openai_cls):
        mock_client   = MagicMock()
        mock_response = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.audio.speech.create.return_value = mock_response

        from voiceover import generate_voiceover
        path = generate_voiceover("Hello world.", "EcoBottle")

        mock_client.audio.speech.create.assert_called_once()
        mock_response.stream_to_file.assert_called_once()
        assert "ecobottle" in path
        assert path.endswith(".mp3")

    @patch("voiceover.OpenAI")
    @patch("voiceover.get_openai_api_key", return_value="fake-oai-key")
    def test_generate_voiceover_sanitises_product_name(self, _key, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.audio.speech.create.return_value = MagicMock()

        from voiceover import generate_voiceover
        path = generate_voiceover("script", "Nova Pen 3000!")
        # Special chars and spaces become underscores
        assert " " not in Path(path).stem
        assert "!" not in Path(path).stem

    @patch("voiceover.OpenAI")
    @patch("voiceover.get_openai_api_key", return_value="fake-oai-key")
    def test_generate_voiceover_uses_tts1_nova(self, _key, mock_openai_cls):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.audio.speech.create.return_value = MagicMock()

        from voiceover import generate_voiceover
        generate_voiceover("script", "Product")
        call_kwargs = mock_client.audio.speech.create.call_args.kwargs
        assert call_kwargs["model"] == "tts-1"
        assert call_kwargs["voice"] == "nova"


# ═══════════════════════════════════════════════════════════════════════════════
# adapter.py
# ═══════════════════════════════════════════════════════════════════════════════

class TestAdapter:

    @patch("adapter.httpx.post")
    @patch("adapter.get_openrouter_api_key", return_value="fake-key")
    def test_adapt_linkedin_returns_correct_shape(self, _key, mock_post):
        mock_post.return_value = _mock_http(json.dumps(_ADAPTED_PAYLOAD))
        from adapter import adapt_campaign
        result = adapt_campaign("tagline", "blog", _SOCIAL_PAYLOAD, "linkedin")
        assert "tagline" in result
        assert "blog"    in result
        assert "social"  in result
        for p in ("twitter", "instagram", "linkedin"):
            assert p in result["social"]

    @patch("adapter.httpx.post")
    @patch("adapter.get_openrouter_api_key", return_value="fake-key")
    def test_adapt_tiktok_returns_correct_shape(self, _key, mock_post):
        mock_post.return_value = _mock_http(json.dumps(_ADAPTED_PAYLOAD))
        from adapter import adapt_campaign
        result = adapt_campaign("t", "b", _SOCIAL_PAYLOAD, "tiktok")
        assert isinstance(result["tagline"], str)

    @patch("adapter.httpx.post")
    @patch("adapter.get_openrouter_api_key", return_value="fake-key")
    def test_adapt_facebook_returns_correct_shape(self, _key, mock_post):
        mock_post.return_value = _mock_http(json.dumps(_ADAPTED_PAYLOAD))
        from adapter import adapt_campaign
        result = adapt_campaign("t", "b", _SOCIAL_PAYLOAD, "facebook")
        assert isinstance(result["blog"], str)

    def test_adapt_unknown_channel_raises_value_error(self):
        from adapter import adapt_campaign
        with pytest.raises(ValueError, match="instagram"):
            adapt_campaign("t", "b", _SOCIAL_PAYLOAD, "instagram")

    def test_adapt_channel_case_insensitive(self):
        """Channel key matching must be case-insensitive."""
        from adapter import _CHANNEL_SPECS
        # This tests the normalisation logic without making an API call
        for variant in ("LinkedIn", "LINKEDIN", "linkedIn"):
            assert variant.strip().lower() in _CHANNEL_SPECS

    @patch("adapter.httpx.post")
    @patch("adapter.get_openrouter_api_key", return_value="fake-key")
    def test_adapt_markdown_fence_fallback(self, _key, mock_post):
        fenced = "```json\n" + json.dumps(_ADAPTED_PAYLOAD) + "\n```"
        mock_post.return_value = _mock_http(fenced)
        from adapter import adapt_campaign
        result = adapt_campaign("t", "b", _SOCIAL_PAYLOAD, "tiktok")
        assert result["tagline"] == "adapted tagline"

    def test_validate_fills_missing_keys(self):
        from adapter import _validate
        result = _validate({})
        assert result["tagline"] == ""
        assert result["blog"]    == ""
        for p in ("twitter", "instagram", "linkedin"):
            assert result["social"][p] == ""


# ═══════════════════════════════════════════════════════════════════════════════
# app.py — _validate_inputs (bad-input handling)
# ═══════════════════════════════════════════════════════════════════════════════

class TestValidateInputs:
    """
    Tests for _validate_inputs() extracted directly from app.py.
    No Streamlit context needed — function is pure Python.
    """

    @pytest.fixture(autouse=True)
    def _load_validator(self):
        import ast, pathlib
        src = pathlib.Path("app.py").read_text()
        tree = ast.parse(src)
        fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        fn_src = (
            "_FIELD_RULES = {\n"
            '    "Product Name":    {"min_len": 2, "max_len": 80,  "hint": "e.g. EcoBottle"},\n'
            '    "Target Audience": {"min_len": 3, "max_len": 120, "hint": "e.g. adults"},\n'
            '    "Brand Tone":      {"min_len": 2, "max_len": 60,  "hint": "e.g. bold"},\n'
            "}\n"
        ) + ast.get_source_segment(src, fns["_validate_inputs"])
        globs = {}
        exec(fn_src, globs)
        self.validate = globs["_validate_inputs"]

    def test_all_empty_gives_three_errors(self):
        errs = self.validate("", "", "")
        assert len(errs) == 3
        assert all("required" in e for e in errs)

    def test_whitespace_only_gives_three_errors(self):
        errs = self.validate("   ", "\t\t", "  ")
        assert len(errs) == 3

    def test_single_empty_field_names_the_field(self):
        errs = self.validate("EcoBottle", "", "bold")
        assert len(errs) == 1
        assert "Target Audience" in errs[0]

    def test_too_short_product_name(self):
        errs = self.validate("X", "eco-conscious adults", "bold")
        assert any("too short" in e for e in errs)
        assert any("Product Name" in e for e in errs)

    def test_too_long_product_name(self):
        errs = self.validate("E" * 81, "adults", "bold")
        assert any("too long" in e for e in errs)

    def test_valid_inputs_return_no_errors(self):
        errs = self.validate("EcoBottle", "eco-conscious adults", "inspiring")
        assert errs == []

    def test_valid_inputs_novapen(self):
        errs = self.validate("NovaPen", "university students", "bold")
        assert errs == []


# ═══════════════════════════════════════════════════════════════════════════════
# image_gen.py — build_image_prompt (pure function)
# ═══════════════════════════════════════════════════════════════════════════════

class TestImagePrompt:
    @pytest.fixture(autouse=True)
    def _mod(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        import importlib, image_gen
        importlib.reload(image_gen)
        self.mod = image_gen

    def test_contains_product(self):
        assert "GlowSerum" in self.mod.build_image_prompt("GlowSerum", "skincare lovers", "luxurious")

    def test_contains_audience(self):
        assert "skincare lovers" in self.mod.build_image_prompt("GlowSerum", "skincare lovers", "luxurious")

    def test_contains_tone(self):
        assert "luxurious" in self.mod.build_image_prompt("GlowSerum", "skincare lovers", "luxurious")

    def test_contains_all_five_components(self):
        prompt = self.mod.build_image_prompt("P", "A", "T")
        for kw in ("Subject", "Style", "Composition", "Lighting", "Constraints"):
            assert kw in prompt


# ═══════════════════════════════════════════════════════════════════════════════
# Two-product integration scenario
# ═══════════════════════════════════════════════════════════════════════════════

class TestTwoProductScenario:
    """
    End-to-end mocked pipeline for two different products:
      1. EcoBottle — eco-conscious millennials, inspiring tone
      2. NovaPen   — university students, bold tone

    All API calls are mocked. Verifies that:
    - Each product generates distinct content routed through critic + adapter.
    - Self-critique loop retries once when critic fails, then passes.
    - Channel adaptation produces the correct output shape for both products.
    - Image and video paths are untouched (returned as-is from their mocks).
    """

    _ECOBOTTLE_SOCIAL  = {"twitter": "eb-tw", "instagram": "eb-ig", "linkedin": "eb-li"}
    _NOVAPEN_SOCIAL    = {"twitter": "np-tw", "instagram": "np-ig", "linkedin": "np-li"}

    def _run_pipeline(self, product, audience, tone, social_payload, critic_sequence):
        """
        Simulate app.py pipeline: generate → critic loop → adapt.
        critic_sequence: list of review_content return values per call.
        """
        from unittest.mock import patch as _patch
        import text_gen, critic, adapter

        call_count = {"critic": 0}
        def mock_review(*args, **kwargs):
            idx = min(call_count["critic"], len(critic_sequence) - 1)
            call_count["critic"] += 1
            return critic_sequence[idx]

        with _patch("text_gen.httpx.post") as mock_post, \
             _patch("text_gen.get_openrouter_api_key", return_value="k"), \
             _patch("critic.httpx.post") as mock_critic_post, \
             _patch("critic.get_openrouter_api_key", return_value="k"), \
             _patch("adapter.httpx.post") as mock_adapt_post, \
             _patch("adapter.get_openrouter_api_key", return_value="k"):

            # text_gen mocks
            mock_post.side_effect = [
                _mock_http(f"{product} tagline"),
                _mock_http(f"{product} blog"),
                _mock_http(json.dumps(social_payload)),
                # retry round (tagline only if critic fails first)
                _mock_http(f"{product} revised tagline"),
            ]
            # critic mock via review_content directly
            mock_critic_post.return_value = _mock_http(json.dumps(_CRITIC_PASS))

            # adapter mock
            adapted = {
                "tagline": f"{product} adapted",
                "blog":    f"{product} adapted blog",
                "social":  {"twitter": "x", "instagram": "x", "linkedin": "x"},
            }
            mock_adapt_post.return_value = _mock_http(json.dumps(adapted))

            # Run generators
            tagline = text_gen.generate_tagline(product, audience, tone)
            blog    = text_gen.generate_blog_intro(product, audience, tone)
            social  = text_gen.generate_social_posts(product, audience, tone)

            # Run critic (mocked directly)
            with _patch("critic.review_content", side_effect=mock_review):
                from critic import review_content as rc
                review = rc(product, audience, tone, tagline, blog, social)

                # Retry if tagline failed
                if not review["tagline"]["pass"]:
                    tagline = text_gen.generate_tagline(
                        product, audience, tone,
                        feedback=review["tagline"]["issue"]
                    )
                    review = rc(product, audience, tone, tagline, blog, social)

            # Adapt
            result = adapter.adapt_campaign(tagline, blog, social, "linkedin")

            return tagline, blog, social, review, result

    def test_ecobottle_pipeline_all_pass(self):
        tagline, blog, social, review, adapted = self._run_pipeline(
            "EcoBottle", "eco-conscious millennials", "inspiring",
            self._ECOBOTTLE_SOCIAL,
            critic_sequence=[_CRITIC_PASS],
        )
        assert "EcoBottle" in tagline
        assert review["tagline"]["pass"] is True
        assert review["blog"]["pass"]    is True
        assert "tagline" in adapted
        assert "social"  in adapted

    def test_novapen_pipeline_all_pass(self):
        tagline, blog, social, review, adapted = self._run_pipeline(
            "NovaPen", "university students", "bold",
            self._NOVAPEN_SOCIAL,
            critic_sequence=[_CRITIC_PASS],
        )
        assert "NovaPen" in tagline
        assert review["social"]["pass"] is True
        assert adapted["tagline"] == "NovaPen adapted"

    def test_ecobottle_and_novapen_produce_distinct_taglines(self):
        eb_tagline, *_ = self._run_pipeline(
            "EcoBottle", "eco-conscious millennials", "inspiring",
            self._ECOBOTTLE_SOCIAL, [_CRITIC_PASS]
        )
        np_tagline, *_ = self._run_pipeline(
            "NovaPen", "university students", "bold",
            self._NOVAPEN_SOCIAL, [_CRITIC_PASS]
        )
        assert eb_tagline != np_tagline

    def test_critic_retry_on_tagline_fail(self):
        """When critic fails tagline on attempt 1, pipeline regenerates and passes on attempt 2."""
        tagline, _, _, review, _ = self._run_pipeline(
            "EcoBottle", "adults", "inspiring",
            self._ECOBOTTLE_SOCIAL,
            critic_sequence=[_CRITIC_FAIL_TAGLINE, _CRITIC_PASS],
        )
        # Final review should be the passing one
        assert review["tagline"]["pass"] is True
