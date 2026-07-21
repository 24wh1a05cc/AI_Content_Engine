"""
app.py  —  AI Content Engine  (Streamlit UI)

Pipeline
────────
1.  Generate tagline, blog intro, social posts
2.  Critic loop  — review_content() → selectively regenerate failed assets
    (max MAX_RETRIES = 2 per asset)
3.  Generate hero image  (no critic, no retry)
4.  Generate promo video (no critic, no retry)
5.  Adapt blog → voiceover script → MP3
6.  Channel adaptation via adapter.adapt_campaign()

Layout
──────
[left column]              [right column]
  Campaign Tagline           Hero Image
  Blog Introduction          Promotional Video
  Social Media Posts

── below, full-width, in expanders ──────────────────────────────────
  🧠 Critic Verdict
  🎙️ Voiceover Player
  📡 Channel Adaptation  (dropdown → Adapted Content Preview)
"""

import streamlit as st
from text_gen    import generate_tagline, generate_blog_intro, generate_social_posts
from image_gen   import generate_image
from video_gen   import generate_video
from critic      import review_content
from voiceover   import adapt_blog_to_script, generate_voiceover
from adapter     import adapt_campaign, SUPPORTED_CHANNELS

MAX_RETRIES = 2

# Human-readable labels for the channel dropdown
_CHANNEL_LABELS = {
    "linkedin": "💼 LinkedIn — B2B Professional",
    "tiktok":   "🎵 TikTok — Gen-Z",
    "facebook": "👨‍👩‍👧 Facebook — Parents",
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def _critic_icon(passed: bool) -> str:
    return "✅" if passed else "⚠️"


def _show_critic_verdict(review: dict) -> None:
    """
    Render the full critic verdict inside an expander.
    One row per content section — icon, label, issue text if failed.
    """
    with st.expander("🧠 Critic Verdict", expanded=False):
        for section_key, label in [
            ("tagline", "Tagline"),
            ("blog",    "Blog Introduction"),
            ("social",  "Social Posts"),
        ]:
            sec    = review.get(section_key, {})
            passed = sec.get("pass", False)
            issue  = sec.get("issue", "")
            icon   = _critic_icon(passed)

            if passed:
                st.success(f"{icon} **{label}** — passed all criteria")
            else:
                st.warning(
                    f"{icon} **{label}** — critic not satisfied after {MAX_RETRIES} retries\n\n"
                    f"Issue: {issue}"
                )


def _show_voiceover(script: str, audio_path: str) -> None:
    """Render voiceover script and audio player inside an expander."""
    with st.expander("🎙️ Voiceover Player", expanded=False):
        st.caption("Voiceover script")
        st.info(script)
        st.audio(audio_path)


def _show_channel_adaptation(tagline: str, blog: str, social: dict) -> None:
    """
    Render channel dropdown + adapted content preview inside an expander.
    Adaptation is triggered on demand when the user picks a channel;
    it is NOT run during the main generation pipeline.
    """
    with st.expander("📡 Channel Adaptation", expanded=False):
        channel_label = st.selectbox(
            "Adapt content for channel",
            options=list(_CHANNEL_LABELS.values()),
            index=0,
            key="channel_select",
        )
        # Map label back to key
        channel_key = {v: k for k, v in _CHANNEL_LABELS.items()}[channel_label]

        if st.button("Adapt", key="adapt_btn"):
            with st.spinner(f"Adapting for {channel_label}…"):
                try:
                    adapted = adapt_campaign(tagline, blog, social, channel_key)
                    _show_adapted_preview(adapted, channel_label)
                    # Cache result so it survives reruns within the same session
                    st.session_state["adapted"]       = adapted
                    st.session_state["adapted_label"] = channel_label
                except Exception as e:
                    st.error(f"Channel adaptation failed: {e}")

        # Re-display cached result without re-running the API
        elif "adapted" in st.session_state:
            _show_adapted_preview(
                st.session_state["adapted"],
                st.session_state.get("adapted_label", channel_label),
            )


def _show_adapted_preview(adapted: dict, channel_label: str) -> None:
    """Render the three adapted content pieces."""
    st.markdown(f"**Adapted for {channel_label}**")
    st.divider()

    st.markdown("**Tagline**")
    st.success(adapted.get("tagline", ""))

    st.markdown("**Blog Introduction**")
    st.write(adapted.get("blog", ""))

    st.markdown("**Social Posts**")
    for platform, post in adapted.get("social", {}).items():
        with st.expander(platform.capitalize(), expanded=False):
            st.write(post)


# ── Input validation ──────────────────────────────────────────────────────────

_FIELD_RULES = {
    "Product Name":    {"min_len": 2,  "max_len": 80,
                        "hint": "e.g. EcoBottle, SwiftShoes, GlowSerum"},
    "Target Audience": {"min_len": 3,  "max_len": 120,
                        "hint": "e.g. health-conscious adults, Gen-Z gamers"},
    "Brand Tone":      {"min_len": 2,  "max_len": 60,
                        "hint": "e.g. playful, professional, bold, inspiring"},
}


def _validate_inputs(product: str, audience: str, tone: str) -> list[str]:
    """
    Return a list of user-friendly error strings.
    Empty list means all inputs are valid.
    Checks: not empty/whitespace-only, minimum length, maximum length.
    """
    errors: list[str] = []
    fields = {
        "Product Name":    product,
        "Target Audience": audience,
        "Brand Tone":      tone,
    }
    for name, value in fields.items():
        stripped = value.strip()
        rules    = _FIELD_RULES[name]

        if not stripped:
            errors.append(f"**{name}** is required — please fill this in.")
            continue
        if len(stripped) < rules["min_len"]:
            errors.append(
                f"**{name}** is too short "
                f"(minimum {rules['min_len']} characters). {rules['hint']}."
            )
        if len(stripped) > rules["max_len"]:
            errors.append(
                f"**{name}** is too long "
                f"(maximum {rules['max_len']} characters)."
            )

    return errors


# ── Sidebar ────────────────────────────────────────────────────────────────────

st.set_page_config(page_title="AI Content Engine", layout="wide")
st.title("AI Content Engine")

with st.sidebar:
    product  = st.text_input("Product Name",    placeholder="e.g. EcoBottle")
    audience = st.text_input("Target Audience", placeholder="e.g. health-conscious adults")
    tone     = st.text_input("Brand Tone",      placeholder="e.g. playful, bold, inspiring")

    # Per-field inline hints — shown as soon as the field is non-empty but invalid
    for field_name, value, hint in [
        ("Product Name",    product,  _FIELD_RULES["Product Name"]["hint"]),
        ("Target Audience", audience, _FIELD_RULES["Target Audience"]["hint"]),
        ("Brand Tone",      tone,     _FIELD_RULES["Brand Tone"]["hint"]),
    ]:
        stripped = value.strip()
        if stripped and len(stripped) < _FIELD_RULES[field_name]["min_len"]:
            st.caption(f"⚠️ {field_name} too short — {hint}.")

    go = st.button(
        "Generate",
        type="primary",
        disabled=not (product.strip() and audience.strip() and tone.strip()),
    )


# ── Main pipeline ──────────────────────────────────────────────────────────────

if go:
    # Clear any previous adaptation when regenerating
    st.session_state.pop("adapted",       None)
    st.session_state.pop("adapted_label", None)

    # ── Validation gate — no API call is made if this fails ────────────────
    errors = _validate_inputs(product, audience, tone)
    if errors:
        for msg in errors:
            st.error(f"🚫 {msg}")
        st.stop()   # hard-stop: nothing below this line executes

    progress = st.progress(0, text="Starting generation…")

    try:
        # ── 1. Initial text generation ─────────────────────────────────────────
        progress.progress(5, text="Generating tagline…")
        tagline = generate_tagline(product, audience, tone)

        progress.progress(12, text="Generating blog introduction…")
        blog = generate_blog_intro(product, audience, tone)

        progress.progress(20, text="Generating social media posts…")
        social = generate_social_posts(product, audience, tone)

        # ── 2. Critic loop — selective regeneration ────────────────────────────
        review = {}

        for attempt in range(MAX_RETRIES + 1):
            progress.progress(
                25 + attempt * 8,
                text=f"Critic review (attempt {attempt + 1} of {MAX_RETRIES + 1})…",
            )

            review = review_content(
                product=product, audience=audience, tone=tone,
                tagline=tagline, blog=blog, social=social,
            )

            tagline_ok = review["tagline"]["pass"]
            blog_ok    = review["blog"]["pass"]
            social_ok  = review["social"]["pass"]

            if tagline_ok and blog_ok and social_ok:
                break
            if attempt == MAX_RETRIES:
                break

            if not tagline_ok:
                progress.progress(25 + attempt * 8 + 2, text=f"Regenerating tagline (retry {attempt + 1})…")
                tagline = generate_tagline(product, audience, tone,
                                           feedback=review["tagline"]["issue"])
            if not blog_ok:
                progress.progress(25 + attempt * 8 + 4, text=f"Regenerating blog intro (retry {attempt + 1})…")
                blog = generate_blog_intro(product, audience, tone,
                                           feedback=review["blog"]["issue"])
            if not social_ok:
                progress.progress(25 + attempt * 8 + 6, text=f"Regenerating social posts (retry {attempt + 1})…")
                social = generate_social_posts(product, audience, tone,
                                               feedback=review["social"]["issue"])

        # ── 3. Hero image ──────────────────────────────────────────────────────
        progress.progress(55, text="Generating hero image…")
        image_path = generate_image(product, audience, tone)

        # ── 4. Promo video ─────────────────────────────────────────────────────
        progress.progress(70, text="Generating promotional video…")
        video_path = generate_video(image_path)

        # ── 5. Voiceover ───────────────────────────────────────────────────────
        progress.progress(85, text="Adapting blog to voiceover script…")
        vo_script = adapt_blog_to_script(blog, product, audience, tone)

        progress.progress(92, text="Generating voiceover MP3…")
        audio_path = generate_voiceover(vo_script, product)

        progress.progress(100, text="Done!")

        # ══════════════════════════════════════════════════════════════════════
        # DISPLAY
        # ══════════════════════════════════════════════════════════════════════

        # ── Existing layout: two columns ───────────────────────────────────────
        left, right = st.columns(2)

        with left:
            st.subheader("Campaign Tagline")
            st.success(tagline)

            st.subheader("Blog Introduction")
            st.write(blog)

            st.subheader("Social Media Posts")
            for platform, post in social.items():
                with st.expander(platform.capitalize(), expanded=False):
                    st.write(post)

        with right:
            st.subheader("Hero Image")
            st.image(image_path, use_container_width=True)

            st.subheader("Promotional Video")
            st.video(video_path)

        # ── New sections: full-width expanders below the columns ───────────────
        st.divider()

        _show_critic_verdict(review)
        _show_voiceover(vo_script, audio_path)
        _show_channel_adaptation(tagline, blog, social)

    except Exception as e:
        progress.empty()
        st.error(f"Content generation failed after 3 attempts: {e}")
