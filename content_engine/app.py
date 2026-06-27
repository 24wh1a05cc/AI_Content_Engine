import streamlit as st
from text_gen import generate_tagline, generate_blog_intro, generate_social_posts
from image_gen import generate_image
from video_gen import generate_video

st.set_page_config(page_title="AI Content Engine", layout="wide")
st.title("AI Content Engine")

with st.sidebar:
    product = st.text_input("Product Name")
    audience = st.text_input("Target Audience")
    tone = st.text_input("Brand Tone")
    generate = st.button("Generate", type="primary", disabled=not (product and audience and tone))

if generate:
    left, right = st.columns(2)
    progress = st.progress(0, text="Starting generation...")

    try:
        progress.progress(10, text="Generating tagline...")
        tagline = generate_tagline(product, audience, tone)

        progress.progress(30, text="Generating blog introduction...")
        blog = generate_blog_intro(product, audience, tone)

        progress.progress(50, text="Generating social media posts...")
        social = generate_social_posts(product, audience, tone)

        progress.progress(65, text="Generating hero image...")
        image_path = generate_image(product, audience, tone)

        progress.progress(85, text="Generating promotional video...")
        video_path = generate_video(image_path)

        progress.progress(100, text="Done!")

        with left:
            st.subheader("Campaign Tagline")
            st.success(tagline)

            st.subheader("Blog Introduction")
            st.write(blog)

            st.subheader("Social Media Posts")
            for platform, post in social.items():
                with st.expander(platform.capitalize()):
                    st.write(post)

        with right:
            st.subheader("Hero Image")
            st.image(image_path, use_container_width=True)

            st.subheader("Promotional Video")
            st.video(video_path)

    except Exception as e:
        progress.empty()
        st.error(f"Content generation failed after 3 attempts: {e}")
