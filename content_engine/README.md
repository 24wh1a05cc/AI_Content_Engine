# AI Content Engine

Generates campaign taglines, blog introductions, social media posts, hero images, and promotional videos from a product name, target audience, and brand tone.

## Setup

```bash
cd content_engine
pip install -r requirements.txt
cp .env.example .env   # fill in your API keys
```

## Run

```bash
streamlit run app.py
```

## Tests

```bash
pytest tests.py -v
```

## Environment Variables

| Variable | Description |
|---|---|
| `OPENROUTER_API_KEY` | OpenRouter API key (text generation) |
| `OPENAI_API_KEY` | OpenAI API key (image generation) |
| `RUNWAY_API_KEY` | Runway API key (video generation) |
