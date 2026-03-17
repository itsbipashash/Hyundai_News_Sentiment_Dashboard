from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
import pandas as pd
from transformers import pipeline
from deep_translator import GoogleTranslator
from gtts import gTTS
import os

app = FastAPI(
    title="Hyundai News Sentiment API",
    description="Sentiment analysis API powered by DistilBERT transformer.",
    version="2.0.0",
)

CSV_FILE = "Hyundai_news_sentiment.csv"

# ── Load transformer model once at startup ────────────────────────────────────
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    truncation=True,
    max_length=512,
)

LABEL_MAP = {"POSITIVE": "Positive", "NEGATIVE": "Negative"}


def _load_df() -> pd.DataFrame:
    if not os.path.exists(CSV_FILE):
        raise HTTPException(status_code=404, detail="News data not found. Run the scraper first.")
    return pd.read_csv(CSV_FILE)


def _predict(text: str) -> dict:
    result = sentiment_pipeline(text[:512])[0]
    return {
        "sentiment": LABEL_MAP.get(result["label"], "Neutral"),
        "confidence": round(result["score"], 4),
    }


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/", tags=["Info"])
def home():
    return {"message": "Hyundai News Sentiment API v2 — visit /docs for Swagger UI"}


@app.get("/news", tags=["Data"])
def get_news(limit: int = Query(default=10, ge=1, le=100)):
    """Return the latest scraped news articles."""
    df = _load_df()
    return df.head(limit).to_dict(orient="records")


@app.get("/sentiment/all", tags=["Sentiment"])
def sentiment_all():
    """Return all articles with sentiment labels and confidence scores."""
    df = _load_df()
    return df.to_dict(orient="records")


@app.get("/sentiment/summary", tags=["Analytics"])
def sentiment_summary():
    """Return sentiment counts, percentages, and average confidence."""
    df = _load_df()
    counts = df["Sentiment"].value_counts().to_dict()
    total = len(df)
    percentages = {k: round(v / total * 100, 1) for k, v in counts.items()}
    avg_conf = round(df["Confidence"].mean(), 4) if "Confidence" in df.columns else None
    return {
        "total_articles": total,
        "counts": counts,
        "percentages": percentages,
        "avg_confidence": avg_conf,
    }


@app.get("/sentiment/filter", tags=["Analytics"])
def filter_by_sentiment(sentiment: str = Query(..., description="Positive | Negative | Neutral")):
    """Return articles filtered by sentiment label."""
    df = _load_df()
    valid = {"Positive", "Negative", "Neutral"}
    if sentiment not in valid:
        raise HTTPException(status_code=400, detail=f"sentiment must be one of {valid}")
    result = df[df["Sentiment"] == sentiment]
    return {"count": len(result), "articles": result.to_dict(orient="records")}


@app.get("/sentiment/source-breakdown", tags=["Analytics"])
def source_breakdown():
    """Show sentiment distribution per news source."""
    df = _load_df()
    if "Source" not in df.columns:
        raise HTTPException(status_code=400, detail="Source column not available in data.")
    breakdown = (
        df.groupby(["Source", "Sentiment"])
        .size()
        .reset_index(name="count")
        .to_dict(orient="records")
    )
    return breakdown


@app.post("/sentiment/predict", tags=["Sentiment"])
def predict_sentiment(text: str = Query(..., description="Any text to analyse")):
    """Run real-time sentiment prediction on custom text using DistilBERT."""
    return {"text": text, **_predict(text)}


@app.get("/tts/{news_index}", tags=["TTS"])
def text_to_speech(news_index: int):
    """Translate a news headline to Hindi and return an MP3 audio file."""
    df = _load_df()
    if news_index < 0 or news_index >= len(df):
        raise HTTPException(status_code=400, detail=f"Index must be between 0 and {len(df)-1}")
    title = df.iloc[news_index]["Title"]
    hindi = GoogleTranslator(source="en", target="hi").translate(title)
    fname = f"news_{news_index}.mp3"
    gTTS(text=hindi, lang="hi", slow=False).save(fname)
    return FileResponse(fname, media_type="audio/mpeg", filename=fname,
                        headers={"X-Hindi-Text": hindi})
