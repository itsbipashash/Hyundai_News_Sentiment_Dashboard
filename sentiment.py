from transformers import pipeline
import pandas as pd

# ── Load model once (do NOT reload inside functions) ──────────────────────────
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    truncation=True,
    max_length=512,
)

LABEL_MAP = {"POSITIVE": "Positive", "NEGATIVE": "Negative"}


def get_sentiment(text: str) -> tuple[str, float]:
    """Return (sentiment_label, confidence_score) for a given text."""
    if not text or not text.strip():
        return "Neutral", 0.0
    result = sentiment_pipeline(text[:512])[0]
    label = LABEL_MAP.get(result["label"], "Neutral")
    score = round(result["score"], 4)
    return label, score


def analyze_csv(input_csv: str = "Hyundai_news.csv",
                output_csv: str = "Hyundai_news_sentiment.csv") -> pd.DataFrame:
    """
    Read scraped news CSV, run sentiment analysis on every title,
    and save enriched results to output_csv.
    """
    df = pd.read_csv(input_csv)

    results = df["Title"].apply(lambda t: pd.Series(get_sentiment(str(t)),
                                                     index=["Sentiment", "Confidence"]))
    df = pd.concat([df, results], axis=1)
    df.to_csv(output_csv, index=False)
    print(f"[✓] Sentiment analysis complete → {output_csv}")
    print(df[["Title", "Sentiment", "Confidence"]].to_string(index=False))
    return df


if __name__ == "__main__":
    analyze_csv()
