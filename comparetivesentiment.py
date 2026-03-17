import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # non-interactive backend (safe for all environments)

CSV_FILE = "Hyundai_news_sentiment.csv"


def load_sentiment_data(csv_file: str = CSV_FILE) -> pd.DataFrame:
    df = pd.read_csv(csv_file)
    required = {"Title", "Sentiment"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required}")
    return df


def sentiment_distribution(df: pd.DataFrame) -> pd.Series:
    counts = df["Sentiment"].value_counts()
    print("\n📊 Sentiment Distribution:")
    print(counts.to_string())
    pct = (counts / counts.sum() * 100).round(1)
    print("\n📈 Percentage Breakdown:")
    for label, p in pct.items():
        print(f"  {label}: {p}%")
    return counts


def top_articles(df: pd.DataFrame, sentiment: str = "Positive", n: int = 5) -> pd.DataFrame:
    """Return top-N articles by confidence for a given sentiment."""
    subset = df[df["Sentiment"] == sentiment]
    if "Confidence" in df.columns:
        subset = subset.nlargest(n, "Confidence")
    print(f"\n🏆 Top {n} {sentiment} Articles:")
    for _, row in subset.iterrows():
        conf = f" (Confidence: {row['Confidence']:.2%})" if "Confidence" in df.columns else ""
        print(f"  • {row['Title']}{conf}")
    return subset


def source_sentiment_breakdown(df: pd.DataFrame) -> pd.DataFrame | None:
    """Show which sources publish mostly positive vs negative news."""
    if "Source" not in df.columns:
        print("[!] 'Source' column not found — skipping source analysis.")
        return None
    breakdown = df.groupby(["Source", "Sentiment"]).size().unstack(fill_value=0)
    print("\n📰 Sentiment by Source:")
    print(breakdown.to_string())
    return breakdown


def plot_sentiment_pie(counts: pd.Series, save_path: str = "sentiment_distribution.png"):
    colors = {"Positive": "#4CAF50", "Negative": "#F44336", "Neutral": "#FF9800"}
    c = [colors.get(l, "#90A4AE") for l in counts.index]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(counts, labels=counts.index, autopct="%1.1f%%", colors=c,
           startangle=140, wedgeprops={"edgecolor": "white", "linewidth": 1.5})
    ax.set_title("Hyundai News Sentiment Distribution", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"\n[✓] Pie chart saved → {save_path}")
    plt.close()


def plot_sentiment_bar(counts: pd.Series, save_path: str = "sentiment_bar.png"):
    colors = {"Positive": "#4CAF50", "Negative": "#F44336", "Neutral": "#FF9800"}
    c = [colors.get(l, "#90A4AE") for l in counts.index]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(counts.index, counts.values, color=c, edgecolor="white", linewidth=1.2)
    ax.bar_label(bars, padding=3, fontsize=11)
    ax.set_title("Hyundai News — Sentiment Count", fontsize=13, fontweight="bold")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Number of Articles")
    ax.set_ylim(0, counts.max() + 2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"[✓] Bar chart saved → {save_path}")
    plt.close()


if __name__ == "__main__":
    df = load_sentiment_data()
    counts = sentiment_distribution(df)
    top_articles(df, "Positive")
    source_sentiment_breakdown(df)
    plot_sentiment_pie(counts)
    plot_sentiment_bar(counts)
