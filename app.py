import streamlit as st
import pandas as pd
import plotly.express as px
from deep_translator import GoogleTranslator
from gtts import gTTS

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hyundai News Intelligence",
    page_icon="🚗",
    layout="wide",
)

CSV_FILE = "Hyundai_news_sentiment.csv"

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    try:
        df = pd.read_csv(CSV_FILE)
        df.columns = [c.strip() for c in df.columns]
        return df
    except FileNotFoundError:
        return None

# ── Hindi TTS helper ──────────────────────────────────────────────────────────
def generate_speech(text: str, idx: int):
    hindi = GoogleTranslator(source="en", target="hi").translate(text)
    fname = f"news_{idx}.mp3"
    gTTS(text=hindi, lang="hi", slow=False).save(fname)
    return fname, hindi

# ── Colour map ────────────────────────────────────────────────────────────────
COLORS = {"Positive": "#4CAF50", "Negative": "#F44336", "Neutral": "#FF9800"}

# ═════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════
st.sidebar.title("🚗 Hyundai News Intelligence")
st.sidebar.markdown("Powered by Transformer Sentiment Analysis")
st.sidebar.divider()

sentiment_filter = st.sidebar.multiselect(
    "Filter by Sentiment",
    options=["Positive", "Negative", "Neutral"],
    default=["Positive", "Negative", "Neutral"],
)

df_raw = load_data()
if df_raw is not None and "Source" in df_raw.columns:
    source_filter = st.sidebar.multiselect(
        "Filter by Source",
        options=sorted(df_raw["Source"].dropna().unique()),
        default=sorted(df_raw["Source"].dropna().unique()),
    )
else:
    source_filter = None

st.sidebar.divider()
st.sidebar.info("Run `hyundainewsarticle.py` then `sentiment.py` to refresh data.")

# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════
st.title("📰 Hyundai News Sentiment Dashboard")

df = load_data()
if df is None:
    st.error("❌ `Hyundai_news_sentiment.csv` not found. Run the scraper + sentiment scripts first.")
    st.stop()

# Apply filters
filtered = df[df["Sentiment"].isin(sentiment_filter)]
if source_filter is not None and "Source" in filtered.columns:
    filtered = filtered[filtered["Source"].isin(source_filter)]

# ─── KPI cards ────────────────────────────────────────────────────────────────
total = len(filtered)
pos = (filtered["Sentiment"] == "Positive").sum()
neg = (filtered["Sentiment"] == "Negative").sum()
neu = (filtered["Sentiment"] == "Neutral").sum()
avg_conf = filtered["Confidence"].mean() if "Confidence" in filtered.columns else None

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("📄 Total Articles", total)
c2.metric("✅ Positive", pos, f"{pos/total*100:.1f}%" if total else "")
c3.metric("❌ Negative", neg, f"{neg/total*100:.1f}%" if total else "")
c4.metric("➖ Neutral",  neu, f"{neu/total*100:.1f}%" if total else "")
if avg_conf is not None:
    c5.metric("🎯 Avg Confidence", f"{avg_conf:.1%}")

st.divider()

# ─── Charts row ───────────────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Sentiment Distribution")
    counts = filtered["Sentiment"].value_counts().reset_index()
    counts.columns = ["Sentiment", "Count"]
    fig_pie = px.pie(
        counts, names="Sentiment", values="Count",
        color="Sentiment",
        color_discrete_map=COLORS,
        hole=0.4,
    )
    fig_pie.update_traces(textinfo="percent+label")
    st.plotly_chart(fig_pie, use_container_width=True)

with col2:
    st.subheader("📈 Sentiment Count (Bar)")
    fig_bar = px.bar(
        counts, x="Sentiment", y="Count",
        color="Sentiment",
        color_discrete_map=COLORS,
        text="Count",
    )
    fig_bar.update_traces(textposition="outside")
    fig_bar.update_layout(showlegend=False, yaxis_title="Articles")
    st.plotly_chart(fig_bar, use_container_width=True)

# ─── Source breakdown ─────────────────────────────────────────────────────────
if "Source" in filtered.columns:
    st.subheader("📰 Sentiment by News Source")
    src_df = (
        filtered.groupby(["Source", "Sentiment"])
        .size()
        .reset_index(name="Count")
    )
    fig_src = px.bar(
        src_df, x="Source", y="Count",
        color="Sentiment", color_discrete_map=COLORS,
        barmode="stack",
        title="Articles per Source coloured by Sentiment",
    )
    fig_src.update_layout(xaxis_tickangle=-35)
    st.plotly_chart(fig_src, use_container_width=True)

# ─── Time trend ───────────────────────────────────────────────────────────────
if "Published_Date" in filtered.columns:
    st.subheader("📅 Sentiment Trend Over Time")
    trend = (
        filtered.groupby(["Published_Date", "Sentiment"])
        .size()
        .reset_index(name="Count")
    )
    fig_trend = px.line(
        trend, x="Published_Date", y="Count",
        color="Sentiment", color_discrete_map=COLORS,
        markers=True,
        title="Daily Sentiment Volume",
    )
    st.plotly_chart(fig_trend, use_container_width=True)

# ─── Confidence distribution ──────────────────────────────────────────────────
if "Confidence" in filtered.columns:
    st.subheader("🎯 Model Confidence Distribution")
    fig_conf = px.histogram(
        filtered, x="Confidence", color="Sentiment",
        color_discrete_map=COLORS, nbins=20,
        barmode="overlay", opacity=0.7,
        title="How confident is the model per sentiment?",
    )
    st.plotly_chart(fig_conf, use_container_width=True)

st.divider()

# ─── News articles table ──────────────────────────────────────────────────────
st.subheader("🗞️ News Articles")

def badge(val):
    palette = {"Positive": "#d4edda", "Negative": "#f8d7da", "Neutral": "#fff3cd"}
    text    = {"Positive": "#155724", "Negative": "#721c24", "Neutral": "#856404"}
    bg = palette.get(val, "#e2e3e5")
    fg = text.get(val, "#383d41")
    return f"background-color:{bg};color:{fg};font-weight:bold"

display_cols = [c for c in ["Title", "Source", "Published_Date", "Sentiment", "Confidence"]
                if c in filtered.columns]
styled = filtered[display_cols].style.map(badge, subset=["Sentiment"])
st.dataframe(styled, use_container_width=True, height=350)

st.divider()

# ─── Hindi TTS ────────────────────────────────────────────────────────────────
st.subheader("🔊 Listen to News in Hindi")
selected_idx = st.selectbox(
    "Choose an article to listen to:",
    options=filtered.index.tolist(),
    format_func=lambda i: filtered.loc[i, "Title"][:80] + "…",
)

if st.button("▶️ Generate Hindi Speech"):
    with st.spinner("Translating & generating audio…"):
        row = filtered.loc[selected_idx]
        audio_file, hindi_text = generate_speech(row["Title"], selected_idx)
        st.success("Done!")
        st.write(f"🗣️ **Hindi:** {hindi_text}")
        st.audio(audio_file, format="audio/mp3")

# ─── Download button ──────────────────────────────────────────────────────────
st.divider()
st.download_button(
    label="⬇️ Download Filtered Data as CSV",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="hyundai_filtered_sentiment.csv",
    mime="text/csv",
)
