import requests
from bs4 import BeautifulSoup
import csv
from datetime import datetime

QUERY = "Hyundai"
MAX_ARTICLES = 30  # increased from 10
URL = f"https://news.google.com/rss/search?q={QUERY}&hl=en-IN&gl=IN&ceid=IN:en"

def scrape_hyundai_news(output_csv: str = "Hyundai_news.csv") -> list[dict]:
    """Scrape Hyundai news from Google RSS and save with timestamp + source."""
    response = requests.get(URL, timeout=10)
    if response.status_code != 200:
        print(f"[✗] Failed to fetch news. Status: {response.status_code}")
        return []

    soup = BeautifulSoup(response.content, "xml")
    items = soup.find_all("item")[:MAX_ARTICLES]

    news_data = []
    for item in items:
        title = item.title.text.strip()
        link = item.link.text.strip() if item.link else ""

        # Extract source (everything after " - " at end of title)
        source = title.split(" - ")[-1] if " - " in title else "Unknown"
        clean_title = " - ".join(title.split(" - ")[:-1]) if " - " in title else title

        # Published date from RSS (fallback to now)
        pub_date_raw = item.pubDate.text if item.pubDate else None
        try:
            pub_date = datetime.strptime(pub_date_raw, "%a, %d %b %Y %H:%M:%S %Z").strftime("%Y-%m-%d")
        except Exception:
            pub_date = datetime.now().strftime("%Y-%m-%d")

        news_data.append({
            "Title": clean_title,
            "Source": source,
            "Published_Date": pub_date,
            "Link": link,
        })

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Title", "Source", "Published_Date", "Link"])
        writer.writeheader()
        writer.writerows(news_data)

    print(f"[✓] Scraped {len(news_data)} articles → {output_csv}")
    return news_data


if __name__ == "__main__":
    scrape_hyundai_news()
