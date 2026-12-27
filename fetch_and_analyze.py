import os
import json
import datetime
import feedparser
from pydantic import BaseModel
from google import genai
from google.genai import types

# --- 1. 定義 Structured Output Schema ---
class BilingualText(BaseModel):
    de: str
    zh: str

class NounItem(BaseModel):
    article: str          # der / die / das
    word: str             # 原型名詞
    plural: str           # 複數型
    zh: str
    example_de: str       # 日常常用短句
    example_zh: str
    is_review: bool = False

class VerbItem(BaseModel):
    infinitive: str       # 原型動詞
    forms: str            # 例：stellt vor · stellte vor · hat vorgestellt
    zh: str
    example_de: str
    example_zh: str
    is_review: bool = False

class AdjectiveItem(BaseModel):
    word: str             # 原型形容詞
    forms: str            # 比較級與最高級
    zh: str
    example_de: str
    example_zh: str
    is_review: bool = False

class ChunkItem(BaseModel):
    de: str
    zh: str
    example_de: str
    example_zh: str
    is_review: bool = False

class ArticleAnalysis(BaseModel):
    title_de: str
    title_zh: str
    summary_de: str
    summary_zh: str
    key_points: list[BilingualText]
    nouns: list[NounItem]
    verbs: list[VerbItem]
    adjectives: list[AdjectiveItem]
    article_sentences: list[BilingualText]
    chunks: list[ChunkItem]


# --- 2. 抓取 SRF 新聞與 Podcast RSS ---
NEWS_RSS = "https://www.srf.ch/news/bnf/rss/1890"  # SRF Schweiz
PODCAST_RSS = "https://www.srf.ch/feed/podcast/sd/68437574-4208-4f48-b55c-888c07232c14.xml"  # SRF heute morgen

def fetch_latest_podcast():
    try:
        feed = feedparser.parse(PODCAST_RSS)
        if not feed.entries:
            return []
        entry = feed.entries[0]
        audio_url = ""
        for link in entry.get("links", []):
            if link.get("type", "").startswith("audio/"):
                audio_url = link.get("href", "")
                break
        if not audio_url:
            return []
        return [{
            "show": "heute morgen",
            "title": entry.get("title", ""),
            "duration": entry.get("itunes_duration", ""),
            "audio_url": audio_url
        }]
    except Exception as e:
        print(f"Podcast fetch error: {e}")
        return []

def fetch_top_news(limit=3):
    feed = feedparser.parse(NEWS_RSS)
    articles = []
    for entry in feed.entries[:limit]:
        articles.append({
            "title": entry.get("title", ""),
            "summary": entry.get("summary", ""),
            "link": entry.get("link", "")
        })
    return articles


# --- 3. 載入與更新單字歷史（去重邏輯） ---
DATA_DIR = "data"
HISTORY_FILE = os.path.join(DATA_DIR, "vocab_history.json")
INDEX_FILE = os.path.join(DATA_DIR, "index.json")

def load_json(path, default):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default

def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def deduplicate_items(items, key_prefix, key_field, history, today_str, min_keep=2):
    fresh = []
    reviews = []
    for item in items:
        lemma = item[key_field].strip()
        hist_key = f"{key_prefix}:{lemma}"
        if hist_key in history:
            history[hist_key]["count"] += 1
            item["is_review"] = True
            reviews.append(item)
        else:
            history[hist_key] = {"first_seen": today_str, "count": 1}
            item["is_review"] = False
            fresh.append(item)

    # 如果新字太少，保留最多 min_keep 個舊字作為複習
    if len(fresh) < min_keep and reviews:
        needed = min_keep - len(fresh)
        fresh.extend(reviews[:needed])
    return fresh


# --- 4. 主程式 ---
def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    today_str = datetime.date.today().isoformat()
    client = genai.Client(api_key=os.environ["Gemini API Key news feed"])

    podcasts = fetch_latest_podcast()
    news_items = fetch_top_news(limit=3)
    vocab_history = load_json(HISTORY_FILE, {})

    analyzed_articles = []

    for idx, news in enumerate(news_items, start=1):
        prompt = f"""
你是一位專業的德文老師，請整理以下這則瑞士 SRF 新聞給母語為繁體中文的學習者。
要求：
1. 提供精簡的德文摘要、繁體中文摘要，以及 2–3 個重點短句（key_points）。
2. 挑選 5–7 個值得學的名詞（nouns）、5–7 個動詞（verbs）、3–4 個形容詞（adjectives）、3–4 個高頻組塊（chunks）。
3. **非常重要**：每個名詞/動詞/形容詞/組塊的 example_de 與 example_zh，請造一個「日常生活最常用、最短且自然的句子」，不要照抄新聞長句。
4. 動詞的 forms 寫法範例：stellt vor · stellte vor · hat vorgestellt。
5. 形容詞的 forms 寫法範例：wichtiger · am wichtigsten（若無比較級留空字串）。
6. article_sentences 則挑選 2–3 個原文裡最有代表性的句子。

新聞標題：{news['title']}
新聞內容摘要：{news['summary']}
"""
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ArticleAnalysis,
                temperature=0.3,
            ),
        )
        data = json.loads(response.text)

        # 本機去重（零 token 消耗）
        data["nouns"] = deduplicate_items(data["nouns"], "N", "word", vocab_history, today_str)
        data["verbs"] = deduplicate_items(data["verbs"], "V", "infinitive", vocab_history, today_str)
        data["adjectives"] = deduplicate_items(data["adjectives"], "A", "word", vocab_history, today_str, min_keep=1)
        data["chunks"] = deduplicate_items(data["chunks"], "C", "de", vocab_history, today_str, min_keep=1)

        article_entry = {
            "id": f"srf-{today_str}-{idx:02d}",
            "category": "Schweiz",
            "source_url": news["link"],
            **data
        }
        analyzed_articles.append(article_entry)

    # 儲存當天 JSON
    daily_output = {
        "date": today_str,
        "podcasts": podcasts,
        "articles": analyzed_articles
    }
    daily_path = os.path.join(DATA_DIR, f"{today_str}.json")
    save_json(daily_path, daily_output)

    # 儲存歷史單字表
    save_json(HISTORY_FILE, vocab_history)

    # 更新日期索引 index.json
    index_list = load_json(INDEX_FILE, [])
    if today_str not in index_list:
        index_list.insert(0, today_str)
        save_json(INDEX_FILE, index_list)

    print(f"成功產出 {daily_path}，目前歷史單字總數：{len(vocab_history)}")

if __name__ == "__main__":
    main()