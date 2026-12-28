import os
import json
import time
import datetime
import urllib.request
import feedparser
from bs4 import BeautifulSoup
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
PODCAST_RSS = "https://www.srf.ch/feed/podcast/sd/179ababb-4b36-40b2-951d-92d5c207fe9f.xml"
HEADERS = {"User-Agent": "Mozilla/5.0"}

def fetch_latest_podcast():
    try:
        req = urllib.request.Request(PODCAST_RSS, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=10) as resp:
            xml_data = resp.read()
        feed = feedparser.parse(xml_data)
        print(f"Podcast entries found: {len(feed.entries)}")
        if not feed.entries:
            return []
        entry = feed.entries[0]
        audio_url = ""

        # 優先檢查 enclosures（標準 Podcast RSS 格式）
        for enc in entry.get("enclosures", []):
            url = enc.get("href") or enc.get("url", "")
            if url:
                audio_url = url
                break

        # 備援檢查 links
        if not audio_url:
            for link in entry.get("links", []):
                href = link.get("href", "")
                if link.get("type", "").startswith("audio/") or href.endswith(".mp3"):
                    audio_url = href
                    break

        print(f"Podcast audio_url: {audio_url}")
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

def fetch_article_full_text(url, max_chars=3500):
    """抓 SRF 新聞原文段落，讓 LLM 有完整內文可以挑經典用法與句子"""
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        soup = BeautifulSoup(html, "html.parser")
        paragraphs = [
            p.get_text(" ", strip=True)
            for p in soup.find_all("p")
            if len(p.get_text(strip=True)) > 40
        ]
        full_text = "\n".join(paragraphs)
        return full_text[:max_chars]
    except Exception as e:
        print(f"Article fetch error ({url}): {e}")
        return ""

def fetch_top_news(limit=3):
    feed = feedparser.parse(NEWS_RSS)
    articles = []
    for entry in feed.entries[:limit]:
        link = entry.get("link", "")
        full_text = fetch_article_full_text(link)
        articles.append({
            "title": entry.get("title", ""),
            "summary": entry.get("summary", ""),
            "full_text": full_text or entry.get("summary", ""),
            "link": link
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

    if len(fresh) < min_keep and reviews:
        needed = min_keep - len(fresh)
        fresh.extend(reviews[:needed])
    return fresh


# --- 4. 主程式 ---
SYSTEM_INSTRUCTION = """你是一位專業的德文老師，服務的學生母語是台灣繁體中文，德文程度約在 B1–B2，目標是透過瑞士 SRF 新聞學習「新聞經典用字、道地句型與高頻組塊」。

【語言硬性規定】
1. 所有中文欄位（包含 zh、summary_zh、example_zh、title_zh）**必須 100% 使用台灣繁體中文**。
2. 嚴格禁止出現任何簡體字（例如不可出現：信息、视频、通过、实现、经济、讨论、发展、认为、影响、提供、针对、相关、问题、变化、提高、应该、已经、这里、这个、们、个、与、为、对、会、来、说、这、学、读、听）。
3. 詞彙請用台灣習慣用語（例如：「資訊」而非「信息」、「透過」而非「通过」）。"""

def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "找不到 GEMINI_API_KEY！請確認環境變數或 GitHub Secret 已設定。"
        )

    os.makedirs(DATA_DIR, exist_ok=True)
    today_str = datetime.date.today().isoformat()
    client = genai.Client(api_key=api_key)

    podcasts = fetch_latest_podcast()
    news_items = fetch_top_news(limit=3)
    vocab_history = load_json(HISTORY_FILE, {})

    candidate_models = [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash",
    ]
    
    analyzed_articles = []

    for idx, news in enumerate(news_items, start=1):
        prompt = f"""
請深入閱讀以下這則瑞士 SRF 新聞原文，整理成適合 B1–B2 進階學習者的筆記：

【內容要求】
1. **摘要與重點**：提供精準的德文摘要（summary_de）、台灣繁體中文摘要（summary_zh），以及 3 個核心重點短句（key_points）。
2. **挑選進階且經典的詞彙**（**避開 A1/A2 過於基礎的字**，如 machen, gehen, groß, Jahr, Land, Mensch 等）：
   - `nouns`：5–7 個「新聞主題核心、具代表性的 B2–C1 名詞」（含定冠詞 der/die/das 與複數型）。
   - `verbs`：5–7 個「新聞高頻、具搭配價值的動詞」（forms 格式：`stellt vor · stellte vor · hat vorgestellt`）。
   - `adjectives`：3–4 個「有表達力、新聞常出現的形容詞」（forms 格式：`wichtiger · am wichtigsten`，無比較級則留空）。
   - `chunks`：4–5 個「可以直接套用在口說或討論此主題的高頻組塊 / Nomen-Verb-Verbindungen」（例如：`zur Verfügung stehen`, `Kritik an etw. üben`, `eine Rolle spielen`）。
3. **例句區分**：
   - 每個單字／動詞／形容詞／組塊的 `example_de` 與 `example_zh`：請造一個**「簡短、自然、日常生活或職場討論最常用的句子」**，讓人可以直接背下來用。
4. **原文經典句子 (`article_sentences`)**：
   - 請從下方「新聞原文」中**原封不動挑選 3–5 個最有代表性、包含道地德文用法或經典結構的句子**，並附上準確的台灣繁體中文翻譯。

新聞標題：{news['title']}
新聞原文：
{news['full_text']}
"""
        response = None
        last_err = None

        for model_name in candidate_models:
            try:
                print(f"[{idx}/{len(news_items)}] 嘗試使用模型：{model_name}")
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        response_mime_type="application/json",
                        response_schema=ArticleAnalysis,
                        temperature=0.3,
                    ),
                )
                print(f"[{idx}/{len(news_items)}] 成功：{model_name}")
                break
            except Exception as e:
                last_err = e
                err_str = str(e)
                if "404" in err_str:
                    print(f"模型 {model_name} 不可用 (404)，直接切換下一個...")
                    continue
                elif "503" in err_str or "429" in err_str:
                    print(f"模型 {model_name} 暫時高負載/限流，等待 15 秒後切換下一個模型...")
                    time.sleep(15)
                    continue
                else:
                    raise

        if response is None:
            raise RuntimeError(f"所有備用模型皆失敗，最後錯誤：{last_err}")

        data = json.loads(response.text)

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

        # 每篇新聞之間固定休息 10 秒，避免撞到免費方案 RPM 限制
        if idx < len(news_items):
            time.sleep(10)

    daily_output = {
        "date": today_str,
        "podcasts": podcasts,
        "articles": analyzed_articles
    }
    daily_path = os.path.join(DATA_DIR, f"{today_str}.json")
    save_json(daily_path, daily_output)
    save_json(HISTORY_FILE, vocab_history)

    index_list = load_json(INDEX_FILE, [])
    if today_str not in index_list:
        index_list.insert(0, today_str)
        save_json(INDEX_FILE, index_list)

    print(f"成功產出 {daily_path}，目前歷史單字總數：{len(vocab_history)}")

if __name__ == "__main__":
    main()