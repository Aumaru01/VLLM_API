import re
import html
import json
import unicodedata
from collections import Counter

WORDCLOUD_MAX_ROWS = 1000
WORDCLOUD_DEFAULT_MAX_TOKENS = 1024
WORDCLOUD_ROW_MAX_RETRIES = 3        # extra attempts for a row whose output is not valid JSON

# Structured-output schema the model must follow for each text
WORDCLOUD_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "words": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "word": {"type": "string"},
                    "count": {"type": "integer", "minimum": 1},
                },
                "required": ["word", "count"],
            },
        }
    },
    "required": ["words"],
}


# ============================================================
# Text cleaning (run on every text before it is sent to the LLM)
# ============================================================
_RE_SCRIPT_STYLE = re.compile(r"<(script|style)\b[^>]*>.*?</\1\s*>", re.IGNORECASE | re.DOTALL)
_RE_HTML_TAG = re.compile(r"<[^>]+>")
_RE_URL = re.compile(
    r"(?:https?://|ftp://|www\.)\S+"                                  # http://..., www....
    r"|\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:com|net|org|co|th|io|me|ly|gl|info|biz|tv|app)\b(?:/\S*)?",  # bit.ly/xx, abc.co.th
    re.IGNORECASE,
)
_RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_RE_MENTION = re.compile(r"(?<!\w)@[^\s@]+")
_RE_HASHTAG = re.compile(r"#([^\s#]+)")   # [^\s#] not \w: \w misses Thai tone marks
_RE_INVISIBLE = re.compile(r"[\u200B-\u200F\u202A-\u202E\u2060-\u2064\uFEFF\u00AD]")
_RE_EMOJI = re.compile(
    "["
    "\U0001F000-\U0001FAFF"   # emoji, pictographs, flags, symbols
    "\U00002600-\U000027BF"   # misc symbols & dingbats
    "\U00002B00-\U00002BFF"   # arrows, stars
    "\U0000FE00-\U0000FE0F"   # variation selectors
    "\U0001F1E6-\U0001F1FF"   # regional indicators
    "\u200D\u20E3"             # ZWJ, keycap
    "]+"
)
_RE_ELONGATED = re.compile(r"([^\d\s])\1{2,}")              # มากกกกก -> มาก, !!!!! -> !
_RE_DOTS = re.compile(r"(?:\.\s*){2,}|…")
_RE_PUNCT_RUN = re.compile(r"([!?,;:~\-_=*+|/\\^])\1+")
_RE_SPACES = re.compile(r"\s+")


def clean_wordcloud_text(text) -> str:
    """Clean a raw (often social-media / scraped) text before word cloud extraction.

    Removes HTML (tags, entities, script/style), URLs, emails, @mentions, emoji,
    invisible/control characters, elongated characters and punctuation runs.
    Hashtags keep their word but lose the '#'. Returns "" for empty / non-str input.
    """
    if not text or not isinstance(text, str):
        return ""

    # 1. HTML: decode entities (twice for double-encoded &amp;lt;), drop script/style, drop tags
    text = html.unescape(html.unescape(text))
    text = _RE_SCRIPT_STYLE.sub(" ", text)
    text = _RE_HTML_TAG.sub(" ", text)

    # 2. Unicode normalize + remove invisible / control characters
    text = unicodedata.normalize("NFKC", text)
    text = _RE_INVISIBLE.sub("", text)
    text = "".join(ch if unicodedata.category(ch)[0] != "C" else " " for ch in text)

    # 3. Emails, URLs, mentions (emails first so "a@shop.co.th" is removed whole)
    text = _RE_EMAIL.sub(" ", text)
    text = _RE_URL.sub(" ", text)
    text = _RE_MENTION.sub(" ", text)

    # 4. Hashtags: #ข่าวเด่น -> ข่าวเด่น, #big_sale -> big sale
    text = _RE_HASHTAG.sub(lambda m: " " + m.group(1).replace("_", " ") + " ", text)

    # 5. Emoji / pictographs
    text = _RE_EMOJI.sub(" ", text)

    # 6. Ellipsis (before elongation so "..." isn't collapsed to "."), elongated chars, punctuation runs
    text = _RE_DOTS.sub(" ", text)
    text = _RE_ELONGATED.sub(r"\1", text)
    text = _RE_PUNCT_RUN.sub(r"\1", text)

    # 7. Collapse whitespace
    return _RE_SPACES.sub(" ", text).strip()


def generate_wordcloud_prompt(text: str) -> str:
    return (
        "คุณเป็นผู้เชี่ยวชาญด้าน Natural Language Processing หน้าที่ของคุณคือการสกัดคำสำคัญเพื่อนำไปทำ Word Cloud\n"
        "คำสั่ง:\n"
        "- สกัดคำหรือวลีสำคัญ (keyword) ที่สื่อความหมายของข้อความ เช่น ชื่อเฉพาะ คำนาม หัวข้อ ประเด็น แบรนด์ สินค้า\n"
        "- ไม่ต้องใส่คำเชื่อม คำบุพบท คำสรรพนาม คำลงท้าย สัญลักษณ์ ตัวเลขลอย ๆ หรือ URL\n"
        "- ใช้คำตามที่ปรากฏในข้อความ ไม่แปลภาษา\n"
        "- count คือจำนวนครั้งที่คำนั้นปรากฏในข้อความ\n"
        "- ตอบเป็น JSON รูปแบบ {\"words\": [{\"word\": \"คำ\", \"count\": จำนวน}, ...]} เท่านั้น\n"
        f"ข้อความที่ต้องการวิเคราะห์: '{text}'"
    )


def parse_wordcloud_output(raw: str):
    """Return the row's word list, or None if the model output is unusable (-> retry)."""
    try:
        parsed = json.loads(raw.strip())
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("words"), list):
        return None
    return parsed["words"]


def _normalize_word(word: str) -> str:
    return re.sub(r"\s+", " ", str(word)).strip().lower()


def aggregate_wordcloud(per_text_words: list[list[dict]]) -> list[dict]:
    """Sum counts of the same word across all texts, sorted by count desc."""
    counter: Counter = Counter()
    display: dict[str, str] = {}
    for words in per_text_words:
        for item in words:
            if not isinstance(item, dict):
                continue
            key = _normalize_word(item.get("word", ""))
            if not key:
                continue
            try:
                count = max(int(item.get("count", 1)), 1)
            except (TypeError, ValueError):
                count = 1
            counter[key] += count
            display.setdefault(key, str(item["word"]).strip())
    return [{"word": display[k], "count": c} for k, c in counter.most_common()]


# ============================================================
# Merge step: one extra LLM call that groups words meaning the same thing
# (spelling variants, abbreviations, Thai/English forms of the same name)
# ============================================================
WORDCLOUD_MERGE_TOP_N = 300          # only the top-N words (by count) are sent to the merge call
WORDCLOUD_MERGE_MAX_TOKENS = 4096
WORDCLOUD_MERGE_TEMPERATURE = 0.0    # grouping should be stable, not creative

WORDCLOUD_MERGE_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "canonical": {"type": "string"},
                    "members": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["canonical", "members"],
            },
        }
    },
    "required": ["groups"],
}


def generate_wordcloud_merge_prompt(words: list[dict]) -> str:
    word_lines = "\n".join(f"- {w['word']} ({w['count']})" for w in words)
    return (
        "คุณเป็นผู้เชี่ยวชาญด้าน Natural Language Processing ภาษาไทยและภาษาอังกฤษ\n"
        "ด้านล่างคือรายการคำสำคัญที่สกัดจากข้อความหลายชิ้นเพื่อทำ Word Cloud (ตัวเลขในวงเล็บคือจำนวนครั้ง)\n"
        "คำสั่ง:\n"
        "- จัดกลุ่มคำที่หมายถึงสิ่งเดียวกัน เช่น คำที่สะกดต่างกัน คำย่อกับคำเต็ม (นายกฯ / นายกรัฐมนตรี) "
        "ชื่อเดียวกันที่เขียนเป็นภาษาไทยและภาษาอังกฤษ (ไอโฟน / iPhone)\n"
        "- ห้ามรวมคำที่แค่เกี่ยวข้องกันแต่ไม่ใช่สิ่งเดียวกัน เช่น iPhone กับ Samsung, ราคา กับ ราคาน้ำมัน, รถยนต์ กับ รถไฟฟ้า\n"
        "- members ต้องคัดลอกคำจากรายการให้ตรงทุกตัวอักษร และแต่ละกลุ่มต้องมีอย่างน้อย 2 คำ\n"
        "- คำหนึ่งอยู่ได้เพียงกลุ่มเดียว คำที่ไม่มีคำอื่นที่หมายถึงสิ่งเดียวกันไม่ต้องใส่\n"
        "- canonical คือคำหลักของกลุ่ม ต้องเป็นหนึ่งใน members เลือกคำที่ชัดเจนและพบบ่อยที่สุด\n"
        "- ตอบเป็น JSON รูปแบบ {\"groups\": [{\"canonical\": \"คำหลัก\", \"members\": [\"คำ1\", \"คำ2\"]}]} เท่านั้น "
        "ถ้าไม่มีคำที่ต้องรวมให้ตอบ {\"groups\": []}\n"
        f"รายการคำ:\n{word_lines}"
    )


def build_merge_map(groups, words: list[dict]) -> tuple[dict[str, str], list[dict]]:
    """Validate the LLM's groups against the real word list.

    Returns (mapping normalized_word -> canonical display word, accepted groups).
    Members not in the list are ignored (no hallucinated words), a word joins at
    most one group, a group needs >= 2 real members, and a canonical that is not
    one of the members is replaced by the member with the highest count.
    """
    known = {_normalize_word(w["word"]): w for w in words}
    used: set[str] = set()
    mapping: dict[str, str] = {}
    accepted: list[dict] = []
    if not isinstance(groups, list):
        return mapping, accepted
    for g in groups:
        if not isinstance(g, dict) or not isinstance(g.get("members"), list):
            continue
        members: list[str] = []
        for m in g["members"]:
            key = _normalize_word(m)
            if key in known and key not in used and key not in members:
                members.append(key)
        if len(members) < 2:
            continue
        canon_key = _normalize_word(g.get("canonical", ""))
        if canon_key not in members:
            canon_key = max(members, key=lambda k: known[k]["count"])
        canonical = known[canon_key]["word"]
        for key in members:
            mapping[key] = canonical
            used.add(key)
        accepted.append({"word": canonical, "members": [known[k]["word"] for k in members]})
    return mapping, accepted


def apply_merge_map(words: list[dict], mapping: dict[str, str]) -> list[dict]:
    """Rename words to their canonical form, then sum duplicates (within one list)."""
    renamed = []
    for item in words:
        if not isinstance(item, dict):
            continue
        key = _normalize_word(item.get("word", ""))
        renamed.append({**item, "word": mapping[key]} if key in mapping else item)
    return aggregate_wordcloud([renamed])
