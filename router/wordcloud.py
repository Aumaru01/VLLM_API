from typing import Optional
from fastapi import APIRouter, HTTPException

from __init__ import DEFAULT_TEMPERATURE
from utils.state import MODEL_STATE, _enqueue
from utils.schema import MultiTextItem
from utils.wordcloud_funtion import WORDCLOUD_MAX_ROWS, clean_wordcloud_text

router = APIRouter()


@router.post(
    "/wordcloud",
    summary=f"Queue word cloud extraction (word + count) from up to {WORDCLOUD_MAX_ROWS} texts",
    status_code=202,
)
async def wordcloud(
    req: list[MultiTextItem],
    merge_words: bool = True,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = DEFAULT_TEMPERATURE,
):
    if "llm" not in MODEL_STATE:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    if not req:
        raise HTTPException(status_code=422, detail="texts must not be empty")

    input_rows = len(req)

    # Clean first (HTML, URL, emoji, ...) and drop rows that end up empty,
    # THEN keep the first (top) 1000 non-empty rows
    cleaned = [(item.id, clean_wordcloud_text(item.text)) for item in req]
    cleaned = [(i, t) for i, t in cleaned if t]
    empty_rows = input_rows - len(cleaned)
    if not cleaned:
        raise HTTPException(status_code=422, detail="All texts are empty after cleaning (HTML/URL/emoji removed)")

    trimmed = len(cleaned) > WORDCLOUD_MAX_ROWS
    cleaned = cleaned[:WORDCLOUD_MAX_ROWS]

    ids = [i for i, _ in cleaned]
    texts = [t for _, t in cleaned]

    if len(set(ids)) != len(ids):
        raise HTTPException(status_code=422, detail="Duplicate ids found in texts")

    task_id = _enqueue(
        "wordcloud",
        ids=ids,
        texts=texts,
        input_rows=input_rows,
        empty_rows=empty_rows,
        trimmed=trimmed,
        merge_words=merge_words,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return {
        "task_id": task_id,
        "status": "queued",
        "input_rows": input_rows,
        "empty_rows": empty_rows,
        "used_rows": len(ids),
        "trimmed": trimmed,
    }
