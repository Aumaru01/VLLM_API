import time
import json
from typing import Optional
from vllm import SamplingParams
from vllm.sampling_params import StructuredOutputsParams
from utils.wordcloud_funtion import (
    WORDCLOUD_JSON_SCHEMA,
    WORDCLOUD_DEFAULT_MAX_TOKENS,
    WORDCLOUD_ROW_MAX_RETRIES,
    WORDCLOUD_MERGE_JSON_SCHEMA,
    WORDCLOUD_MERGE_MAX_TOKENS,
    WORDCLOUD_MERGE_TEMPERATURE,
    WORDCLOUD_MERGE_TOP_N,
    generate_wordcloud_prompt,
    parse_wordcloud_output,
    generate_wordcloud_merge_prompt,
    aggregate_wordcloud,
    build_merge_map,
    apply_merge_map,
)


def _chat(tokenizer, content: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )


def run_wordcloud(
    self,
    ids: list,
    texts: list[Optional[str]],
    input_rows: int,
    empty_rows: int,
    trimmed: bool,
    merge_words: bool,
    max_tokens: Optional[int],
    temperature: Optional[float],
) -> dict:
    tokenizer = self.model_state["tokenizer"]
    llm = self.model_state["llm"]

    # Texts were already cleaned and empty rows removed in the router (before the
    # 1000-row cut); only guard against empty strings here, don't clean twice
    valid = [(i, t) for i, t in enumerate(texts) if t]

    # ---- Step 1: extract keywords, one prompt per row (batched in one vLLM call).
    # Rows whose output is not valid JSON are re-sent up to WORDCLOUD_ROW_MAX_RETRIES
    # more times. Each attempt uses a different seed, otherwise vLLM would return
    # the exact same (broken) output again.
    prompt_texts = [generate_wordcloud_prompt(t) for _, t in valid]
    temp = temperature if temperature is not None else self.DEFAULT_TEMPERATURE
    max_tok = max_tokens if max_tokens is not None else WORDCLOUD_DEFAULT_MAX_TOKENS

    start = time.time()
    outputs = []                     # every vLLM output, incl. retries (for token usage)
    per_id_words: dict[int, list] = {i: [] for i in range(len(ids))}
    attempts: dict[int, int] = {}    # row index -> attempts used
    pending = [(idx, _chat(tokenizer, p)) for (idx, _), p in zip(valid, prompt_texts)]
    for attempt in range(1 + WORDCLOUD_ROW_MAX_RETRIES):
        if not pending:
            break
        params = SamplingParams(
            temperature=temp,
            max_tokens=max_tok,
            structured_outputs=StructuredOutputsParams(json=WORDCLOUD_JSON_SCHEMA),
            seed=self.SEED + attempt,
        )
        batch_out = llm.generate([p for _, p in pending], params)
        outputs.extend(batch_out)
        still_pending = []
        for (idx, prompt), o in zip(pending, batch_out):
            attempts[idx] = attempt + 1
            words = parse_wordcloud_output(o.outputs[0].text)
            if words is None:
                still_pending.append((idx, prompt))
            else:
                per_id_words[idx] = words
        pending = still_pending

    failed_ids = [ids[idx] for idx, _ in pending]          # still broken after all retries
    retried_ids = [ids[idx] for idx in sorted(attempts) if attempts[idx] > 1]

    words = aggregate_wordcloud(list(per_id_words.values()))
    unique_words_before_merge = len(words)

    # ---- Step 2: merge words that mean the same thing (one extra LLM call)
    merge_outputs = []
    merged_groups: list[dict] = []
    merge_applied = False
    merge_prompt_text = ""
    if merge_words and len(words) >= 2:
        merge_prompt_text = generate_wordcloud_merge_prompt(words[:WORDCLOUD_MERGE_TOP_N])
        merge_params = SamplingParams(
            temperature=WORDCLOUD_MERGE_TEMPERATURE,
            max_tokens=WORDCLOUD_MERGE_MAX_TOKENS,
            structured_outputs=StructuredOutputsParams(json=WORDCLOUD_MERGE_JSON_SCHEMA),
            seed=self.SEED,
        )
        merge_outputs = llm.generate([_chat(tokenizer, merge_prompt_text)], merge_params)
        try:
            parsed = json.loads(merge_outputs[0].outputs[0].text.strip())
            groups = parsed.get("groups", []) if isinstance(parsed, dict) else []
            mapping, merged_groups = build_merge_map(groups, words[:WORDCLOUD_MERGE_TOP_N])
            merge_applied = True
        except json.JSONDecodeError:
            mapping = {}  # merge output unusable -> keep the un-merged result

        if mapping:
            per_id_words = {i: apply_merge_map(w, mapping) for i, w in per_id_words.items()}
            words = aggregate_wordcloud(list(per_id_words.values()))
            final_counts = {w["word"]: w["count"] for w in words}
            for g in merged_groups:
                g["count"] = final_counts.get(g["word"], 0)
    stop = time.time()

    all_outputs = list(outputs) + list(merge_outputs)
    prompt_tokens = sum(len(o.prompt_token_ids) for o in all_outputs)
    completion_tokens = sum(len(o.outputs[0].token_ids) for o in all_outputs)
    return {
        "time_usage_ms": (stop - start) * 1000,
        "token_usage": {
            "prompt_bytes": sum(len(p.encode()) for p in prompt_texts) + len(merge_prompt_text.encode()),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "result": {
            "input_rows": input_rows,
            "empty_rows": empty_rows,
            "used_rows": len(ids),
            "trimmed": trimmed,
            "unique_words_before_merge": unique_words_before_merge,
            "unique_words": len(words),
            "merge_applied": merge_applied,
            "merged_groups": merged_groups,
            "words": words,
            "per_id": [{"id": ids[i], "words": per_id_words[i]} for i in range(len(ids))],
            "retried_ids": retried_ids,
            "failed_ids": failed_ids,
        },
    }
