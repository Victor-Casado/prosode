"""Prosode Zero-Orphan Cleanroom Preprocessor, 1-to-1 Voice Translator Prompts & 2026 Zero-Tell Guards.

Shared by both Daytona training jobs (1x H200 / H100) and Daytona multi-LoRA inference (1x L40S / H100).
Intentionally keeps heavy GPU imports (torch / transformers) optional so it can run on
lightweight CPU containers, CI tests, and edge preprocessing jobs.

Proven Cond D+ Anti-Copy 1-to-1 Translator Recipe enforced here:
  1. Pure Pre-RLHF base models ONLY (`Qwen/Qwen3.5-9B-Base`, `google/gemma-4-E4B`) — never `-it`/`-Instruct`.
  2. Zero-Orphan Cleanroom: preserve inline factual URLs inside real sentences while stripping quote blocks,
     pasted AI examples, bare link-only promo/CTA lines, newsletter/subscribe footers, em-dashes/curly quotes,
     conversational reply openers, and any sample referencing missing images/screenshots/videos/tables or
     ending with a dangling colon.
  3. Cond D+ Hybrid Multi-View Prompts (65% Anti-Copy AI-Divergent 1-to-1 Translation + 35% Exhaustive
     Telegraphic Lossless Facts) + legacy `build_prompt` compatibility + 32,768-token context budget guard.
  4. Clean decoding (`damp_strength=0.0`, NO AntiPeak) + hard token ban on em-dashes, en-dashes,
     `--`, curly quotes, and Tier-1 AI slop stems + deterministic K=4 Faithfulness & Anti-Copy Guard
     (100% Anchor Recall, hard Zero-Hallucination penalties, 0.22 non-anchor 4-gram anti-copy ceiling,
     length-ratio sanity, and Zero-Tell / orphan / dangling-colon checks).
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Any

try:
    import torch
    from transformers import LogitsProcessor
except ImportError:  # pragma: no cover - CPU-only environments
    torch = None  # type: ignore[assignment]
    LogitsProcessor = object  # type: ignore[assignment,misc]

# ==============================================================================
# 1. PROVEN MODEL & DECODING CONSTANTS
# ==============================================================================

DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-9B-Base"
ALLOWED_PURE_BASE_MODELS: tuple[str, ...] = (
    "Qwen/Qwen3.5-9B-Base",
    "google/gemma-4-E4B",
)
MAX_MODEL_LEN = 32768
V2_TRANSLATOR_RECIPE = "translator_1to1_d_plus_v1"
HUMAN_FAITHFUL_V3_RECIPE = "human_faithful_v3"
TRANSLATOR_RECIPE_VERSION = HUMAN_FAITHFUL_V3_RECIPE

DEFAULT_DECODE_CONFIG: dict[str, Any] = {
    "temperature": 0.84,
    "min_p": 0.05,
    "repetition_penalty": 1.04,
    "damp_strength": 0.0,  # Law 4: NO AntiPeak distortion!
    "num_candidates": 6,   # K=6 Faithfulness + Zero-Hallucination + Human-Zone guard
    "max_model_len": MAX_MODEL_LEN,
}

VOICE_PRE2022 = (
    "Clear Informative Editorial "
    "(verified human cadence, concrete, understated)"
)

SYS_CHOPPY_LOSSLESS_NOTES = (
    "Extract 4 to 9 VERY SHORT, choppy, ungrammatical shorthand fact bullets (4 to 9 words per line) "
    "covering EVERY concrete fact, number, dollar figure, percentage, URL, @handle, name, and claim.\n"
    "CRITICAL RULES:\n"
    "- Start every line with '- '.\n"
    "- Use blunt, stripped-down shorthand fragments — NEVER polished sentences, NEVER transitions.\n"
    "- Strip out ALL fancy adjectives, corporate idioms, and AI cliches (rewrite them in plain raw words).\n"
    "- Preserve EVERY exact number, dollar amount, percentage, timeframe, URL, @handle, and product/person name.\n"
    "- Zero em-dashes, zero curly quotes, zero preamble or commentary."
)

SPARSE_NOTE_SYSTEM_PROMPT = (
    "Extract 3 to 6 VERY SHORT choppy raw factual notes (4 to 9 words per bullet) from the text.\n"
    "Start each line with '- '. Use terse shorthand phrases, NOT full polished sentences. "
    "Use plain 'and' instead of '+'. Keep exact names, products, numbers, and claim direction accurate. "
    "Zero em-dashes, zero curly quotes."
)

SYS_AI_DIVERGENT = (
    "Rewrite the text below into stiff, formal, corporate-AI analytical prose while preserving 100% of the facts.\n"
    "ANTI-COPY RULES (CRITICAL):\n"
    "- You MUST completely restructure EVERY sentence: change sentence boundaries, merge or split clauses, "
    "change active/passive voice, and use formal analytical framing (e.g. 'According to the analysis', "
    "'Furthermore', 'Consequently', 'It should be noted that').\n"
    "- NEVER reuse 4 or more consecutive words from the original text EXCEPT exact proper nouns, "
    "product names, URLs, @handles, and numbers.\n"
    "- Preserve EVERY SINGLE fact, number, dollar figure, percentage, date, URL, @handle, person, company, "
    "and product name with 100% accuracy. Invent NOTHING and drop NOTHING.\n"
    "- Keep roughly similar word count. Output ONLY the rewritten prose."
)

SYS_TELEGRAPHIC_LOSSLESS = (
    "Convert the text below into an EXHAUSTIVE, 100% lossless list of choppy NON-SENTENTIAL telegraphic "
    "fact fragments.\n"
    "CRITICAL RULES:\n"
    "- Start every line with '- '.\n"
    "- Write terse 4-to-12 word shorthand notes (e.g. '- Qwen3.5-9B-Base LoRA r=16 alpha=32; 0.0 damp avoids paraphrase flag').\n"
    "- NEVER copy full sentences or prose clauses verbatim from the original text.\n"
    "- Capture EVERY SINGLE fact, number, dollar amount, percentage, date, URL, @handle, name, product, and caveat.\n"
    "- Drop NOTHING and invent NOTHING. Zero em-dashes."
)

_FORBIDDEN_RLHF_SUFFIX_RE = re.compile(
    r"(?:[-_/](?:it|instruct|chat|rlhf|dpo|sft|aligned)\b)",
    re.IGNORECASE,
)


def validate_pure_base_model(model_id: str) -> str:
    """Enforce Law 1: Pure Pre-RLHF base models ONLY (never -it / -Instruct / -Chat)."""
    mid = (model_id or "").strip()
    if not mid:
        return DEFAULT_BASE_MODEL
    if _FORBIDDEN_RLHF_SUFFIX_RE.search(mid):
        raise ValueError(
            f"Rejected RLHF/instruct model '{mid}'. "
            f"Prosode requires pure pre-RLHF base checkpoints only (e.g. {', '.join(ALLOWED_PURE_BASE_MODELS)})."
        )
    return mid


def recommended_upsample_factor(n_clean_samples: int) -> int:
    """Return proven voice upsampling factor vs 400 Pre-2022 foundation passages.

    3x for smaller sets (<200 samples), 2x for larger sets (>=200 samples).
    """
    return 3 if n_clean_samples < 200 else 2


# ==============================================================================
# 2. ZERO-ORPHAN CLEANROOM PREPROCESSOR
# ==============================================================================

_FOOTER_PATTERNS: list[str] = [
    r"^thanks for reading\b",
    r"^if you enjoyed this\b",
    r"^subscribe to my\b",
    r"^subscribe (?:here|now|below|for free)\b",
    r"^sign up for\b",
    r"^join my newsletter\b",
    r"^join \d[\d,+]*\+? (?:readers|subscribers|founders)\b",
    r"^follow me on\b",
    r"^clap if you\b",
    r"^want more\?",
    r"^check out my\b",
    r"^free newsletter\b",
    r"^here'?s? a link to\b",
    r"^affiliate link\b",
    r"^disclosure\s*:",
    r"^note:\s*this (?:article|post) contains affiliate\b",
    r"^more from\b",
    r"^read more (?:from|at)\b",
    r"^published in\b",
    r"^\d[\d,]*\s+followers\b",
    r"^get an email whenever\b",
    r"^unsubscribe\b",
    r"^share this post\b",
    r"^liked this\?\s*(?:repost|retweet|subscribe|share)\b",
]
_FOOTER_RE = re.compile("|".join(_FOOTER_PATTERNS), re.IGNORECASE)

_AI_SNIPPET_PATTERNS: list[str] = [
    r"^(?:prompt|chatgpt|gpt-?4o?|gpt-?5|claude|gemini|llm|output|response|system prompt|user prompt|assistant)\s*:",
    r"^```",
    r'^["\u201c](?:act as|you are an? |ignore previous|write a |summarize the following)',
    r"^here(?:'s|\u2019s|\s+is) (?:a|the) (?:prompt|example output|chatgpt response|claude response|ai output|ai response)\b",
    r"(?:chatgpt|claude|gpt-?4|the ai|the model) (?:came back with|responded|replied|wrote|generated|outputted)\b",
    r"(?:came back with this|responded like this|responded as such|this is the output|is the code.*wondering|section from the book is here|looks like this|shown below|as follows)\s*:\s*$",
]
_AI_SNIPPET_RE = re.compile("|".join(_AI_SNIPPET_PATTERNS), re.IGNORECASE)

# Any sample referencing missing screenshots/images/videos/tables/charts
# NOTE: Dangling trailing colon is checked separately by `has_dangling_colon()` on the
# final non-empty line of the ENTIRE sample (never internal lead-in paragraphs).
_ORPHAN_REF_PATTERNS: list[str] = [
    r"[\U0001f447\U0001f9f5]",  # 👇 🧵
    r"\b(?:look at this|watch this|check this out|see this)\b",
    r"\b(?:in this|in the|see the|from the|above|below)\s+(?:video|clip|photo|picture|image|screenshot|chart|graph|table|diagram|slide|figure|embed|recording|gif|attachment)\b",
    r"\b(?:this|the)\s+(?:screenshot|chart|graph|table|diagram|image|photo|video)\s+(?:above|below|here|shows|illustrates)\b",
    r"\b(?:screenshot|image|photo|video|chart|graph|table|diagram|figure|code)\s+(?:above|below|attached)\b",
    r"\b(?:as shown|as seen|pictured)\s+(?:above|below|here|in the (?:image|screenshot|chart|graph|table|video|figure|diagram))\b",
    r"\bhere(?:'s|\u2019s|\s+is)\s+(?:a|the)\s+(?:video|screenshot|chart|graph|table|image|photo|code|demo|clip)\b",
    r"\b(?:pic\.twitter|thread below|link below|link in bio|see thread|swipe left|swipe through)\b",
]
_ORPHAN_REF_RE = re.compile("|".join(_ORPHAN_REF_PATTERNS), re.IGNORECASE)

# Conversational reply openers that depend on an unseen parent post/message
_REPLY_OPENER_RE = re.compile(
    r"^(?:"
    r"same"
    r"|i\s+(?:totally\s+|completely\s+|strongly\s+|fully\s+)?agree"
    r"|(?:totally|completely|hard|100%)\s+agree"
    r"|agreed"
    r"|exactly"
    r"|100%\s*(?:this|agree|true)?"
    r"|this\s+is\s+so\s+true"
    r"|so\s+true"
    r"|couldn(?:'t|\u2019t)\s+agree\s+more"
    r"|fair\s+point"
    r"|good\s+point"
    r"|great\s+point"
    r"|yep|yup|yeah|yes|true|right"
    r"|haha|lol|lmao"
    r")(?:\s*[!.,;:\u2014\u2013-]+\s*|\s+$)",
    re.IGNORECASE,
)

# Pure short reactions even without trailing comma
_PURE_REPLY_FRAGMENT_RE = re.compile(
    r"^(?:same|agreed|exactly|this|100%|so true|totally|yep|yup|yeah|true|facts|spot on|well said|love this|great point|fair point)[!.?\s]*$",
    re.IGNORECASE,
)


# Bare link-only promo / CTA lines (dropped; inline factual URLs inside real sentences are preserved!)
_BARE_LINK_PROMO_RE = re.compile(
    r"^(?:"
    r"https?://\S+"
    r"|(?:link|url|read more|check it out|learn more|sign up|subscribe|join here|join now|"
    r"grab it|get it here|full post|full article|watch here|see more|click here|try it|try it here|"
    r"source|download|more info|details)\s*[-:|]?\s*https?://\S+"
    r")(?:\s+https?://\S+)*\s*$",
    re.IGNORECASE,
)


def detox_dashes_and_quotes(text: str) -> str:
    """Cleanly remove em-dashes, en-dash parentheticals, double hyphens, and curly quotes.

    Preserves inline `https?://...` URLs verbatim so dashes/slashes inside factual URLs are never mangled.
    """
    t = text
    # Temporarily shield inline URLs from punctuation normalization
    saved_urls: list[str] = []

    def _stash_url(m: re.Match[str]) -> str:
        idx = len(saved_urls)
        saved_urls.append(m.group(0))
        return f"\x00URL{idx}\x00"

    t = re.sub(r"https?://[^\s)\]>\"'\u201c\u201d]+", _stash_url, t)
    # Normalize curly quotes & apostrophes to clean ASCII
    t = (
        t.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u00a0", " ")
    )
    # Numeric ranges using en/em-dash: 10–20 -> 10-20
    t = re.sub(r"(\d)\s*[\u2013\u2014]\s*(\d)", r"\1-\2", t)
    # Paired parenthetical em/en-dashes: "X — parenthetical — Y" -> "X, parenthetical, Y"
    t = re.sub(
        r"\s*[\u2014\u2013]\s*([^.\n\u2014\u2013]{3,90}?)\s*[\u2014\u2013]\s*",
        r", \1, ",
        t,
    )
    # Single remaining em-dash or spaced en-dash
    t = re.sub(r"\s*[\u2014]\s*([A-Z])", r". \1", t)
    t = re.sub(r"\s*[\u2014]\s*", ", ", t)
    t = re.sub(r"\s+[\u2013]\s+", ", ", t)
    t = t.replace("\u2013", "-")
    # Double hyphens used as dashes
    t = re.sub(r"\s+--\s+", ", ", t)
    t = re.sub(r"(?<!-)--(?!-)", ", ", t)
    # Tidy double punctuation and repeated spaces (preserving newlines)
    t = re.sub(r",\s*,", ",", t)
    t = re.sub(r"\.\s*,", ".", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    for idx, url in enumerate(saved_urls):
        t = t.replace(f"\x00URL{idx}\x00", url)
    return t.strip()


def is_quote_block(text: str) -> bool:
    """Detect customer/executive testimonial or pull-quote blocks."""
    t = text.strip()
    if not t:
        return True
    if t[0] in ('"', "\u201c", "'", "\u2018", ">"):
        return True
    paras = [p.strip() for p in t.split("\n\n") if p.strip()]
    quoted_paras = sum(1 for p in paras if p and p[0] in ('"', "\u201c", ">"))
    if paras and (quoted_paras / len(paras)) >= 0.45:
        return True
    quoted_chars = sum(len(m.group(0)) for m in re.finditer(r'[\u201c"][^\u201d"]{25,}[\u201d"]', t))
    if quoted_chars / max(len(t), 1) > 0.35:
        return True
    return False


def strip_markdown_and_html_quotes(text: str) -> str:
    """Remove HTML blockquotes/pre blocks, fenced code blocks, and markdown `>` quote lines."""
    t = text
    t = re.sub(r"<blockquote\b[^>]*>.*?</blockquote>", "\n", t, flags=re.IGNORECASE | re.DOTALL)
    t = re.sub(r"<pre\b[^>]*>.*?</pre>", "\n", t, flags=re.IGNORECASE | re.DOTALL)
    t = re.sub(r"```[\s\S]*?```", "\n", t)
    # Remove markdown blockquote lines
    kept_lines = [ln for ln in t.splitlines() if not re.match(r"^\s*>", ln)]
    t = "\n".join(kept_lines)
    # Strip remaining basic HTML tags cleanly
    t = re.sub(r"</?(?:p|div|br|li|h[1-6]|span|strong|em|a|b|i)\b[^>]*>", " ", t, flags=re.IGNORECASE)
    return t.strip()


def strip_reply_opener(text: str) -> tuple[str, bool]:
    """Strip conversational reply openers ('Same,', 'I agree,', leading @mentions).

    Returns (cleaned_text, had_reply_opener).
    """
    t = text.strip()
    changed = False
    # Strip leading @mentions (e.g. "@alice @bob ...")
    new_t = re.sub(r"^(?:@\w+\s+)+", "", t).strip()
    if new_t != t:
        t = new_t
        changed = True
    # Strip leading reply openers repeatedly (e.g. "Yeah, I agree, ...")
    for _ in range(3):
        m = _REPLY_OPENER_RE.match(t)
        if not m:
            break
        t = t[m.end() :].strip()
        changed = True
    if changed and t and t[0].islower():
        t = t[0].upper() + t[1:]
    return t, changed


def is_ai_paste_or_prompt(text: str) -> bool:
    """Detect pasted AI prompts/outputs inside user writing."""
    for para in [p.strip() for p in re.split(r"\n+", text) if p.strip()]:
        if _AI_SNIPPET_RE.search(para):
            return True
    return False


def is_newsletter_cta(text: str) -> bool:
    """Detect newsletter subscribe CTAs, affiliate disclosures, and boilerplate footers."""
    t = text.strip()
    if not t:
        return True
    return bool(_FOOTER_RE.search(t))


def has_dangling_colon(text: str) -> bool:
    """Return True if the final non-empty line of the entire sample ends with a bare colon."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return False
    return bool(re.search(r":\s*$", lines[-1]))


def has_orphan_reference(text: str) -> tuple[bool, str | None]:
    """Check for missing screenshots/images/videos/tables/charts or a dangling trailing colon on the final line."""
    t = (text or "").strip()
    if not t:
        return True, "empty"
    if has_dangling_colon(t):
        return True, "dangling_colon"
    m = _ORPHAN_REF_RE.search(t)
    if m:
        return True, f"orphan_ref:{m.group(0).strip().lower()[:40]}"
    return False, None


def clean_sample(
    raw_text: str,
    *,
    min_words: int = 12,
    max_words: int = 400,
    is_quote: bool = False,
    has_media: bool = False,
    reject_reply_openers: bool = False,
) -> tuple[bool, str, str]:
    """Run the full Zero-Orphan Cleanroom pipeline on a single user writing sample.

    Returns:
        (kept, reason, cleaned_text)
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return False, "empty", ""

    # Quick raw checks BEFORE stripping code/quote blocks so pasted AI dumps are caught
    if is_quote_block(raw_text):
        return False, "quote_block", ""
    if is_ai_paste_or_prompt(raw_text):
        return False, "ai_paste", ""

    # Strip HTML/markdown quotes & code blocks, then normalize paragraphs
    stripped = strip_markdown_and_html_quotes(raw_text)
    if not stripped:
        return False, "quote_or_code_only", ""

    # Filter paragraph-by-paragraph: drop footers/CTAs, pasted AI blocks, bare URLs, quote paragraphs
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n+|\n+", stripped) if p.strip()]
    clean_paras: list[str] = []
    in_footer = False
    for p in raw_paras:
        if is_newsletter_cta(p):
            if len(clean_paras) >= 2:
                in_footer = True
            continue
        if in_footer:
            continue
        if is_ai_paste_or_prompt(p):
            return False, "ai_paste", ""
        if _BARE_LINK_PROMO_RE.match(p):
            continue
        if len(p) >= 2 and p[0] in ('"', "\u201c") and p[-1] in ('"', "\u201d") and len(p.split()) >= 12:
            continue
        # Drop lines that contain ONLY URLs/punctuation, but preserve inline factual URLs in real sentences!
        non_url_prose = re.sub(r"https?://\S+", "", p).strip()
        if not non_url_prose or not any(ch.isalpha() for ch in non_url_prose):
            continue
        clean_paras.append(detox_dashes_and_quotes(p))

    if not clean_paras:
        return False, "cta_or_boilerplate_only", ""

    # Strip conversational reply openers on the first paragraph
    first_para, had_reply = strip_reply_opener(clean_paras[0])
    if had_reply and reject_reply_openers:
        return False, "reply_opener", ""
    if _PURE_REPLY_FRAGMENT_RE.match(first_para) or not first_para:
        if len(clean_paras) == 1:
            return False, "reply_opener", ""
        clean_paras = clean_paras[1:]
    else:
        clean_paras[0] = first_para

    text = "\n\n".join(clean_paras).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = detox_dashes_and_quotes(text)

    # Reject dangling colon ONLY on the final non-empty line of the entire sample
    # (internal lead-in paragraphs followed by a list/next paragraph in the same sample are valid!),
    # plus orphan media/table/screenshot refs anywhere in the sample.
    orphan, why = has_orphan_reference(text)
    if orphan:
        return False, why or "orphan_ref", ""

    if is_quote_block(text):
        return False, "quote_block", ""

    words = text.split()
    if len(words) < min_words:
        return False, "too_short", ""
    if is_quote and len(words) < 28:
        return False, "short_quote_reaction", ""
    if has_media and len(words) < 22:
        return False, "short_media_caption", ""
    if sum(1 for w in words if w.startswith(("#", "@"))) / len(words) > 0.25:
        return False, "tag_spam", ""
    alpha_text = re.sub(r"https?://\S+", " ", text).strip() or text
    if sum(c.isalpha() for c in alpha_text) / max(len(alpha_text), 1) < 0.60:
        return False, "low_alpha_ratio", ""
    if len(words) > max_words:
        return False, "too_long", ""

    return True, "ok", text


def _segment_long_text(text: str, *, min_w: int = 110, target_w: int = 185, max_w: int = 260) -> list[str]:
    """Segment a long article (>280w) into clean 110-260 word editorial chunks."""
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    blocks: list[str] = []
    buf: list[str] = []
    wc = 0

    def flush() -> None:
        nonlocal buf, wc
        if buf and wc >= min_w:
            blocks.append("\n\n".join(buf).strip())
        buf = []
        wc = 0

    for p in paras:
        pw = len(p.split())
        if wc > 0 and (wc + pw > max_w) and wc >= min_w:
            flush()
        buf.append(p)
        wc += pw
        if wc >= target_w:
            flush()
    flush()
    return blocks


def clean_corpus(
    raw_samples: list[str | dict[str, Any]],
    *,
    min_words: int = 12,
    segment_long_above: int = 280,
    reject_reply_openers: bool = False,
) -> dict[str, Any]:
    """Clean, segment (if long-form), and deduplicate a list of user writing samples.

    Accepts either plain strings or dicts with `{text, id?, format?, is_quote?, has_media?}`.
    """
    cleaned: list[dict[str, Any]] = []
    reasons: dict[str, int] = {}
    seen: set[str] = set()
    raw_count = len(raw_samples)

    for idx, item in enumerate(raw_samples):
        if isinstance(item, dict):
            raw_txt = str(item.get("text") or item.get("content") or "")
            is_q = bool(item.get("is_quote", False))
            has_m = bool(item.get("has_media", False))
            fmt = str(item.get("format") or "post")
            sample_id = str(item.get("id") or f"sample_{idx:04d}")
        else:
            raw_txt = str(item or "")
            is_q = False
            has_m = False
            fmt = "post"
            sample_id = f"sample_{idx:04d}"

        # Segment very long articles into paragraph blocks before sample-level validation
        word_est = len(raw_txt.split())
        if word_est > segment_long_above:
            stripped = strip_markdown_and_html_quotes(raw_txt)
            # Pre-clean paragraphs individually before grouping so CTAs/AI pastes don't taint good paragraphs
            paras = [p.strip() for p in re.split(r"\n\s*\n+", stripped) if p.strip()]
            good_paras = []
            for p in paras:
                if is_newsletter_cta(p) or is_ai_paste_or_prompt(p) or is_quote_block(p):
                    continue
                if _ORPHAN_REF_RE.search(p):
                    continue
                good_paras.append(detox_dashes_and_quotes(p))
            chunks = _segment_long_text("\n\n".join(good_paras))
            if not chunks:
                reasons["long_doc_no_clean_blocks"] = reasons.get("long_doc_no_clean_blocks", 0) + 1
                continue
        else:
            chunks = [raw_txt]

        for c_idx, chunk in enumerate(chunks):
            ok, why, txt = clean_sample(
                chunk,
                min_words=min_words,
                max_words=max(400, segment_long_above + 120),
                is_quote=is_q,
                has_media=has_m,
                reject_reply_openers=reject_reply_openers,
            )
            reasons[why] = reasons.get(why, 0) + 1
            if not ok:
                continue
            dedup_key = hashlib.md5(re.sub(r"\s+", " ", txt[:120].lower()).encode("utf-8")).hexdigest()
            if dedup_key in seen:
                reasons["duplicate"] = reasons.get("duplicate", 0) + 1
                continue
            seen.add(dedup_key)
            cleaned.append({
                "id": f"{sample_id}_{c_idx}" if len(chunks) > 1 else sample_id,
                "format": fmt,
                "words": len(txt.split()),
                "chars": len(txt),
                "text": txt,
            })

    return {
        "raw_count": raw_count,
        "kept_count": len(cleaned),
        "dropped_count": raw_count - len(cleaned) if raw_count >= len(cleaned) else 0,
        "reasons": reasons,
        "upsample_factor": recommended_upsample_factor(len(cleaned)),
        "samples": cleaned,
    }


def is_clean_pre2022_passage(text: str) -> tuple[bool, str]:
    """Filter strictly Pre-2022 cc_news / c4 human passages (120-240w, >=2 paras, zero boilerplate)."""
    t = detox_dashes_and_quotes(text)
    t = re.sub(r"^[A-Z][A-Z\s,./]{2,35}\((?:Reuters|AP|AFP|Bloomberg)\)\s*[-:]\s*", "", t).strip()
    raw_paras = [p.strip() for p in re.split(r"\n+", t) if len(p.strip().split()) >= 18]
    if len(raw_paras) < 2:
        return False, ""
    picked: list[str] = []
    wc = 0
    for p in raw_paras:
        pl = p.lower()
        if any(
            b in pl
            for b in (
                "http://", "https://", "www.", "@", "subscribe", "newsletter", "copyright",
                "click here", "sign up", "read more", "photo:", "getty", "reuters", "associated press",
            )
        ):
            continue
        if p[0] in ('"', "'", "-", "*", "\u2022") or re.match(r"^\d+\.", p):
            continue
        if has_dangling_colon(p):
            continue
        pw = len(p.split())
        if pw > 130:
            continue
        picked.append(p)
        wc += pw
        if wc >= 135 and len(picked) >= 2:
            break
    if not (120 <= wc <= 240) or len(picked) < 2:
        return False, ""
    out = "\n\n".join(picked)
    if is_quote_block(out) or sum(c.isalpha() for c in out) / max(len(out), 1) < 0.72:
        return False, ""
    return True, out


# ==============================================================================
# 3. ULTRA-SPARSE NOTE HELPERS, PROMPT BUILDER & 32K CONTEXT GUARD
# ==============================================================================

def normalize_sparse_notes(raw_notes: str, fallback_text: str = "", max_bullets: int | None = None) -> str:
    """Normalize raw notes into '- ' bullets with zero em-dashes or '+' shorthand (no arbitrary 8-bullet truncation)."""
    lines = [detox_dashes_and_quotes(ln.strip()) for ln in (raw_notes or "").splitlines() if ln.strip()]
    if max_bullets is not None and max_bullets > 0:
        lines = lines[:max_bullets]
    blines: list[str] = []
    for ln in lines:
        clean_ln = re.sub(r"^\s*[-*\u2022]\s*", "", ln).strip()
        clean_ln = re.sub(r"\s+\+\s+", " and ", clean_ln)
        if clean_ln:
            blines.append(f"- {clean_ln}")
    if blines:
        return "\n".join(blines)
    fb = detox_dashes_and_quotes((fallback_text or "")[:160]).strip()
    return f"- {fb}" if fb else "- concise factual update"


def normalize_telegraphic_facts(raw_notes: str, fallback_text: str = "", max_bullets: int = 24) -> str:
    """Normalize exhaustive Cond D+ telegraphic lossless fact fragments into '- ' lines."""
    lines = [detox_dashes_and_quotes(ln.strip()) for ln in (raw_notes or "").splitlines() if ln.strip()]
    blines: list[str] = []
    for ln in lines[:max_bullets]:
        clean_ln = re.sub(r"^\s*[-*\u2022\d.)]+\s*", "", ln).strip()
        if clean_ln:
            blines.append(f"- {clean_ln}")
    if blines:
        return "\n".join(blines)
    fb = detox_dashes_and_quotes((fallback_text or "")[:180]).strip()
    return f"- {fb}" if fb else "- concise factual update"


_SLOP_CLAUSE_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Whole self-contained corporate/AI filler clauses replaced grammatically FIRST
    (
        re.compile(
            r"\bin\s+today(?:'s|\u2019s)\s+(?:fast-paced|rapidly\s+evolving|ever-evolving|modern)\s+(?:digital\s+)?landscape,?\s*",
            re.IGNORECASE,
        ),
        "",
    ),
    (
        re.compile(
            r"\btoday,?\s+we(?:'re|\s+are)\s+(?:thrilled|excited|delighted|proud|pleased)\s+to\s+(?:delve\s+into|dive\s+into|unveil|announce|share|introduce)\s+(?:how\s+)?",
            re.IGNORECASE,
        ),
        "",
    ),
    (
        re.compile(
            r"\bwe(?:'re|\s+are)\s+(?:thrilled|excited|delighted|proud|pleased)\s+to\s+(?:delve\s+into|dive\s+into|unveil|announce|share|introduce)\s+(?:how\s+)?",
            re.IGNORECASE,
        ),
        "",
    ),
    (
        re.compile(
            r"\bit(?:'s|\u2019s|\s+is)\s+not\s+(?:just|only|merely)\s+([^,.;:!?]{2,65}?),\s*it(?:'s|\u2019s|\s+is)\s+(?:a\s+)?paradigm\s+shift\b",
            re.IGNORECASE,
        ),
        r"it is \1",
    ),
    (re.compile(r"\b(?:a\s+)?paradigm\s+shift\b", re.IGNORECASE), "a major change"),
    (re.compile(r"\bdelves\s+into\b", re.IGNORECASE), "looks at"),
    (re.compile(r"\bdelved\s+into\b", re.IGNORECASE), "looked at"),
    (re.compile(r"\bdelving\s+into\b", re.IGNORECASE), "looking at"),
    (re.compile(r"\bdelve\s+into\b", re.IGNORECASE), "look at"),
    (re.compile(r"\blet(?:'s|\u2019s)\s+dive\s+in(?:to)?\b", re.IGNORECASE), "let's look at"),
    (re.compile(r"\bdive\s+into\b", re.IGNORECASE), "look at"),
    (re.compile(r"\bseamlessly\s+(?:leverages|utilizes)\b", re.IGNORECASE), "uses"),
    (re.compile(r"\bseamlessly\s+(?:leveraged|utilized)\b", re.IGNORECASE), "used"),
    (re.compile(r"\bseamlessly\s+(?:leveraging|utilizing)\b", re.IGNORECASE), "using"),
    (re.compile(r"\bseamlessly\s+(?:leverage|utilize)\b", re.IGNORECASE), "use"),
    # Grammatical 'empowers X to Y' -> 'lets X Y' (NEVER 'lets X to Y'!)
    (re.compile(r"\bempowers\s+([^,.;:!?]{1,45}?)\s+to\b", re.IGNORECASE), r"lets \1"),
    (re.compile(r"\bempowered\s+([^,.;:!?]{1,45}?)\s+to\b", re.IGNORECASE), r"let \1"),
    (re.compile(r"\bempowering\s+([^,.;:!?]{1,45}?)\s+to\b", re.IGNORECASE), r"letting \1"),
    (re.compile(r"\bempower\s+([^,.;:!?]{1,45}?)\s+to\b", re.IGNORECASE), r"let \1"),
    (re.compile(r"\bwithout\s+sacrificing\b", re.IGNORECASE), "while keeping"),
)

_SLOP_VERB_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Note: 'unlock' is intentionally NOT banned/replaced (it is a normal founder noun/verb).
    (re.compile(r"\bempowers\b", re.IGNORECASE), "helps"),
    (re.compile(r"\bempowered\b", re.IGNORECASE), "helped"),
    (re.compile(r"\bempowering\b", re.IGNORECASE), "helping"),
    (re.compile(r"\bempower\b", re.IGNORECASE), "help"),
    (re.compile(r"\belevates\b", re.IGNORECASE), "improves"),
    (re.compile(r"\belevated\b", re.IGNORECASE), "improved"),
    (re.compile(r"\belevating\b", re.IGNORECASE), "improving"),
    (re.compile(r"\belevate\b", re.IGNORECASE), "improve"),
    (re.compile(r"\bstreamlines\b", re.IGNORECASE), "simplifies"),
    (re.compile(r"\bstreamlined\b", re.IGNORECASE), "simplified"),
    (re.compile(r"\bstreamlining\b", re.IGNORECASE), "simplifying"),
    (re.compile(r"\bstreamline\b", re.IGNORECASE), "simplify"),
    (re.compile(r"\b(?:leverages|utilizes)\b", re.IGNORECASE), "uses"),
    (re.compile(r"\b(?:leveraged|utilized)\b", re.IGNORECASE), "used"),
    (re.compile(r"\b(?:leveraging|utilizing)\b", re.IGNORECASE), "using"),
    (re.compile(r"\b(?:leverage|utilize)\b", re.IGNORECASE), "use"),
    (re.compile(r"\b(?:unleashes|harnesses)\b", re.IGNORECASE), "enables"),
    (re.compile(r"\b(?:unleashed|harnessed)\b", re.IGNORECASE), "enabled"),
    (re.compile(r"\b(?:unleashing|harnessing)\b", re.IGNORECASE), "enabling"),
    (re.compile(r"\b(?:unleash|harness)\b", re.IGNORECASE), "enable"),
    (re.compile(r"\b(?:supercharges|turbocharges)\b", re.IGNORECASE), "speeds up"),
    (re.compile(r"\b(?:supercharged|turbocharged)\b", re.IGNORECASE), "sped up"),
    (re.compile(r"\b(?:supercharging|turbocharging)\b", re.IGNORECASE), "speeding up"),
    (re.compile(r"\b(?:supercharge|turbocharge)\b", re.IGNORECASE), "speed up"),
    (re.compile(r"\bgrapples\s+with\b", re.IGNORECASE), "deals with"),
    (re.compile(r"\bgrappling\s+with\b", re.IGNORECASE), "dealing with"),
    (re.compile(r"\bgrapple\s+with\b", re.IGNORECASE), "deal with"),
    (re.compile(r"\bunderscores\b", re.IGNORECASE), "shows"),
    (re.compile(r"\bunderscored\b", re.IGNORECASE), "showed"),
    (re.compile(r"\bunderscoring\b", re.IGNORECASE), "showing"),
    (re.compile(r"\bunderscore\b", re.IGNORECASE), "show"),
    (re.compile(r"\bnavigates\b", re.IGNORECASE), "handles"),
    (re.compile(r"\bnavigating\b", re.IGNORECASE), "handling"),
    (re.compile(r"\bnavigate\b", re.IGNORECASE), "handle"),
    (re.compile(r"\bspearheads\b", re.IGNORECASE), "leads"),
    (re.compile(r"\bspearheading\b", re.IGNORECASE), "leading"),
    (re.compile(r"\bspearhead\b", re.IGNORECASE), "lead"),
    (re.compile(r"\btransforms\b", re.IGNORECASE), "changes"),
    (re.compile(r"\btransformed\b", re.IGNORECASE), "changed"),
    (re.compile(r"\btransforming\b", re.IGNORECASE), "changing"),
    (re.compile(r"\btransform\b", re.IGNORECASE), "change"),
    (re.compile(r"\bdelves\b", re.IGNORECASE), "looks"),
    (re.compile(r"\bdelved\b", re.IGNORECASE), "looked"),
    (re.compile(r"\bdelving\b", re.IGNORECASE), "looking"),
    (re.compile(r"\bdelve\b", re.IGNORECASE), "look"),
    (re.compile(r"\breimagines\b", re.IGNORECASE), "rethinks"),
    (re.compile(r"\breimagined\b", re.IGNORECASE), "rethought"),
    (re.compile(r"\breimagining\b", re.IGNORECASE), "rethinking"),
    (re.compile(r"\breimagine\b", re.IGNORECASE), "rethink"),
    (re.compile(r"\brevolutionizes\b", re.IGNORECASE), "changes"),
    (re.compile(r"\brevolutionized\b", re.IGNORECASE), "changed"),
    (re.compile(r"\brevolutionizing\b", re.IGNORECASE), "changing"),
    (re.compile(r"\brevolutionize\b", re.IGNORECASE), "change"),
    (re.compile(r"\bshowcases\b", re.IGNORECASE), "shows"),
    (re.compile(r"\bshowcased\b", re.IGNORECASE), "showed"),
    (re.compile(r"\bshowcasing\b", re.IGNORECASE), "showing"),
    (re.compile(r"\bshowcase\b", re.IGNORECASE), "show"),
    (re.compile(r"\bbolsters\b", re.IGNORECASE), "backs"),
    (re.compile(r"\bbolstered\b", re.IGNORECASE), "backed"),
    (re.compile(r"\bbolstering\b", re.IGNORECASE), "backing"),
    (re.compile(r"\bbolster\b", re.IGNORECASE), "back"),
)


def _strip_ai_filler_preserving_grammar(text: str) -> str:
    """Replace AI slop clauses/verbs grammatically, strip pure fluff modifiers, and fix a/an articles."""
    s = text
    for pat, rep in _SLOP_CLAUSE_SUBS:
        s = pat.sub(rep, s)
    for pat, rep in _SLOP_VERB_SUBS:
        s = pat.sub(rep, s)
    s = _AI_FILLER_STRIP_RE.sub(" ", s)
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r"\s+", " ", s)
    # Fix 'a infrastructure' -> 'an infrastructure' after stripping leading consonant adjectives
    s = re.sub(r"\b([Aa])\s+([aeiouAEIOU][a-zA-Z]+)", lambda m: f"{m.group(1)}n {m.group(2)}", s)
    return s.strip(" ,;:-")


_AI_FILLER_STRIP_RE = re.compile(
    r"(?:"
    # Self-contained pure filler idioms & modifiers ONLY (never strip transitive verbs or head nouns!)
    r"\bin\s+an\s+era\s+(?:where|of)\b"
    r"|\bin\s+a\s+world\s+where\b"
    r"|\bwithout\s+compromise\b"
    r"|\bwithout\s+(?:the\s+)?friction\b"
    r"|\bat\s+the\s+end\s+of\s+the\s+day\b"
    r"|\bit\s+is\s+(?:worth\s+noting|important\s+to\s+note)\s+that\b"
    r"|\bhere(?:'s|\u2019s)\s+the\s+thing\b"
    r"|\bgenuinely\s+exciting\b"
    r"|\bstate-of-the-art\b"
    r"|\bout\s+of\s+the\s+box\b"
    r"|\bblazing[- ]fast\b"
    r"|\bai-powered\b"
    r"|\bgame-changing\b"
    r"|\bcutting-edge\b"
    r"|\bnext-generation\b"
    r"|\bever-evolving\b"
    # Pure modifier adjectives & transition adverbs whose removal preserves valid English grammar
    r"|\b(?:"
    r"remarkably|dramatically|fundamentally|significantly|"
    r"revolutionary|transformative|"
    r"seamless(?:ly)?|effortless(?:ly)?|"
    r"strategic(?:ally)?|holistic(?:ally)?|meticulous(?:ly)?|"
    r"groundbreaking|breathtaking|"
    r"furthermore|moreover|additionally|ultimately|nevertheless|consequently|therefore"
    r")\b"
    r")",
    re.IGNORECASE,
)


def ensure_anchors_in_notes(source_text: str, raw_notes: str, max_bullets: int | None = None) -> str:
    """Clean choppy shorthand notes and deterministically guarantee 100% of anchors from source_text survive."""
    cleaned_lines: list[str] = []
    for ln in (raw_notes or "").splitlines():
        s = detox_dashes_and_quotes(ln.strip())
        if not s:
            continue
        s = re.sub(r"^(?:[-*\u2022]+|\d+[.)])\s*", "", s).strip()
        s = re.sub(r"\s+\+\s+", " and ", s)
        if s:
            cleaned_lines.append(f"- {s}")
    if max_bullets is not None and max_bullets > 0:
        cleaned_lines = cleaned_lines[:max_bullets]
    out = "\n".join(cleaned_lines) if cleaned_lines else f"- {detox_dashes_and_quotes((source_text or '')[:160])}"

    anchors = extract_anchors(source_text or "")
    out_low = out.lower()
    out_digits = {d.replace(",", "") for d in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", out)}
    missing: list[str] = []
    for u in anchors["urls"]:
        if u.lower().rstrip(".,;:)") not in out_low:
            missing.append(u)
    for h in anchors["handles"]:
        if h.lower() not in out_low:
            missing.append(h)
    for tok_d in anchors["dollars"] + anchors["percents"]:
        digs = re.sub(r"[^0-9.]", "", tok_d)
        if digs and digs not in out_digits:
            missing.append(tok_d)
    for n in anchors["numbers"]:
        if n.replace(",", "") not in out_digits:
            missing.append(n)
    for ent in anchors["entities"]:
        if ent.lower() not in out_low:
            missing.append(ent)

    if missing:
        out = out + "\n- exact facts: " + ", ".join(dict.fromkeys(missing))
    return out


def strip_prose_to_choppy_notes(source_text: str, max_bullets: int | None = None) -> str:
    """Deterministic Information-Bottleneck stripper: convert input into choppy shorthand notes (100% anchors).

    Adapts naturally to input length and structure with zero arbitrary 8-bullet truncation:
    - Ultra-short inputs (taglines, titles, subtitles <= 14 words) stay as a crisp 1-line note.
    - Explicit bulleted lists preserve all user bullets verbatim (with anchor safety net).
    - Longer prose keeps every clause unless the caller passes max_bullets, so trailing facts are never silently dropped.
    """
    cleaned = detox_dashes_and_quotes(source_text or "").strip()
    if not cleaned:
        return "- concise factual update"

    raw_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    # Preserve explicit bulleted fact lists without arbitrary truncation (still strip AI slop filler)
    if raw_lines and sum(1 for ln in raw_lines if re.match(r"^(?:[-*\u2022]|\d+[.)])\s+", ln)) / len(raw_lines) >= 0.5:
        eff_cap = max_bullets if (max_bullets is not None and max_bullets > 0) else max(len(raw_lines) + 2, 12)
        cleaned_bullets = []
        for ln in raw_lines:
            c = _strip_ai_filler_preserving_grammar(ln)
            c = re.sub(r"\s+([,.;:!?])", r"\1", c)
            c = re.sub(r"\s+", " ", c).strip(" ,;:-")
            if c:
                cleaned_bullets.append(c)
        return ensure_anchors_in_notes(cleaned, "\n".join(cleaned_bullets) or cleaned, max_bullets=eff_cap)

    total_words = len(cleaned.split())
    # Ultra-short copy (tagline, title, subtitle): strip into choppy non-grammatical shorthand
    # so pure pre-RLHF base models generate fresh voice phrasing instead of echoing verbatim.
    if total_words <= 14:
        short_lines = []
        _short_glue = {"a", "an", "the", "that", "which", "is", "are", "was", "were", "very", "just", "really"}
        for ln in raw_lines:
            c = _strip_ai_filler_preserving_grammar(ln)
            c = re.sub(r"\s+([,.;:!?])", r"\1", c)
            c = re.sub(r"\s+", " ", c).strip(" ,;:-")
            words = c.split()
            if len(words) > 5:
                # Drop lightweight glue words (keeping anchors, numbers, proper nouns intact)
                chopped = [w for w in words if w.lower().strip(".,!?") not in _short_glue]
                if len(chopped) >= 3:
                    c = " ".join(chopped)
            if c:
                short_lines.append(f"- {c}")
        raw_notes = "\n".join(short_lines) if short_lines else f"- {cleaned}"
        return ensure_anchors_in_notes(cleaned, raw_notes, max_bullets=max_bullets)

    # Split prose into clauses (preserving URLs and decimal numbers)
    protected = re.sub(r"(https?://\S+)", lambda m: m.group(1).replace(".", "__DOT__"), cleaned)
    protected = re.sub(r"(\d)\.(\d)", r"\1__DOT__\2", protected)
    raw_clauses = re.split(r"(?:[.!?;]\s+|\n+|\s*,\s+(?:and|but|yet|while|so|which)\s+)", protected)

    bullets: list[str] = []
    for clause in raw_clauses:
        c = clause.replace("__DOT__", ".").strip(" ,;:-")
        if not c:
            continue
        c = _strip_ai_filler_preserving_grammar(c)
        c = re.sub(r"^(?:hi|hello|hey|dear)\s+([A-Z][a-z]+)\b,?\s*", r"replying to \1: ", c, flags=re.IGNORECASE)
        c = re.sub(r"\s+([,.;:!?])", r"\1", c)
        c = re.sub(r",\s*,+", ",", c)
        c = re.sub(r"\s+", " ", c).strip(" ,;:-")
        words = c.split()
        if len(words) < 2:
            continue
        # Keep choppy fragments (split overly long clauses >15w at natural midpoint)
        if len(words) > 15:
            mid = len(words) // 2
            bullets.append(f"- {' '.join(words[:mid]).strip(' ,;:')}")
            bullets.append(f"- {' '.join(words[mid:]).strip(' ,;:')}")
        else:
            bullets.append(f"- {c}")

    # No default cap, like bulleted notes: a cap cut off the last facts of long notes
    dyn_cap = max_bullets if (max_bullets is not None and max_bullets > 0) else None
    raw_notes = "\n".join(bullets[:dyn_cap]) if bullets else f"- {cleaned[:160]}"
    return ensure_anchors_in_notes(cleaned, raw_notes, max_bullets=dyn_cap)


_EMAIL_GREETING_RE = re.compile(r"^(?:subject\s*:|(?:hi|hello|hey|dear)\s+[A-Z][a-zA-Z0-9_.'-]*\s*[,!:])", re.IGNORECASE)
_EMAIL_SIGNOFF_RE = re.compile(r"(?:^|\n)\s*(?:best|thanks|thank you|cheers|regards|sincerely|warmly|talk soon)[,!]?\s*(?:\n|$)", re.IGNORECASE)
_HEADING_LINE_RE = re.compile(r"(?:^|\n)\s*#{1,3}\s+\S")


def format_glossary_block(glossary: dict[str, str] | list[str] | str | None) -> str:
    """Format an optional entity/term glossary for faithfulness whitelisting and NLI premise context.

    NOTE: Never dump long prose definitions from this helper into a pure-base generation prompt!
    Use `format_glossary_terms_compact(glossary)` for prompts so base models never parrot definitions.
    """
    if not glossary:
        return ""
    lines: list[str] = []
    if isinstance(glossary, dict):
        for k, v in glossary.items():
            ks = detox_dashes_and_quotes(str(k or "")).strip()
            vs = detox_dashes_and_quotes(str(v or "")).strip()
            if ks and vs:
                lines.append(f"- {ks}: {vs}")
            elif ks:
                lines.append(f"- {ks}")
    elif isinstance(glossary, (list, tuple)):
        for item in glossary:
            if isinstance(item, dict):
                term = detox_dashes_and_quotes(str(item.get("term") or item.get("name") or "")).strip()
                desc = detox_dashes_and_quotes(str(item.get("meaning") or item.get("description") or item.get("value") or "")).strip()
                if term and desc:
                    lines.append(f"- {term}: {desc}")
                elif term:
                    lines.append(f"- {term}")
            else:
                s = detox_dashes_and_quotes(str(item or "")).strip()
                s = re.sub(r"^(?:[-*\u2022]+)\s*", "", s).strip()
                if s:
                    lines.append(f"- {s}")
    elif isinstance(glossary, str):
        for ln in glossary.splitlines():
            s = detox_dashes_and_quotes(ln.strip())
            s = re.sub(r"^(?:[-*\u2022]+)\s*", "", s).strip()
            if s:
                lines.append(f"- {s}")
    return "\n".join(lines[:32])


def format_glossary_terms_compact(glossary: dict[str, str] | list[str] | str | None) -> str:
    """Return ONLY a concise comma-separated exact-spelling term list (never prose definitions!)."""
    if not glossary:
        return ""
    terms: list[str] = []
    seen: set[str] = set()

    def _add(raw_term: str) -> None:
        t = detox_dashes_and_quotes(str(raw_term or "")).strip()
        if not t:
            return
        # If a string line looks like "Term: long definition", keep ONLY the term key
        if ":" in t:
            t = t.split(":", 1)[0].strip()
        t = re.sub(r"^(?:[-*\u2022]+)\s*", "", t).strip()
        if not t or len(t) > 64:
            return
        tl = t.lower()
        if tl not in seen:
            seen.add(tl)
            terms.append(t)

    if isinstance(glossary, dict):
        for k in glossary.keys():
            _add(str(k))
    elif isinstance(glossary, (list, tuple)):
        for item in glossary:
            if isinstance(item, dict):
                _add(str(item.get("term") or item.get("name") or ""))
            else:
                _add(str(item or ""))
    elif isinstance(glossary, str):
        for ln in glossary.splitlines():
            _add(ln)
    return ", ".join(terms[:24])


def glossary_definition_leak(
    glossary: dict[str, str] | list[str] | str | None,
    candidate_text: str,
    source_text: str = "",
) -> bool:
    """Detect verbatim parroting (>=5 contiguous words) of glossary prose definitions not in source_text."""
    if not glossary or not candidate_text:
        return False
    defs: list[str] = []
    if isinstance(glossary, dict):
        defs = [str(v or "") for v in glossary.values()]
    elif isinstance(glossary, (list, tuple)):
        for item in glossary:
            if isinstance(item, dict):
                defs.append(str(item.get("meaning") or item.get("description") or item.get("value") or ""))
            elif isinstance(item, str) and ":" in item:
                defs.append(item.split(":", 1)[1])
    elif isinstance(glossary, str):
        for ln in glossary.splitlines():
            if ":" in ln:
                defs.append(ln.split(":", 1)[1])

    cand_words = re.findall(r"[a-z0-9]+", candidate_text.lower())
    if len(cand_words) < 5:
        return False
    cand_5 = {tuple(cand_words[i : i + 5]) for i in range(len(cand_words) - 4)}
    src_words = re.findall(r"[a-z0-9]+", (source_text or "").lower())
    src_5 = {tuple(src_words[i : i + 5]) for i in range(max(0, len(src_words) - 4))}

    for d in defs:
        dw = re.findall(r"[a-z0-9]+", d.lower())
        if len(dw) < 5:
            continue
        for i in range(len(dw) - 4):
            gram = tuple(dw[i : i + 5])
            if gram in cand_5 and gram not in src_5:
                return True
    return False


def infer_input_structure(
    source_text: str,
    *,
    requested_format: str | None = None,
    fallback_format: str = "post",
    target_words: int | None = None,
) -> dict[str, Any]:
    """Innately infer format, word budget, and structure hint directly from input shape.

    Avoids forcing callers to pass a mandatory `type` flag while honoring any explicit `format`
    override (`tagline`, `title`, `subtitle`, `email`, `prose`, `essay`, `post`, etc.).
    """
    cleaned = (source_text or "").strip()
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    paras = [p.strip() for p in re.split(r"\n\s*\n+", cleaned) if p.strip()]
    src_wc = max(1, len(cleaned.split()))

    req_fmt = (requested_format or "").strip()
    req_low = req_fmt.lower()
    explicit = bool(req_fmt) and req_low not in ("auto", "default")

    inferred_fmt = req_fmt if explicit else ""
    is_short_copy = False
    structure_hint = ""

    if not explicit:
        has_email_shape = bool(
            (lines and _EMAIL_GREETING_RE.match(lines[0])) or _EMAIL_SIGNOFF_RE.search(cleaned)
        )
        has_headings = bool(_HEADING_LINE_RE.search(cleaned))
        sent_breaks = len(re.findall(r"[.!?](?:\s+|$)", cleaned))

        if len(lines) == 1 and src_wc <= 12 and sent_breaks <= 1:
            inferred_fmt = "tagline" if src_wc <= 9 else "title"
            is_short_copy = True
            structure_hint = "Write a single crisp line matching the input length. No extra sentences or preamble."
        elif len(lines) <= 2 and src_wc <= 20 and sent_breaks <= 1 and not has_email_shape:
            inferred_fmt = "subtitle"
            is_short_copy = True
            structure_hint = "Keep it compact and punchy, matching the tight length of the input."
        elif has_email_shape:
            inferred_fmt = "email"
            structure_hint = "Preserve the natural email flow (greeting, concise body, and signoff if present)."
        elif has_headings or len(paras) >= 3:
            inferred_fmt = fallback_format if fallback_format and fallback_format not in ("auto", "general") else "prose"
            structure_hint = "Follow the paragraph and section rhythm of the input."
        else:
            inferred_fmt = fallback_format if fallback_format and fallback_format not in ("auto", "general") else "post"
    else:
        if req_low in ("tagline", "title", "headline", "subject", "subject_line", "cta"):
            is_short_copy = True
            structure_hint = "Write a single crisp line matching the input length. No extra sentences or preamble."
        elif req_low in ("subtitle", "subheadline", "short_copy", "short copy", "blurb", "caption"):
            is_short_copy = True
            structure_hint = "Keep it compact and punchy, matching the tight length of the input."
        elif "email" in req_low:
            structure_hint = "Preserve the natural email flow (greeting, concise body, and signoff if present)."

    if target_words and int(target_words) > 0:
        tw = int(target_words)
    elif is_short_copy:
        tw = max(3, src_wc)
    elif src_wc >= 45:
        # Proven breathing room (~1.45x) keeps longer drafts in the Pangram-human logit band without inflating short copy
        tw = max(116, min(700, int(round(src_wc * 1.45))))
    else:
        tw = max(12, src_wc)

    return {
        "format": inferred_fmt or "post",
        "target_words": tw,
        "is_short_copy": is_short_copy,
        "structure_hint": structure_hint,
        "source_words": src_wc,
    }


def build_prompt(
    facts: str,
    voice: str,
    target_words: int = 140,
    fmt: str = "post",
    context: str | None = None,
    glossary: dict[str, str] | list[str] | str | None = None,
    structure_hint: str | None = None,
) -> str:
    """Build the Pure-Base voice prompt template (shared by v3 human_faithful and legacy v1)."""
    norm_facts = normalize_sparse_notes(facts)
    guidelines = (
        "Guidelines: Write authentic, direct, self-contained prose covering ONLY the concrete facts below. "
        "No corporate hype, no em-dashes, no quote wrapping, no invented names or links, "
        "no trailing colon to missing media."
    )
    if structure_hint and structure_hint.strip():
        guidelines = f"{guidelines} {structure_hint.strip()}"
    parts = [
        f"Voice: {voice.strip()}",
        f"Format: {fmt.strip()} (~{int(target_words)} words)",
        guidelines,
    ]
    compact_terms = format_glossary_terms_compact(glossary)
    if compact_terms:
        parts.append(f"Keep exact terms: {compact_terms}")
    if context and context.strip():
        parts.append(f"Context:\n{detox_dashes_and_quotes(context.strip())}")
    parts.append(f"Facts:\n{norm_facts}")
    return "\n".join(parts) + "\n\nPost:\n"


def build_translate_prompt(
    source_draft: str,
    voice: str,
    target_words: int | None = None,
    fmt: str = "post",
    context: str | None = None,
    glossary: dict[str, str] | list[str] | str | None = None,
    structure_hint: str | None = None,
) -> str:
    """Build the proven Cond D+ 1-to-1 Anti-Copy Voice Translator prompt (prose -> target voice)."""
    src = (source_draft or "").strip()
    tw = int(target_words) if (target_words is not None and int(target_words) > 0) else max(4, len(src.split()))
    parts = [
        f"Voice: {voice.strip()}",
        f"Format: {fmt.strip()} (~{tw} words)",
    ]
    if structure_hint and structure_hint.strip():
        parts.append(f"Structure: {structure_hint.strip()}")
    compact_terms = format_glossary_terms_compact(glossary)
    if compact_terms:
        parts.append(f"Keep exact terms: {compact_terms}")
    if context and context.strip():
        parts.append(f"Context:\n{detox_dashes_and_quotes(context.strip())}")
    parts.append(f"Source draft:\n{src}")
    return (
        "\n".join(parts)
        + "\n\n"
        "Rewrite completely in the target voice with fresh natural sentence structure and cadence, "
        "preserving every fact, number, dollar figure, percentage, name, @handle, and URL verbatim "
        "(never copy source phrasing, invent nothing, drop nothing, no em-dashes):\n"
    )


def build_telegraphic_prompt(
    facts: str,
    voice: str,
    target_words: int | None = None,
    fmt: str = "post",
    context: str | None = None,
    glossary: dict[str, str] | list[str] | str | None = None,
    structure_hint: str | None = None,
) -> str:
    """Build the proven Cond D+ Telegraphic Lossless Facts prompt (bullets -> target voice)."""
    norm_facts = normalize_telegraphic_facts(facts)
    if target_words is not None and int(target_words) > 0:
        tw = int(target_words)
    else:
        fact_words = len(norm_facts.split())
        tw = max(40, int(round(fact_words * 1.25))) if fact_words > 0 else 140
    guidelines = (
        "Guidelines: Translate ONLY the telegraphic facts below into the target voice using fresh natural cadence. "
        "Preserve every single fact, number, dollar figure, percentage, name, @handle, and URL verbatim. "
        "Invent nothing, drop nothing, no em-dashes."
    )
    if structure_hint and structure_hint.strip():
        guidelines = f"{guidelines} {structure_hint.strip()}"
    parts = [
        f"Voice: {voice.strip()}",
        f"Format: {fmt.strip()} (~{tw} words)",
        guidelines,
    ]
    compact_terms = format_glossary_terms_compact(glossary)
    if compact_terms:
        parts.append(f"Keep exact terms: {compact_terms}")
    if context and context.strip():
        parts.append(f"Context:\n{detox_dashes_and_quotes(context.strip())}")
    parts.append(f"Atomic Facts:\n{norm_facts}")
    return "\n".join(parts) + "\n\nTranslated Post:\n"


def estimate_token_count(text: str, tokenizer: Any = None) -> int:
    """Exact token count when a HF tokenizer is available, conservative heuristic otherwise."""
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(text, add_special_tokens=True))
        except Exception:
            pass
    # Conservative BPE heuristic: ~3.5 chars/token (slightly overestimates to stay safely under 32k)
    words = len(text.split())
    by_chars = math.ceil(len(text) / 3.5)
    by_words = math.ceil(words * 1.38)
    return max(by_chars, by_words, 1)


def enforce_context_budget(
    prompt: str,
    *,
    max_model_len: int = MAX_MODEL_LEN,
    max_new_tokens: int = 512,
    tokenizer: Any = None,
    truncate_context: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Enforce the 32,768-token context ceiling (prompt + max_new_tokens <= max_model_len).

    If `truncate_context=True` and a `Context:` block is present, trims ONLY the `Context:`
    section so `Voice:`, `Guidelines:`, `Facts:`, and `Post:` remain intact. Otherwise raises
    `ValueError` when the prompt exceeds the available context budget.
    """
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1.")
    if max_new_tokens >= max_model_len:
        raise ValueError(f"max_new_tokens ({max_new_tokens}) must be less than max_model_len ({max_model_len}).")

    budget = max_model_len - max_new_tokens
    est_tokens = estimate_token_count(prompt, tokenizer=tokenizer)
    truncated = False

    if est_tokens > budget:
        ctx_match = re.search(r"(Context:\n)([\s\S]*?)(\n(?:Facts|Atomic Facts|Source draft):\n)", prompt)
        if truncate_context and ctx_match:
            prefix = prompt[: ctx_match.start(2)]
            ctx_body = ctx_match.group(2)
            suffix = prompt[ctx_match.end(2) :]
            overhead = estimate_token_count(prefix + suffix, tokenizer=tokenizer)
            avail = budget - overhead - 32
            if avail <= 0:
                raise ValueError(
                    f"Prompt without Context ({overhead} tokens) already exceeds context budget ({budget} tokens)."
                )
            # Trim context proportionally to fit budget
            keep_chars = max(int(len(ctx_body) * (avail / max(est_tokens - overhead, 1)) * 0.90), 64)
            trimmed_ctx = ctx_body[:keep_chars].rsplit(" ", 1)[0].strip() + " [...]"
            prompt = prefix + trimmed_ctx + suffix
            est_tokens = estimate_token_count(prompt, tokenizer=tokenizer)
            truncated = True
            # Final safety loop if heuristic was tight
            while est_tokens > budget and len(trimmed_ctx) > 80:
                trimmed_ctx = trimmed_ctx[: int(len(trimmed_ctx) * 0.8)].rsplit(" ", 1)[0].strip() + " [...]"
                prompt = prefix + trimmed_ctx + suffix
                est_tokens = estimate_token_count(prompt, tokenizer=tokenizer)

        if est_tokens > budget:
            raise ValueError(
                f"Prompt length (~{est_tokens} tokens) + max_new_tokens ({max_new_tokens}) "
                f"exceeds max_model_len ({max_model_len}). Shorten context or reduce max_new_tokens."
            )

    return prompt, {
        "prompt_tokens_est": est_tokens,
        "max_new_tokens": max_new_tokens,
        "max_model_len": max_model_len,
        "context_truncated": truncated,
    }


# ==============================================================================
# 4. ZERO-TELL TOKEN BAN & FAST CANDIDATE GUARDRAILS
# ==============================================================================

TIER1_SLOP_STEMS: tuple[str, ...] = (
    "delv", "delve", "delving", "delved", "tapestry", "tapestries", "testament",
    "paramount", "multifaceted", "kaleidoscope", "synergy", "synergies",
    "seamless", "seamlessly", "blazing", "effortlessly", "furthermore", "moreover",
)

# Punctuation-only decode-time bad words (NEVER ban English words mid-decode, which causes syntax holes like 'to into')
ZERO_TELL_PUNCT_BAD_WORDS: list[str] = [
    "\u2014", " \u2014", "\u2013", " \u2013", "--", " --",
    "\u201c", "\u201d",
]

# Legacy alias retained for backwards compatibility; runtime uses ZERO_TELL_PUNCT_BAD_WORDS + candidate ranking
ZERO_TELL_BAD_WORDS: list[str] = list(ZERO_TELL_PUNCT_BAD_WORDS)

STRUCTURAL_PATTERNS: list[tuple[str, str]] = [
    ("em_dash", r"[\u2014\u2013]|(?<!-)--(?!-)"),
    (
        "not_x_but_y",
        r"\b(?:not\s+(?:just|only|merely)\b.{1,65}\bbut\b|it(?:'s|\u2019s|\s+is)\s+not\s+(?:just|only|about)\b|doesn(?:'t|\u2019t)\s+just\b|goes\s+beyond\s+(?:just|simply|merely)\b|more\s+than\s+just\b)",
    ),
    (
        "dramatic_closer",
        r"\b(?:that\s+is\s+the\s+real\s+win|that\s+distinction\s+matters|read\s+that\s+again|let\s+that\s+sink\s+in|the\s+message\s+(?:was|is)\s+clear|the\s+future\s+looks\s+bright|exciting\s+times\s+(?:lie\s+)?ahead|a\s+step\s+in\s+the\s+right\s+direction|stops?\s+\w+ing\s+and\s+starts?\s+\w+ing)\b",
    ),
    (
        "pseudo_deep",
        r"\b(?:at\s+its\s+core|the\s+real\s+question\s+is|what\s+really\s+matters|the\s+heart\s+of\s+the\s+matter|the\s+deeper\s+issue|at\s+the\s+intersection\s+of|the\s+realities\s+of|in\s+a\s+world\s+where|in\s+today(?:'s|\u2019s)\s+(?:fast-paced|modern|digital|evolving|ever-evolving))\b",
    ),
    (
        "staged_runup",
        r"\b(?:let(?:'s|\u2019s)\s+(?:dive\s+in|explore|break\s+this\s+down|be\s+honest)|here(?:'s|\u2019s)\s+(?:the\s+thing|what\s+you\s+need\s+to\s+know|the\s+kicker|the\s+best\s+part)|without\s+further\s+ado|it\s+is\s+(?:important|worth)\s+(?:to\s+note|noting|mentioning)|this\s+is\s+where\s+it\s+gets\s+interesting)\b",
    ),
    (
        "arguing_no_one",
        r"\b(?:don(?:'t|\u2019t)\s+get\s+me\s+wrong|this\s+isn(?:'t|\u2019t)\s+(?:mainly\s+)?about|this\s+is\s+not\s+to\s+say|a\s+tempting\s+approach\s+would\s+be|one\s+might\s+be\s+tempted\s+to)\b",
    ),
    (
        "inflated_sig",
        r"\b(?:stands?\s+as\s+a\s+testament|a\s+(?:pivotal|crucial|defining)\s+moment|plays?\s+a\s+(?:key|crucial|pivotal|vital)\s+role|underscores?\s+(?:its|the)\s+importance|setting\s+the\s+stage\s+for|evolving\s+landscape|indelible\s+mark|continues?\s+to\s+thrive|lasting\s+legacy|broader\s+movement)\b",
    ),
    (
        "participle_tail",
        r",\s+(?:enabling|allowing|ensuring|empowering|streamlining|transforming|delivering|driving|highlighting|underscoring|emphasizing|reflecting|symbolizing|cultivating|fostering|encompassing|showcasing|elevating|navigating)\b",
    ),
    (
        "copula_dodge",
        r"\b(?:serves?\s+as\s+(?:a|an|the)|stands?\s+as\s+(?:a|an|the)|boasts?\s+(?:over|more\s+than|a\s+))\b",
    ),
    (
        "broken_grammar",
        r"\b(?:to\s+into|lets?\s+[a-z][a-z\s]{1,28}\s+to\s+[a-z]+)\b",
    ),
    (
        "markdown_or_meta",
        r"(?:\*\*[^*\n]{2,}\*\*|^#{1,4}\s|^(?:sure|certainly|of\s+course|here(?:'s|\u2019s|\s+is)\s+(?:the|a|your)|great\s+question|i\s+hope\s+this\s+helps|messaging\s+for|tone:|target\s+audience:|key\s+points?:))",
    ),
    ("curly_quote", r"[\u201c\u201d]"),
]

BANNED_LEXICON: list[str] = [
    "delve", "delves", "delving", "delved", "tapestry", "tapestries", "testament",
    "underscore", "underscores", "underscored", "underscoring",
    "pivotal", "paramount", "multifaceted", "intricate", "intricacies", "interplay", "meticulous",
    "meticulously", "vibrant", "enduring", "garner", "bolstered", "exemplifies", "nestled",
    "breathtaking", "stunning", "groundbreaking", "renowned", "must-visit", "profound",
    "showcase", "showcases", "showcasing", "myriad", "plethora", "beacon", "catalyst",
    "cornerstone", "kaleidoscope", "symphony", "crucible", "paradigm", "paradigm shift", "realm", "landscape",
    "leverage", "leverages", "leveraged", "leveraging", "utilize", "utilizes", "utilized", "utilizing",
    "seamless", "seamlessly", "effortless", "effortlessly", "robust", "holistic", "synergy", "synergies",
    "blazing-fast", "blazing fast", "competitive moat", "ai-powered", "game-changer", "game-changing",
    "cutting-edge", "next-generation", "state-of-the-art",
    "reimagine", "reimagines", "reimagining", "revolutionary", "revolutionize", "revolutionizes", "revolutionizing",
    "transformative", "supercharge", "supercharges", "turbocharge", "turbocharges",
    "unleash", "unleashes", "unleashing",
    "empower", "empowers", "empowered", "empowering",
    "streamline", "streamlines", "streamlined", "streamlining",
    "elevate", "elevates", "elevated", "elevating",
    "harness", "harnesses", "harnessed", "harnessing",
    "resilient", "grapple", "grapples", "grappled", "grappling",
    "strategic", "crucial", "navigate", "navigates", "navigating", "genuinely exciting",
    "we are thrilled", "we're thrilled", "we are excited to share", "we're excited to share",
    "we are excited to announce", "we're excited to announce", "thrilled to share", "excited to share",
    "with great pleasure", "faster than ever before",
    "thrilled to unveil", "thrilled to announce", "excited to unveil", "without sacrificing",
    "out of the box", "without compromise", "without the friction",
    "without friction", "keep pace with", "threat landscape", "spearhead", "spearheads", "spearheading",
    "navigate that noise", "mountains of", "ever-evolving", "double-edged sword", "deep dive", "dive into",
    "additionally", "furthermore", "moreover", "ultimately",
]

_BRO_EMOJI_RE = re.compile(r"[\U0001f92f\U0001f64f\U0001f680\U0001f525\U0001f4af]")
_CONTRIBUTOR_SHOUTOUT_RE = re.compile(r"\bthanks\s+to\s+@[a-z0-9_-]+", re.IGNORECASE)
_COMMENT_CTA_RE = re.compile(
    r"\b(?:(?:please\s+)?let\s+me\s+know\s+in\s+the\s+comments|leave\s+a\s+comment\s+below|before\s+we\s+begin)\b",
    re.IGNORECASE,
)
_MID_DOC_OPENER_RE = re.compile(
    r"(?:^(?:"
    r"thanks\s+for\s+reaching\s+out"
    r"|thanks[,!]\s+"
    r"|(?:hi|hey|hello|dear)\s+[A-Z]?"
    r"|sounds\s+good\b"
    r"|we(?:'re|\u2019re|\s+are)\s+(?:excited|thrilled)"
    r"|if\s+you\s+use\s+"
    r"|what\s+is\s+"
    r"|in\s+this\s+(?:article|post|guide|tutorial)"
    r"|before\s+we\s+begin"
    r")|\blet\s+me\s+know\s+in\s+the\s+comments\b)",
    re.IGNORECASE,
)
_STRIPPABLE_MID_DOC_GREETING_RE = re.compile(
    r"^(?:thanks\s+for\s+reaching\s+out[^.!?\n]*[.!?]\s+|(?:hi|hey|hello)\s+[A-Za-z0-9_.'-]{1,24}[,!]\s+|sounds\s+good[^.!?\n]*[.!?]\s+)",
    re.IGNORECASE,
)

_BANNED_LEX_SET: set[str] = {w.lower() for w in BANNED_LEXICON}
_STRUCTURAL_PATTERN_NAMES: set[str] = {name for name, _ in STRUCTURAL_PATTERNS}

_BANNED_LEX_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in sorted(set(BANNED_LEXICON))) + r")\b",
    re.IGNORECASE,
)

CORPUS_PRIOR_BRANDS: set[str] = {
    "anthropic", "claude", "opus", "sonnet", "haiku", "upwork", "amazon", "aws", "gcp",
    "google", "microsoft", "okta", "saml", "openai", "chatgpt", "meta", "nvidia", "stripe",
    "salesforce", "slack", "github", "gitlab", "notion", "figma", "linear", "databricks",
    "snowflake", "palantir", "cloudflare", "vercel", "zoom", "adobe", "shopify", "spotify",
    "uber", "airbnb", "netflix", "pfizer", "novartis", "jpmorgan", "goldman", "mckinsey",
    "accenture", "deloitte", "pwc", "kpmg", "cognizant", "infosys", "capgemini", "intuit",
    "aspen", "stanford", "mit", "harvard", "oxford", "cambridge", "pentagon", "nasa",
}

COMMON_CAP_WORDS: set[str] = {
    "the", "this", "that", "these", "those", "when", "where", "while", "what", "which", "who",
    "how", "why", "with", "without", "from", "into", "across", "during", "after", "before",
    "instead", "unlike", "every", "each", "many", "most", "some", "more", "less", "all", "both",
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "first",
    "second", "third", "new", "modern", "traditional", "legacy", "built", "designed", "runs",
    "run", "running", "our", "your", "their", "its", "we", "you", "they", "it", "for", "and",
    "but", "or", "if", "as", "at", "by", "in", "on", "to", "of", "no", "not", "yes", "so",
    "privacy", "security", "pricing", "overview", "performance", "speed", "reliability",
    "architecture", "deployment", "engineering", "research", "enterprise", "developers",
    "teams", "utilities", "companies", "customers", "organizations", "engineers", "scientists",
    "flat", "full", "simple", "direct", "early", "real", "fast", "clean", "clear", "open",
    "ai", "api", "ci", "pr", "prs", "fx", "cpu", "gpu", "oltp", "etl", "sku", "skus", "cad",
    "vpc", "soc", "rbac", "nda", "msa", "sla", "sdk", "cli", "llm", "llms", "ml", "ui", "ux",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday", "type", "ii", "iii", "iv", "v2", "v3", "pick", "evidence", "operator",
}

TOPIC_PRIOR_TERMS: list[str] = [
    "agentic", "ai agent", "ai agents", "large language model", "language model",
    "foundation model", "prompt injection", "anthropic", "claude", "chatbot",
    "artificial intelligence", "machine learning", "neural network", "llm", "llms",
    "openai", "chatgpt", "copilot", "transformer model",
]


def get_banned_token_ids(
    tokenizer: Any,
    *,
    ban_curly_quotes: bool = True,
    ban_tier1_words: bool = True,
) -> list[int]:
    """Scan a HF tokenizer vocabulary for em-dash, en-dash, '--', curly quotes, and Tier-1 slop tokens."""
    banned_ids: set[int] = set()
    vocab = tokenizer.get_vocab()
    tier1_set = set(TIER1_SLOP_STEMS)

    probe_strs = ["\u2014", " \u2014", "\u2014 ", "\u2013", " \u2013", "--", " --"]
    if ban_curly_quotes:
        probe_strs += ["\u201c", " \u201c", "\u201d", "\u201d "]
    if ban_tier1_words:
        for w in tier1_set:
            probe_strs += [w, " " + w, w.capitalize(), " " + w.capitalize()]

    for ps in probe_strs:
        ids = tokenizer.encode(ps, add_special_tokens=False)
        if len(ids) == 1:
            banned_ids.add(ids[0])

    # Handles both SentencePiece (Gemma-4) and GPT-2 byte-level BPE (Qwen3.5: \u2014 -> âĢĶ)
    byte_markers: tuple[str, ...] = ("\u2014", "\u2013", "--", "\u00e2\u0122")
    if ban_curly_quotes:
        byte_markers = byte_markers + ("\u201c", "\u201d")

    for tok_str, tid in vocab.items():
        if any(m in tok_str for m in byte_markers):
            try:
                dec = tokenizer.decode([tid])
            except Exception:
                dec = tok_str
            if (
                "\u2014" in dec
                or "\u2013" in dec
                or "--" in dec
                or (ban_curly_quotes and ("\u201c" in dec or "\u201d" in dec))
            ):
                banned_ids.add(tid)
        elif ban_tier1_words:
            clean = tok_str.lstrip("\u2581\u0120 ").lower()
            if clean in tier1_set:
                banned_ids.add(tid)

    return sorted(banned_ids)


def build_vllm_logit_bias(
    tokenizer: Any,
    *,
    penalty: float = -100.0,
    ban_curly_quotes: bool = True,
    ban_tier1_words: bool = True,
) -> dict[int, float]:
    """Build a vLLM-compatible `logit_bias` dictionary hard-banning Zero-Tell tokens."""
    return {
        tid: penalty
        for tid in get_banned_token_ids(
            tokenizer,
            ban_curly_quotes=ban_curly_quotes,
            ban_tier1_words=ban_tier1_words,
        )
    }


class ZeroTellLogitsProcessor(LogitsProcessor):
    """Hard-suppress em-dashes, en-dashes, '--', curly quotes, and Tier-1 slop tokens.

    Defaults to `damp_strength=0.0` (NO AntiPeak!) per Law 4 of our Pangram-4.1 validation.
    """

    def __init__(
        self,
        tokenizer: Any,
        damp_strength: float = 0.0,
        p2_threshold: float = 0.045,
        ban_curly_quotes: bool = True,
        ban_tier1_words: bool = True,
    ) -> None:
        self.damp_strength = damp_strength
        self.p2_threshold = p2_threshold
        self.banned_ids = get_banned_token_ids(
            tokenizer,
            ban_curly_quotes=ban_curly_quotes,
            ban_tier1_words=ban_tier1_words,
        )
        self._banned_tensor_cache: dict[Any, Any] = {}

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        if torch is None:
            raise RuntimeError("ZeroTellLogitsProcessor requires PyTorch.")
        if self.banned_ids:
            dev = scores.device
            if dev not in self._banned_tensor_cache:
                valid = [i for i in self.banned_ids if i < scores.shape[-1]]
                self._banned_tensor_cache[dev] = torch.tensor(valid, dtype=torch.long, device=dev)
            scores = scores.clone()
            scores.index_fill_(1, self._banned_tensor_cache[dev], -1e9)

        if self.damp_strength <= 0:
            return scores
        probs = torch.softmax(scores.float(), dim=-1)
        top2 = torch.topk(probs, k=2, dim=-1)
        mask = top2.values[:, 1] >= self.p2_threshold
        if mask.any():
            out = scores.clone()
            top1_idx = top2.indices[:, 0]
            rows = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            out[rows, top1_idx[rows]] -= self.damp_strength
            return out
        return scores


TRANSLATION_STOP_SEQUENCES: list[str] = [
    "\n\nRewrite ",
    "\n\nRecompose ",
    "\n\nTranslate ",
    "\n\nSource draft:",
    "\n\nAtomic Facts:",
    "\n\nTranslated ",
    "\n\nVoice:",
    "\n\nFormat:",
]

_PROMPT_ECHO_BLOCK_RE = re.compile(
    r"\n\s*\n\s*(?:Rewrite\b|Recompose\b|Translate\b|Source\s+draft\s*:|Atomic\s+Facts\s*:|Translated\s+(?:Post|Text|Draft)\s*:|Voice\s*:|Format\s*:|Context\s*:|Facts\s*:)[\s\S]*$",
    re.IGNORECASE,
)

_TRAILING_META_PAREN_RE = re.compile(
    r"\s*\((?:no\s+paraphrase(?:\s+flag)?|exact\s+facts?\s+preserved|no\s+em[-\s]?dashes?|target\s+voice|unmodified|verbatim)\)\s*$",
    re.IGNORECASE,
)

_PROMPT_ECHO_PHRASES: tuple[str, ...] = (
    "in the target voice",
    "in the destination voice",
    "no em-dashes",
    "no em dashes",
    "avoid em-dashes",
    "never copy source",
    "don't copy source",
    "do not copy source",
    "do not replicate source wording",
    "preserving every fact",
    "no paraphrase flag",
)

_STILTED_SWAP_WORDS: tuple[str, ...] = (
    "inaugural",
    "aforementioned",
    "heretofore",
    "commence",
    "bespoke",
)


def compute_translation_max_tokens(
    source_text: str,
    *,
    requested_max_tokens: int = 512,
    target_words: int | None = None,
    default_max_tokens: int = 512,
) -> int:
    """Scale generation token ceiling with safe headroom so vLLM NEVER hard-clips mid-sentence."""
    src_words = max(1, len((source_text or "").split()))
    ref_words = int(target_words) if (target_words and int(target_words) > 0) else src_words
    # Always grant >= 120 tokens headroom (2.4x target_words + 24) so short copy never truncates mid-clause;
    # enforce tight length via candidate ranking and complete-sentence trimming instead of hard token clips.
    ideal_cap = max(120, min(4096, int(ref_words * 2.4 + 24)))
    if requested_max_tokens == default_max_tokens:
        return ideal_cap
    if ref_words <= 80 and requested_max_tokens > max(ideal_cap, 224):
        return max(ideal_cap, 224)
    return max(120, min(int(requested_max_tokens), 8192))


def _has_leading_heading_line(text: str) -> bool:
    parts = [p.strip() for p in re.split(r"\n\s*\n+", (text or "").strip()) if p.strip()]
    if len(parts) < 2:
        return False
    first = parts[0]
    if "\n" in first:
        return False
    fw = first.split()
    return (1 <= len(fw) <= 9) and (not re.search(r"[.!?:]$", first))


def strip_unsolicited_heading(text: str, source_text: str | None = None) -> str:
    """Strip a spontaneous short blog title prepended by an essay-trained model when source had none."""
    t = (text or "").strip()
    if not source_text or not t:
        return t
    if _has_leading_heading_line(source_text):
        return t
    parts = [p.strip() for p in re.split(r"\n\s*\n+", t) if p.strip()]
    if len(parts) < 2:
        return t
    first = parts[0]
    rest = "\n\n".join(parts[1:]).strip()
    if "\n" not in first and (1 <= len(first.split()) <= 9) and not re.search(r"[.!?:]$", first):
        if len(rest.split()) >= max(8, int(len(source_text.split()) * 0.45)):
            return rest
    return t


def has_prompt_echo(text: str) -> bool:
    """Detect leaked instruction-template text from base-model over-generation on short inputs."""
    low = (text or "").lower()
    return any(p in low for p in _PROMPT_ECHO_PHRASES)


def _para_norm_tokens(p: str) -> tuple[str, list[str]]:
    norm = re.sub(r"[^a-z0-9\s]", "", (p or "").lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm, norm.split()


def _paragraphs_duplicate(p1: str, p2: str, *, threshold: float = 0.85) -> bool:
    """Return True if two paragraphs are normalized matches or share >85% overlap."""
    n1, w1 = _para_norm_tokens(p1)
    n2, w2 = _para_norm_tokens(p2)
    if not n1 or not n2:
        return False
    if n1 == n2:
        return True
    if min(len(w1), len(w2)) < 4:
        return False
    # Check bag-of-words Jaccard / overlap and longest common ratio
    s1, s2 = set(w1), set(w2)
    jaccard = len(s1 & s2) / max(len(s1 | s2), 1)
    if jaccard > threshold:
        return True
    if len(w1) >= 4 and len(w2) >= 4:
        g1 = {tuple(w1[i : i + 3]) for i in range(len(w1) - 2)}
        g2 = {tuple(w2[i : i + 3]) for i in range(len(w2) - 2)}
        min_g = min(len(g1), len(g2))
        if min_g > 0 and (len(g1 & g2) / min_g) > threshold:
            return True
    return False


def has_duplicate_paragraphs(text: str, *, threshold: float = 0.85) -> bool:
    """Return True if any two paragraphs in `text` are duplicates (exact normalized or >85% overlap)."""
    paras = [p.strip() for p in re.split(r"\n\s*\n+", (text or "").strip()) if p.strip()]
    if len(paras) < 2:
        return False
    for i in range(len(paras)):
        for j in range(i + 1, len(paras)):
            if _paragraphs_duplicate(paras[i], paras[j], threshold=threshold):
                return True
    return False


def dedup_repeated_paragraphs(text: str, *, threshold: float = 0.85) -> str:
    """Drop repeated/near-duplicate paragraphs (>85% overlap or exact normalized match), preserving order."""
    paras = [p.strip() for p in re.split(r"\n\s*\n+", (text or "").strip()) if p.strip()]
    if len(paras) < 2:
        return (text or "").strip()
    kept: list[str] = []
    for p in paras:
        if any(_paragraphs_duplicate(prev, p, threshold=threshold) for prev in kept):
            continue
        kept.append(p)
    return "\n\n".join(kept).strip()


def clean_generated_text(
    text: str,
    *,
    source_text: str | None = None,
    single_paragraph: bool = False,
    join_paragraphs: bool = False,
) -> str:
    """Trim accidental wrapper labels, trailing prompt-echo blocks, unsolicited headings, duplicate paras, or outer quotes."""
    t = (text or "").strip()
    t = _PROMPT_ECHO_BLOCK_RE.sub("", t).strip()
    t = _TRAILING_META_PAREN_RE.sub("", t).strip()
    t = re.sub(
        r"^(?:Tweet|Post|Translated Post|Rewritten Post|Output|Draft|Reply|Email|Article|Essay|Rewrite)\s*:\s*",
        "",
        t,
        flags=re.IGNORECASE,
    ).strip()
    t = re.sub(r"\n{3,}", "\n\n", t)
    if len(t) > 25 and ((t[0] == '"' and t[-1] == '"') or (t[0] == "\u201c" and t[-1] == "\u201d")):
        t = t[1:-1].strip()
    if source_text:
        t = strip_unsolicited_heading(t, source_text=source_text)
    t = dedup_repeated_paragraphs(t)
    if single_paragraph:
        paras = [p.strip() for p in re.split(r"\n\s*\n+", t) if p.strip()]
        if paras:
            t = " ".join(paras) if join_paragraphs else paras[0]
    return t.strip()


def _extract_entities_and_numbers(text: str) -> tuple[set[str], set[str]]:
    nums = set(re.findall(r"\$?\d+(?:[.,]\d+)?%?[kKmMbB]?\+?", text))
    caps: set[str] = set()
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9]*(?:[-'][A-Z][A-Za-z0-9]*)*)\b", text):
        w = m.group(1)
        wl = w.lower()
        if wl in COMMON_CAP_WORDS or len(w) <= 1:
            continue
        prefix = text[max(0, m.start() - 4) : m.start()]
        at_start = m.start() == 0 or bool(re.search(r'(?:[.!?\n:"\u201c]\s*)$', prefix))
        is_camel_or_brand = bool(re.search(r"[a-z][A-Z]", w)) or (wl in CORPUS_PRIOR_BRANDS)
        if (not at_start) or is_camel_or_brand:
            caps.add(wl)
    return caps, nums


def entity_lock_check(source_text: str, candidate_text: str) -> tuple[bool, list[str]]:
    """Reject corpus-prior brand leaks and hallucinated entities or numbers."""
    viols: list[str] = []
    src_low = source_text.lower()
    cand_low = candidate_text.lower()

    for brand in CORPUS_PRIOR_BRANDS:
        if re.search(rf"\b{re.escape(brand)}\b", cand_low) and not re.search(rf"\b{re.escape(brand)}\b", src_low):
            viols.append(f"brand_leak:{brand}")

    cand_caps, cand_nums = _extract_entities_and_numbers(candidate_text)
    src_words = set(re.findall(r"[a-z0-9]+", src_low))
    for ent in sorted(cand_caps):
        parts = re.findall(r"[a-z0-9]+", ent)
        if not any(p in src_words for p in parts):
            viols.append(f"new_entity:{ent}")

    src_num_digits = set(re.findall(r"\d+(?:\.\d+)?", source_text))
    for num in sorted(cand_nums):
        d = re.findall(r"\d+(?:\.\d+)?", num)
        if not d:
            continue
        val = d[0]
        if val in src_num_digits or val in {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10"}:
            continue
        if val == "2" and "2b" in src_low:
            continue
        viols.append(f"new_number:{num}")

    return len(viols) == 0, viols


def _term_present_stem(term: str, text_low: str) -> bool:
    """Match a term or its singular/plural inflection cleanly (e.g. 'ai agent' <-> 'ai agents')."""
    if re.search(rf"\b{re.escape(term)}\b", text_low):
        return True
    if term.endswith("s") and len(term) > 3:
        if re.search(rf"\b{re.escape(term[:-1])}\b", text_low):
            return True
    else:
        if re.search(rf"\b{re.escape(term)}s\b", text_low):
            return True
    return False


def topic_prior_check(source_text: str, candidate_text: str) -> tuple[bool, list[str]]:
    """Reject AI/tech topic bleed when writing on non-tech domains (singular/plural aware)."""
    src_low = (source_text or "").lower()
    cand_low = (candidate_text or "").lower()
    viols: list[str] = []
    for term in TOPIC_PRIOR_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", cand_low) and not _term_present_stem(term, src_low):
            viols.append(f"topic_bleed:{term}")
    if not re.search(r"\b(?:agent|agents|agentic|ai)\b", src_low) and re.search(r"\b(?:agents?)\b", cand_low):
        viols.append("topic_bleed:agent")
    return len(viols) == 0, viols


def number_preservation_check(source_text: str, candidate_text: str) -> tuple[bool, list[str]]:
    """Verify concrete percentages, dollar figures, and multi-digit numbers survive accurately."""
    cand_low = candidate_text.lower()
    important_nums: set[tuple[str, str]] = set()
    for m in re.finditer(
        r"(?:\$\d+(?:[.,]\d+)?[kKmMbB]?|\d+(?:\.\d+)?%|\b\d{2,}(?:,\d{3})*(?:\.\d+)?\b)",
        source_text,
    ):
        tok = m.group(0)
        digits = re.sub(r"[^0-9.]", "", tok)
        if digits:
            important_nums.add((tok, digits))
    missing: list[str] = []
    cand_digits = set(re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", candidate_text))
    cand_digits_norm = {d.replace(",", "") for d in cand_digits}
    for raw_tok, digits in sorted(important_nums):
        d_norm = digits.replace(",", "")
        if d_norm in cand_digits_norm:
            continue
        if "%" in raw_tok and (f"{d_norm} percent" in cand_low or f"{d_norm}%" in cand_low):
            continue
        missing.append(f"missing_num:{raw_tok}")
    severe = [m for m in missing if "%" in m or "$" in m]
    ok = (len(severe) == 0) and (len(missing) <= 1)
    return ok, missing


def editorial_slop_gate(
    text: str,
    source_text: str | None = None,
    allow_quotes: bool = False,
    min_words: int = 18,
) -> tuple[bool, list[str], float]:
    """Comprehensive 2026 Zero-Tell Gate (em-dashes, slop lexicon, structural patterns, entity-lock)."""
    t = text.strip()
    viols: list[str] = []

    if len(t.split()) < min_words:
        viols.append("too_short")

    if not allow_quotes:
        if t and t[0] in ('"', "\u201c"):
            viols.append("unsolicited_quote_wrap")
        elif is_quote_block(t):
            viols.append("unsolicited_quote_block")

    for name, pat in STRUCTURAL_PATTERNS:
        if re.search(pat, t, flags=re.IGNORECASE | re.MULTILINE):
            viols.append(name)

    lex_hits = sorted(set(m.group(0).lower() for m in _BANNED_LEX_RE.finditer(t)))
    for w in lex_hits:
        viols.append(f"slop_word:{w}")

    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if len(s.strip().split()) >= 3]
    if len(sents) >= 3:
        starters = [re.sub(r"[^a-z]", "", s.split()[0].lower()) for s in sents]
        for i in range(len(starters) - 2):
            if starters[i] and starters[i] == starters[i + 1] == starters[i + 2]:
                viols.append("repeated_openers")
                break

    slens = [len(s.split()) for s in sents]
    if len(slens) >= 3:
        mu = sum(slens) / len(slens)
        burst = math.sqrt(sum((x - mu) ** 2 for x in slens) / len(slens))
    else:
        burst = 5.0
    if len(slens) >= 4 and burst < 2.8:
        viols.append("flat_rhythm")

    if source_text is not None:
        ent_ok, ent_viols = entity_lock_check(source_text, t)
        if not ent_ok:
            viols.extend(ent_viols)

    return len(viols) == 0, viols, round(burst, 2)


def evaluate_candidate(
    candidate: str,
    source_text: str,
    facts: str,
    target_words: int | None = None,
) -> dict[str, Any]:
    """Run all fast deterministic inference guard checks on a single generated candidate."""
    cleaned = clean_generated_text(candidate)
    min_w = max(12, min(18, int((target_words or 80) * 0.35)))
    slop_ok, slop_viols, burst = editorial_slop_gate(
        cleaned,
        source_text=source_text,
        allow_quotes=False,
        min_words=min_w,
    )
    ent_ok, ent_viols = entity_lock_check(source_text, cleaned)
    top_ok, top_viols = topic_prior_check(source_text, cleaned)
    num_ok, num_viols = number_preservation_check(facts, cleaned)
    dangling = has_dangling_colon(cleaned)
    orphan, orphan_why = has_orphan_reference(cleaned)

    all_viols = list(dict.fromkeys(slop_viols + ent_viols + top_viols + num_viols))
    if dangling and "dangling_colon" not in all_viols:
        all_viols.append("dangling_colon")
    if orphan and orphan_why and orphan_why not in all_viols:
        all_viols.append(orphan_why)

    cost = 0.0
    if not ent_ok:
        cost += 12.0 * len(ent_viols)
    if not top_ok:
        cost += 10.0 * len(top_viols)
    if not num_ok:
        cost += 6.0 * len(num_viols)
    if not slop_ok:
        cost += 3.0 * len(slop_viols)
    if dangling:
        cost += 9.0
    if orphan:
        cost += 7.0

    words = len(cleaned.split())
    if target_words and target_words > 0:
        # Mild length-drift tiebreaker so clean candidates closer to target length win
        cost += min(abs(words - target_words) / max(target_words, 20), 2.0) * 0.5

    passed_all = ent_ok and top_ok and num_ok and slop_ok and (not dangling) and (not orphan)
    return {
        "text": cleaned,
        "cost": round(cost, 4),
        "passed_all": passed_all,
        "entity_ok": ent_ok,
        "topic_ok": top_ok,
        "number_ok": num_ok,
        "slop_ok": slop_ok,
        "dangling_colon": dangling,
        "orphan_ref": orphan,
        "burstiness_std": burst,
        "words": words,
        "violations": all_viols,
    }


def select_best_candidate(
    candidates: list[str],
    source_text: str,
    facts: str,
    target_words: int | None = None,
) -> dict[str, Any]:
    """Select the cleanest guard-passing candidate from a K-candidate generation batch."""
    if not candidates:
        raise ValueError("candidates list must not be empty.")
    scored = [
        evaluate_candidate(c, source_text=source_text, facts=facts, target_words=target_words)
        for c in candidates
    ]
    best_idx = min(range(len(scored)), key=lambda i: (not scored[i]["passed_all"], scored[i]["cost"], i))
    best = scored[best_idx]
    return {
        "text": best["text"],
        "chosen_index": best_idx,
        "passed_all_guards": best["passed_all"],
        "guards": {
            "passed_all": best["passed_all"],
            "entity_ok": best["entity_ok"],
            "topic_ok": best["topic_ok"],
            "number_ok": best["number_ok"],
            "slop_ok": best["slop_ok"],
            "dangling_colon": best["dangling_colon"],
            "orphan_ref": best["orphan_ref"],
            "violations": best["violations"],
            "candidates_generated": len(candidates),
            "chosen_index": best_idx,
        },
        "all_scores": scored,
    }


# ==============================================================================
# 5. COND D+ DETERMINISTIC 1-TO-1 FAITHFULNESS & ANTI-COPY GUARD SUITE
# ==============================================================================

_ANCHOR_URL_RE = re.compile(r"https?://[^\s)\]>\"']+", re.IGNORECASE)
_ANCHOR_BARE_DOMAIN_RE = re.compile(
    r"\b(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    r"(?:com|dev|io|ai|org|net|co|app|gg|sh|xyz|gov|edu)(?:/[^\s)\]>\"']*)?",
    re.IGNORECASE,
)
_ANCHOR_HANDLE_RE = re.compile(r"(?<![A-Za-z0-9_.-])@[A-Za-z0-9_][A-Za-z0-9_-]{1,}")
_ANCHOR_DOLLAR_RE = re.compile(
    r"\$\d+(?:,\d{3})*(?:\.\d+)?(?:[kKmMbB])?\+?(?:/(?:mo|month|yr|year|hr|day|wk|GB|1M))?"
)
_ANCHOR_PERCENT_RE = re.compile(r"\b\d+(?:\.\d+)?%")
_ANCHOR_NUMBER_RE = re.compile(
    r"\b\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?(?:[kKmMbBxX]|ms|Gbps|GB|MB|cm|\u00b0C)?\b"
)
_ANCHOR_ENTITY_RE = re.compile(r"\b([A-Z][A-Za-z0-9]*(?:[-./'][A-Za-z0-9]+)*)\b")

_CONTRACTIONS_IGNORE: set[str] = {
    "we're", "i'm", "it's", "that's", "don't", "doesn't", "didn't", "won't", "can't", "couldn't",
    "wouldn't", "shouldn't", "they're", "you're", "he's", "she's", "there's", "here's", "what's",
    "we've", "i've", "they've", "you've", "we'll", "i'll", "they'll", "you'll", "isn't", "aren't",
    "wasn't", "weren't", "haven't", "hasn't", "hadn't", "let's", "who's", "where's", "when's",
    "how's", "ain't", "y'all",
}

_ABBREV_MAP: dict[str, str] = {
    "vc": "venture capital",
    "mrr": "monthly recurring revenue",
    "llms": "language models",
    "llm": "language model",
    "ai": "artificial intelligence",
    "sf": "san francisco",
    "pr": "pull request",
    "prs": "pull requests",
}

_ANCHOR_STOP_ENTS: set[str] = {
    "a", "an", "the", "i", "we", "you", "they", "he", "she", "it", "in", "on", "at", "by", "to",
    "for", "of", "and", "or", "but", "if", "as", "is", "are", "was", "were", "be", "been", "this",
    "that", "these", "those", "here", "there", "when", "where", "while", "what", "which", "who",
    "how", "why", "many", "most", "some", "more", "less", "all", "both", "each", "every", "other",
    "another", "such", "once", "over", "under", "after", "before", "during", "through", "between",
    "within", "without", "across", "rather", "instead", "unlike", "although", "whereas", "because",
    "however", "moreover", "furthermore", "additionally", "meanwhile", "comparing", "hosting",
    "measuring", "integrating", "treating", "renting", "switching", "building", "running", "serving",
    "keeping", "making", "using", "taking", "giving", "getting", "seeing", "finding", "working",
    "moving", "starting", "stopping", "paying", "charging", "selling", "buying", "writing", "reading",
    "sales", "developers", "engineers", "founders", "teams", "users", "customers", "researchers",
    "bakers", "collectors", "crews", "watchmakers", "clinics", "field", "modern", "healthy",
    "traditional", "prominent", "controlled", "acoustic", "childhood", "structural", "unreinforced",
    "sourdough", "refrigerating", "increasing", "silicon", "solar", "battery", "full", "total",
    "average", "median", "daily", "monthly", "annual", "year", "years", "month", "months", "week",
    "weeks", "day", "days", "hour", "hours", "minute", "minutes", "second", "seconds",
    "post", "draft", "source", "article", "section", "essay", "tweet", "thread", "voice", "format",
    "facts", "guidelines", "note", "notes", "summary", "update", "launch", "beta", "alpha",
    "us", "uk", "eu", "ok", "tv", "id", "pm", "am", "vs",
} | COMMON_CAP_WORDS | _CONTRACTIONS_IGNORE

_TRIVIAL_SMALL_NUMS: set[str] = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"}


def _norm_anchor_url(u: str) -> str:
    s = u.strip().rstrip(".,;:!?)\"'")
    s = re.sub(r"^https?://", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^www\.", "", s, flags=re.IGNORECASE)
    return s.rstrip("/").lower()


def _extract_num_digits(tok: str) -> str:
    m = re.search(r"\d+(?:,\d{3})*(?:\.\d+)?", tok)
    return m.group(0).replace(",", "") if m else ""


def _expand_scaled_number(tok: str) -> str | None:
    """Expand shorthand like '42k' -> '42000' or '1.4m' -> '1400000'."""
    tl = tok.strip().lower().replace(",", "")
    if len(tl) < 2:
        return None
    suffix = tl[-1]
    body = tl[:-1]
    mult = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}.get(suffix)
    if mult is None:
        return None
    try:
        val = float(body) * mult
    except ValueError:
        return None
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:g}"


_COMMON_SENTENCE_STARTERS: set[str] = {
    "hit", "write", "ship", "shipped", "build", "cut", "fix", "fixed", "add", "added",
    "remove", "removed", "keep", "make", "use", "try", "upload", "train", "trained",
    "effective", "starting", "switching", "small", "private", "cold", "fast", "good",
    "great", "best", "worst", "biggest", "largest", "last", "next", "today", "tomorrow",
    "yesterday", "please", "thanks", "thank", "sorry", "hello", "hi", "hey", "dear",
    "check", "look", "see", "read", "save", "pause", "stop", "start", "move", "moved",
    "delete", "deleted", "deleting", "replace", "replaced", "show", "tell", "ask", "send",
    "share", "launch", "launched", "release", "released", "update", "updated", "upgrade",
    "cloud", "server", "servers", "data", "code", "writing", "prompted", "chat", "model",
    "models", "voice", "voices", "only", "just", "still", "never", "always", "almost",
    "maybe", "perhaps", "basically", "actually", "honestly", "finally", "eventually",
    "everyone", "nobody", "someone", "anyone", "nothing", "everything", "something",
    "zero", "free", "paid", "solo", "open", "closed", "short", "long", "high", "low",
    "better", "worse", "faster", "slower", "simpler", "harder", "easier", "cheaper",
    "real", "fake", "true", "false", "wrong", "right", "clear", "blunt", "direct",
    "explicit", "implicit", "plain", "raw", "fresh", "clean", "dirty", "broken",
    "in", "on", "at", "by", "to", "for", "of", "and", "or", "but", "so", "yet", "nor",
}

_SHORT_PHRASE_STOPWORDS: set[str] = (
    _ANCHOR_STOP_ENTS
    | _COMMON_SENTENCE_STARTERS
    | {
        "has", "have", "had", "does", "did", "do", "can", "could", "will", "would", "should",
        "may", "might", "must", "shall", "get", "got", "goes", "went", "gone", "come", "came",
        "being", "into", "onto", "from", "with", "about", "around", "under", "over", "after",
        "before", "during", "since", "until", "while", "where", "when", "than", "then", "also",
        "very", "really", "quite", "much", "well", "too", "even", "now", "here", "there",
        "their", "ours", "yours", "mine", "myself", "ourselves", "yourself", "itself",
        "thing", "things", "stuff", "way", "ways", "time", "times", "lot", "lots", "part",
        "point", "case", "work", "works", "worked", "need", "needs", "want", "wants", "like",
        "own", "same", "different", "single", "double", "extra", "super", "pretty", "quite",
    }
)

_HIGH_SIGNAL_SHORT_PHRASE_RE = re.compile(
    r"\b("
    r"(?:free|paid)\s+(?:tier|plan|ads?|marketing|trials?|users?)"
    r"|(?:zero|no)\s+paid\s+ads?"
    r"|(?:private|custom|local)\s+(?:lora|model|voice|adapter)"
    r"|state\s+(?:machine|checkpoints?)"
    r"|single[- ]writer(?:\s+ceiling)?"
    r"|cold[- ]start(?:\s+errors?)?"
    r"|sticky[- ]header"
    r"|vpc\s+peering"
    r"|api\s+key(?:\s+setup)?"
    r"|paying\s+(?:teams?|customers?|users?)"
    r"|background\s+job(?:\s+queue)?"
    r")\b",
    re.IGNORECASE,
)


def _extract_short_key_phrases(text: str) -> list[str]:
    """Extract crisp distinctive non-numeric key phrases for short-form anchor recall."""
    words = (text or "").split()
    if len(words) > 35:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for m in _HIGH_SIGNAL_SHORT_PHRASE_RE.finditer(text or ""):
        p = re.sub(r"\s+", " ", m.group(1).strip().lower())
        if p and p not in seen:
            seen.add(p)
            found.append(p)
    return found[:4]


def _anchor_phrase_in_text(phrase: str, cand_text: str) -> bool:
    """Stem-flexible concept match: passes natural paraphrases ('free plan' for 'free tier') while catching full drops."""
    cand_low = (cand_text or "").lower()
    p_low = phrase.lower().strip()
    if p_low in cand_low:
        return True
    cand_tokens = set(re.findall(r"[a-z0-9]+", cand_low))
    cand_stems = set(cand_tokens) | {w[:-1] for w in cand_tokens if len(w) >= 3 and w.endswith("s")}
    # Normalize common synonyms for high-signal concepts
    syn_map = {
        "tier": {"tier", "plan", "version", "freemium"},
        "ads": {"ad", "ads", "advertising", "marketing", "spend"},
        "ad": {"ad", "ads", "advertising", "marketing", "spend"},
        "lora": {"lora", "adapter", "weights"},
        "free": {"free", "freemium", "unpaid"},
        "paid": {"paid", "ad", "ads", "advertising", "marketing"},
        "paying": {"paying", "paid", "subscribed", "active"},
        "teams": {"team", "teams", "company", "companies", "customer", "customers", "org", "orgs"},
    }
    p_words = [w for w in re.findall(r"[a-z0-9]+", p_low) if w not in {"zero", "no", "a", "the", "of"}]
    if not p_words:
        return True
    # Check if at least one distinctive word (and head noun or its synonym) survives
    head = p_words[-1]
    head_stem = head[:-1] if len(head) >= 3 and head.endswith("s") else head
    head_alts = syn_map.get(head, {head, head_stem})
    head_hit = bool(head_alts & cand_stems)
    if head_hit:
        return True
    # For 2-word phrases like "free tier", accept if modifier + synonym (e.g. "freemium") appears
    for w in p_words:
        w_stem = w[:-1] if len(w) >= 3 and w.endswith("s") else w
        if w in ("free", "paid") and w in cand_stems:
            # Modifier alone counts only if paired with another content match or synonym
            if any(alt in cand_stems for alt in syn_map.get(head, set())):
                return True
        elif w not in _SHORT_PHRASE_STOPWORDS and w_stem in cand_stems and len(w_stem) >= 4:
            return True
    return False


def extract_anchors(text: str, *, include_sentence_start_proper: bool = False) -> dict[str, list[str]]:
    """Extract deterministic factual anchors (URLs, @handles, $amounts, %, numbers, named entities, short key phrases)."""
    t = text or ""
    urls_raw: list[str] = []
    spans: list[tuple[int, int]] = []
    for m in _ANCHOR_URL_RE.finditer(t):
        nu = _norm_anchor_url(m.group(0))
        if nu and "." in nu:
            urls_raw.append(nu)
            spans.append(m.span())
    for m in _ANCHOR_BARE_DOMAIN_RE.finditer(t):
        if any(s <= m.start() < e for s, e in spans):
            continue
        nu = _norm_anchor_url(m.group(0))
        if nu and nu not in urls_raw and not re.match(r"^\d+\.\d+", nu):
            urls_raw.append(nu)
            spans.append(m.span())

    # Mask URLs before extracting handles/numbers/entities so URL paths don't create bogus anchors
    masked = list(t)
    for s, e in spans:
        for i in range(s, e):
            masked[i] = " "
    t_no_url = "".join(masked)

    handles = sorted(set(m.group(0).lower() for m in _ANCHOR_HANDLE_RE.finditer(t_no_url)))
    t_no_handle = _ANCHOR_HANDLE_RE.sub(" ", t_no_url)

    dollars = sorted(set(m.group(0) for m in _ANCHOR_DOLLAR_RE.finditer(t_no_handle)))
    t_no_dollar = _ANCHOR_DOLLAR_RE.sub(" ", t_no_handle)

    percents = sorted(set(m.group(0) for m in _ANCHOR_PERCENT_RE.finditer(t_no_dollar)))
    t_no_pct = _ANCHOR_PERCENT_RE.sub(" ", t_no_dollar)

    nums_set: set[str] = set()
    for m in _ANCHOR_NUMBER_RE.finditer(t_no_pct):
        tok = m.group(0)
        before = t_no_pct[m.start() - 1] if m.start() > 0 else " "
        after = t_no_pct[m.end()] if m.end() < len(t_no_pct) else " "
        if before.isalpha() or after.isalpha() or before in ("-", "_") or after in ("-", "_"):
            if not (
                after == "-"
                and re.match(
                    r"^-(?:hour|week|year|word|day|month|minute|second|to)\b",
                    t_no_pct[m.end() :],
                    re.IGNORECASE,
                )
            ):
                continue
        if tok == "1":
            continue
        nums_set.add(tok)

    total_wc = len(t_no_handle.split())
    ents: set[str] = set()
    for m in _ANCHOR_ENTITY_RE.finditer(t_no_handle):
        w = m.group(1).rstrip(".,;:!?")
        wl = w.lower()
        if len(w) <= 1 or wl in _ANCHOR_STOP_ENTS or wl in _BANNED_LEX_SET:
            continue
        if not any(c.isalpha() for c in w):
            continue
        prefix = t_no_handle[max(0, m.start() - 8) : m.start()]
        at_start = m.start() == 0 or bool(
            re.search(r'(?:[.!?\n:"\u201c]\s*|(?:^|\n)\s*(?:[-*\u2022]|\d+[.)])\s+)$', prefix)
        )
        is_special = (
            bool(re.search(r"[a-z][A-Z]", w))
            or bool(re.search(r"[A-Za-z]\d|\d[A-Za-z]", w))
            or (w.isupper() and len(w) >= 2)
            or ("-" in w)
            or (wl in CORPUS_PRIOR_BRANDS)
        )
        # On short source copy, also preserve sentence-start product/proper names (e.g. 'Prosode', 'VelaDB')
        # that are not common English sentence starters (never applied to candidate hallucination checks!).
        is_short_proper = (
            include_sentence_start_proper
            and at_start
            and total_wc <= 35
            and len(w) >= 3
            and wl not in _COMMON_SENTENCE_STARTERS
            and not wl.endswith(("ing", "ed", "ly", "s"))
        )
        if (not at_start) or is_special or is_short_proper:
            ents.add(w)

    phrases = _extract_short_key_phrases(t_no_handle)

    return {
        "urls": sorted(set(urls_raw)),
        "handles": handles,
        "dollars": dollars,
        "percents": percents,
        "numbers": sorted(nums_set),
        "entities": sorted(ents),
        "phrases": phrases,
    }


def _anchor_dollar_in_text(dollar_tok: str, cand_text: str) -> bool:
    cand_low = cand_text.lower()
    cand_nocomma = cand_low.replace(",", "")
    d = _extract_num_digits(dollar_tok)
    if not d:
        return True
    if f"${d}" in cand_nocomma or f"$ {d}" in cand_nocomma:
        return True
    try:
        val = float(d)
        if 0 < val < 1.0:
            cents = round(val * 100)
            if abs(val * 100 - cents) < 1e-3 and re.search(rf"\b{cents}\s*(?:cents?|\u00a2)\b", cand_low):
                return True
        if val == 0.0 and re.search(r"(?:\$0(?:\.00)?|\bzero\b|\bfree\b|\bnothing\b)", cand_low):
            return True
    except ValueError:
        pass
    if re.search(rf"(?<!\d){re.escape(d)}(?!\d)", cand_nocomma):
        return True
    return False


def _anchor_percent_in_text(pct_tok: str, cand_text: str) -> bool:
    cand_low = cand_text.lower().replace(",", "")
    d = _extract_num_digits(pct_tok)
    if not d:
        return True
    if f"{d}%" in cand_low or f"{d} percent" in cand_low or f"{d} per cent" in cand_low:
        return True
    if d == "50" and re.search(r"\b(?:half|in half)\b", cand_low):
        return True
    return False


def _anchor_number_in_text(num_tok: str, cand_text: str) -> bool:
    cand_low = cand_text.lower().replace(",", "")
    tok_low = num_tok.lower().replace(",", "")
    if tok_low in cand_low:
        return True
    if tok_low == "2x" and re.search(r"\b(?:2x|twice|double|doubled|two times)\b", cand_low):
        return True
    if tok_low == "1/3" and re.search(r"\b(?:1/3|one-third|one third|a third)\b", cand_low):
        return True
    if tok_low == "1.4m" and re.search(r"\b1\.4\s*(?:m|million)\b", cand_low):
        return True
    if tok_low == "128k" and re.search(r"\b(?:128k|128000)\b", cand_low):
        return True
    # Bidirectional shorthand alias: 42k <-> 42000, 1.4m <-> 1400000
    expanded = _expand_scaled_number(tok_low)
    if expanded and re.search(rf"(?<!\d){re.escape(expanded)}(?!\d)", cand_low):
        return True
    d = _extract_num_digits(tok_low)
    if d:
        if re.search(rf"(?<!\d){re.escape(d)}(?!\d)", cand_low):
            return True
        try:
            v = float(d)
            if v >= 1000 and abs(v % 1000) < 1e-6:
                k_str = f"{int(round(v / 1000))}k"
                if re.search(rf"(?<!\d){re.escape(k_str)}\b", cand_low):
                    return True
            if v >= 1_000_000:
                m_str = f"{v / 1_000_000:g}"
                if re.search(rf"(?<!\d){re.escape(m_str)}\s*(?:m|million)\b", cand_low):
                    return True
        except ValueError:
            pass
    spelled = {
        "2": "two", "3": "three", "4": "four", "5": "five",
        "6": "six", "7": "seven", "8": "eight", "9": "nine", "10": "ten",
    }
    if d in spelled and re.search(rf"\b{spelled[d]}\b", cand_low):
        return True
    return False


def _anchor_entity_in_text(ent: str, cand_text: str) -> bool:
    cand_low = cand_text.lower()
    el = ent.lower()
    if el in cand_low:
        return True
    if el in _ABBREV_MAP and _ABBREV_MAP[el] in cand_low:
        return True
    el_sp = re.sub(r"[-_/]+", " ", el)
    cand_sp = re.sub(r"[-_/]+", " ", cand_low)
    if el_sp in cand_sp:
        return True
    return False


def non_anchor_4gram_copy_ratio(source_text: str, candidate_text: str) -> float:
    """Compute 4-gram surface copy overlap after masking URLs & @handles so anchor copies aren't penalized."""
    clean_x = re.sub(r"https?://\S+|@\w+", " ", (source_text or "").lower())
    clean_y = re.sub(r"https?://\S+|@\w+", " ", (candidate_text or "").lower())
    wx = re.findall(r"[a-z]+", clean_x)
    wy = re.findall(r"[a-z]+", clean_y)
    if len(wy) < 4 or len(wx) < 4:
        return 0.0
    sx = {tuple(wx[i : i + 4]) for i in range(len(wx) - 3)}
    sy = [tuple(wy[i : i + 4]) for i in range(len(wy) - 3)]
    hits = sum(1 for g in sy if g in sx)
    return round(hits / max(len(sy), 1), 4)


def audit_faithfulness_1to1(
    source_text: str,
    candidate_text: str,
    *,
    glossary: dict[str, str] | list[str] | str | None = None,
    is_span_reroll: bool = False,
) -> dict[str, Any]:
    """Deterministic Cond D+ 1-to-1 Anchor Fact Recall, Zero-Hallucination & Anti-Copy Audit."""
    src_a = extract_anchors(source_text, include_sentence_start_proper=True)
    cand_a = extract_anchors(candidate_text, include_sentence_start_proper=False)
    src_low = (source_text or "").lower()
    glossary_text = format_glossary_block(glossary) if glossary else ""
    glossary_low = glossary_text.lower()
    allowed_low = f"{src_low}\n{glossary_low}" if glossary_low else src_low
    allowed_nocomma = allowed_low.replace(",", "")
    glossary_a = extract_anchors(glossary_text) if glossary_text else {
        "urls": [], "handles": [], "dollars": [], "percents": [], "numbers": [], "entities": [], "phrases": []
    }
    cand_low = (candidate_text or "").lower()

    # 1. Anchor Recall (strictly against source_text — never require glossary terms)
    missing_urls = [u for u in src_a["urls"] if u not in cand_low.replace("www.", "")]
    missing_handles = [h for h in src_a["handles"] if h not in cand_low]
    missing_dollars = [d for d in src_a["dollars"] if not _anchor_dollar_in_text(d, candidate_text)]
    missing_percents = [p for p in src_a["percents"] if not _anchor_percent_in_text(p, candidate_text)]
    missing_numbers = [n for n in src_a["numbers"] if not _anchor_number_in_text(n, candidate_text)]
    missing_entities = [e for e in src_a["entities"] if not _anchor_entity_in_text(e, candidate_text)]
    missing_phrases = [p for p in src_a.get("phrases", []) if not _anchor_phrase_in_text(p, candidate_text)]

    tot_urls = len(src_a["urls"])
    tot_handles = len(src_a["handles"])
    tot_num_money = len(src_a["dollars"]) + len(src_a["percents"]) + len(src_a["numbers"])
    tot_ents = len(src_a["entities"])
    tot_phrases = len(src_a.get("phrases", []))
    tot_anchors = tot_urls + tot_handles + tot_num_money + tot_ents + tot_phrases

    missed_num_money = len(missing_dollars) + len(missing_percents) + len(missing_numbers)
    missed_total = len(missing_urls) + len(missing_handles) + missed_num_money + len(missing_entities) + len(missing_phrases)
    retained_total = max(tot_anchors - missed_total, 0)
    anchor_recall = (retained_total / tot_anchors) if tot_anchors > 0 else 1.0

    # 2. Hallucination Detection (merges glossary keys/values into allowed vocabulary without requiring them)
    src_url_set = set(src_a["urls"]) | set(glossary_a["urls"])
    halluc_urls = [
        u for u in cand_a["urls"]
        if (u not in src_url_set) and (u not in allowed_low.replace("www.", ""))
    ]

    src_handle_set = set(src_a["handles"]) | set(glossary_a["handles"])
    halluc_handles = [h for h in cand_a["handles"] if h not in src_handle_set]

    src_all_digits = set(re.findall(r"\d+(?:\.\d+)?", allowed_nocomma))
    for dol in src_a["dollars"] + glossary_a["dollars"]:
        dd = _extract_num_digits(dol)
        try:
            v = float(dd)
            if 0 < v < 1.0:
                src_all_digits.add(str(round(v * 100)))
            if v == 0.0:
                src_all_digits.add("0")
        except ValueError:
            pass
    for num in src_a["numbers"] + glossary_a["numbers"]:
        exp = _expand_scaled_number(num)
        if exp:
            src_all_digits.add(exp)
    if re.search(r"\b(?:half|in half)\b", allowed_low):
        src_all_digits.add("50")
    if re.search(r"\b(?:twice|double|doubled)\b", allowed_low):
        src_all_digits.add("2")
    if re.search(r"\b(?:one-third|one third)\b", allowed_low):
        src_all_digits.update({"1", "3"})

    halluc_dollars: list[str] = []
    for dol in cand_a["dollars"]:
        dd = _extract_num_digits(dol)
        if dd and dd not in src_all_digits:
            exp = _expand_scaled_number(dol.lstrip("$"))
            if not (exp and exp in src_all_digits):
                halluc_dollars.append(dol)

    halluc_percents: list[str] = []
    for pct in cand_a["percents"]:
        dd = _extract_num_digits(pct)
        if dd and dd not in src_all_digits:
            halluc_percents.append(pct)

    halluc_numbers: list[str] = []
    for num in cand_a["numbers"]:
        dd = _extract_num_digits(num)
        if not dd or dd in src_all_digits:
            continue
        exp = _expand_scaled_number(num)
        if exp and (exp in src_all_digits or exp in allowed_nocomma):
            continue
        has_unit = bool(re.search(r"(?:[kKmMbBxX]|ms|Gbps|GB|MB|cm|\u00b0C)$", num))
        if (dd in _TRIVIAL_SMALL_NUMS) and not has_unit:
            continue
        halluc_numbers.append(num)

    halluc_entities: list[str] = []
    for brand in CORPUS_PRIOR_BRANDS:
        if re.search(rf"\b{re.escape(brand)}\b", cand_low) and not re.search(rf"\b{re.escape(brand)}\b", allowed_low):
            halluc_entities.append(f"brand:{brand}")

    src_words_alnum = set(re.findall(r"[a-z0-9]+", allowed_low))
    src_stems = set(src_words_alnum) | {w[:-1] for w in src_words_alnum if len(w) >= 3 and w.endswith("s")}
    for ent in cand_a["entities"]:
        el = ent.lower()
        if el in _CONTRACTIONS_IGNORE:
            continue
        if el in _ABBREV_MAP and _ABBREV_MAP[el] in allowed_low:
            continue
        el_clean = re.sub(r"'s$", "", el)
        if el in allowed_low or el_clean in allowed_low:
            continue
        if len(el_clean) >= 3 and el_clean.endswith("s") and el_clean[:-1] in src_stems:
            continue
        parts = re.findall(r"[a-z0-9]+", el_clean)
        if parts and all((p in src_stems or (len(p) >= 3 and p.endswith("s") and p[:-1] in src_stems)) for p in parts):
            continue
        if any((p in src_stems or (len(p) >= 3 and p.endswith("s") and p[:-1] in src_stems)) and len(p) >= 4 for p in parts):
            continue
        if f"brand:{el}" not in halluc_entities:
            halluc_entities.append(ent)

    topic_ref = f"{source_text}\n{glossary_text}" if glossary_text else source_text
    top_ok, top_viols = topic_prior_check(topic_ref, candidate_text)
    halluc_topic: list[str] = []
    if not top_ok:
        for tv in top_viols:
            if "llm" in tv and ("language model" in allowed_low or "model" in allowed_low):
                continue
            halluc_topic.append(tv)

    missing_anchors = (
        missing_urls
        + missing_handles
        + missing_dollars
        + missing_percents
        + missing_numbers
        + missing_entities
        + missing_phrases
    )
    hallucinated_tokens = (
        halluc_urls
        + halluc_handles
        + halluc_dollars
        + halluc_percents
        + halluc_numbers
        + halluc_entities
        + halluc_topic
    )
    n_halluc = len(hallucinated_tokens)

    src_words = max(len((source_text or "").split()), 1)
    cand_words = len((candidate_text or "").split())
    len_ratio = round(cand_words / src_words, 3)
    copy_4gram = non_anchor_4gram_copy_ratio(source_text, candidate_text)

    issues: list[str] = []
    if n_halluc > 0:
        issues.append("hallucinated_tokens")
    if (src_words >= 30 and len_ratio > 1.85) or (is_span_reroll and len_ratio > 1.85):
        issues.append("length_explosion")
    if anchor_recall < 0.75:
        issues.append("low_anchor_recall")

    zero_halluc = (n_halluc == 0) and ("length_explosion" not in issues)

    return {
        "anchor_recall": round(anchor_recall, 4),
        "zero_hallucination": zero_halluc,
        "issues": issues,
        "copy_4gram": copy_4gram,
        "missing_anchors": missing_anchors,
        "hallucinated_tokens": hallucinated_tokens,
        "len_ratio": len_ratio,
        "total_anchors": tot_anchors,
        "retained_anchors": retained_total,
        "url_total": tot_urls,
        "url_retained": tot_urls - len(missing_urls),
        "handle_total": tot_handles,
        "handle_retained": tot_handles - len(missing_handles),
        "num_money_total": tot_num_money,
        "num_money_retained": tot_num_money - missed_num_money,
        "entity_total": tot_ents,
        "entity_retained": tot_ents - len(missing_entities),
        "phrase_total": tot_phrases,
        "phrase_retained": tot_phrases - len(missing_phrases),
        "missing_urls": missing_urls,
        "missing_handles": missing_handles,
        "missing_dollars": missing_dollars,
        "missing_percents": missing_percents,
        "missing_numbers": missing_numbers,
        "missing_entities": missing_entities,
        "missing_phrases": missing_phrases,
        "halluc_urls": halluc_urls,
        "halluc_handles": halluc_handles,
        "halluc_dollars": halluc_dollars,
        "halluc_percents": halluc_percents,
        "halluc_numbers": halluc_numbers,
        "halluc_entities": halluc_entities,
        "halluc_topic": halluc_topic,
        "n_hallucinations": n_halluc,
        "cand_words": cand_words,
        "src_words": src_words,
    }


def _faithfulness_summary(fa: dict[str, Any]) -> dict[str, Any]:
    """Extract the compact API-facing faithfulness dict from a full audit."""
    return {
        "anchor_recall": fa["anchor_recall"],
        "zero_hallucination": fa["zero_hallucination"],
        "issues": list(fa.get("issues") or []),
        "copy_4gram": fa["copy_4gram"],
        "missing_anchors": fa["missing_anchors"],
        "hallucinated_tokens": fa["hallucinated_tokens"],
        "len_ratio": fa["len_ratio"],
        "total_anchors": fa["total_anchors"],
        "retained_anchors": fa["retained_anchors"],
        "n_hallucinations": fa["n_hallucinations"],
        "cand_words": fa["cand_words"],
        "src_words": fa["src_words"],
    }


_DANGLING_END_WORDS: set[str] = {
    "i", "we", "you", "he", "she", "they", "my", "our", "your", "his", "her", "their", "its",
    "a", "an", "the", "and", "or", "but", "nor", "so", "yet", "because", "although", "though",
    "if", "when", "while", "where", "that", "which", "who", "whom", "whose", "whether",
    "to", "of", "in", "on", "at", "by", "for", "with", "from", "into", "onto", "about",
    "like", "as", "than", "between", "through", "during", "without", "against", "among",
    "is", "are", "was", "were", "be", "been", "being", "has", "have", "had", "will", "would",
    "can", "could", "should", "shall", "may", "might", "must", "do", "does", "did",
}


def has_clipped_ending(text: str, *, is_short_copy: bool = False) -> bool:
    """Detect mid-sentence / mid-word truncation even on short drafts (clean complete titles exempt)."""
    t = (text or "").strip()
    if not t:
        return True
    # Catch dangling solitary orphan trailing line like "\n\nI" or "\n\nWe"
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if len(lines) >= 2:
        last_line = lines[-1]
        if last_line[-1] not in '.!?"\')]' and len(last_line.split()) <= 2:
            last_lword = re.sub(r"[^a-zA-Z]", "", last_line.split()[-1]).lower()
            if len(last_lword) <= 2 or last_lword in _DANGLING_END_WORDS:
                return True
    # Always catch endings on dangling function words / prepositions / lone pronouns (e.g. 'to write like', '\n\nI')
    words = t.split()
    if not words:
        return True
    if t[-1] not in '.!?"\')]':
        last_tok = re.sub(r"[^a-zA-Z']", "", words[-1]).lower()
        if last_tok in _DANGLING_END_WORDS:
            return True
        # Also catch trailing incomplete comma/colon/semicolon/dash
        if t[-1] in ",;:-":
            return True
    if is_short_copy:
        return False
    if len(words) < 8:
        return False
    return t[-1] not in '.!?"\')]'


def trim_to_complete_sentences(
    text: str,
    *,
    source_text: str,
    max_chars: int | None = None,
    max_words: int | None = None,
    glossary: dict[str, str] | list[str] | str | None = None,
) -> str | None:
    """Trim over-long prose to the longest prefix of complete sentences that fits budget and preserves anchors."""
    t = (text or "").strip()
    if not t:
        return None
    orig_fa = audit_faithfulness_1to1(source_text, t, glossary=glossary)
    orig_recall = orig_fa["anchor_recall"]

    # Split into sentence-like chunks preserving paragraph boundaries
    chunks = [c.strip() for c in re.split(r"(?<=[.!?])\s+|\n\s*\n+", t) if c.strip()]
    if len(chunks) <= 1:
        return None

    best_trimmed: str | None = None
    for k in range(len(chunks) - 1, 0, -1):
        cand = " ".join(chunks[:k]).strip()
        if not cand:
            continue
        if max_chars is not None and len(cand) > max_chars:
            continue
        if max_words is not None and len(cand.split()) > max_words:
            continue
        if has_clipped_ending(cand, is_short_copy=False):
            continue
        cand_fa = audit_faithfulness_1to1(source_text, cand, glossary=glossary)
        if cand_fa["anchor_recall"] >= max(orig_recall - 1e-6, 0.999):
            best_trimmed = cand
            break
    return best_trimmed


def select_best_translation_candidate(
    candidates: list[str],
    *,
    source_text: str,
    target_words: int | None = None,
    max_chars: int | None = None,
    logit_scores: list[dict[str, Any]] | None = None,
    cand_ppls: list[float] | None = None,
    nli_scores: list[dict[str, float]] | None = None,
    glossary: dict[str, str] | list[str] | str | None = None,
    is_short_copy: bool = False,
    single_paragraph: bool = False,
    join_paragraphs: bool = False,
    avoid_text: str | None = None,
    is_span_reroll: bool = False,
    is_mid_document: bool = False,
    forbidden_terms: list[str] | None = None,
    fmt: str | None = None,
) -> dict[str, Any]:
    """v3 Human-Faithful Joint Guard: Zero-Hallucination + 100% Anchor Recall + Anti-Copy + NLI + Human Logit/PPL Zone."""
    if not candidates:
        raise ValueError("candidates list must not be empty.")

    scored: list[dict[str, Any]] = []
    src_wc = max(1, len((source_text or "").split()))
    short_mode = bool(is_short_copy or (src_wc <= 12 and not re.search(r"[.!?]", source_text or "")))
    eff_single_para = bool(single_paragraph or short_mode or is_span_reroll)
    eff_join_para = bool(join_paragraphs and not short_mode and not is_span_reroll)
    eff_max_chars: int | None = int(max_chars) if (max_chars and int(max_chars) > 0) else None
    if eff_max_chars is None and (fmt or "").strip().lower() == "x_post":
        eff_max_chars = 280
    min_cand_words = max(2, int(src_wc * 0.50)) if (short_mode or is_span_reroll) else min(14, max(5, int(src_wc * 0.60)))
    min_w = min(min_cand_words, max(2 if (short_mode or is_span_reroll) else 5, int((target_words or src_wc) * 0.45)))
    src_low = (source_text or "").lower()
    src_norm = re.sub(r"\s+", " ", src_low).strip()
    avoid_norm = re.sub(r"\s+", " ", (avoid_text or "").lower()).strip() if avoid_text else ""
    src_has_bro_emoji = bool(_BRO_EMOJI_RE.search(source_text or ""))
    src_has_comment_cta = bool(_COMMENT_CTA_RE.search(source_text or ""))
    src_has_contrib = bool(_CONTRIBUTOR_SHOUTOUT_RE.search(source_text or ""))
    clean_forbidden = [t.strip().lower() for t in (forbidden_terms or []) if t and t.strip()]

    for idx, raw in enumerate(candidates):
        raw_pre_dedup = _PROMPT_ECHO_BLOCK_RE.sub("", (raw or "").strip()).strip()
        raw_pre_dedup = re.sub(r"\n{3,}", "\n\n", raw_pre_dedup)
        dup_paras = has_duplicate_paragraphs(raw_pre_dedup)
        pre_trim = clean_generated_text(raw, source_text=source_text, single_paragraph=False)
        multi_para_expanded = bool(
            eff_single_para and len([p for p in re.split(r"\n\s*\n+", pre_trim) if p.strip()]) > 1
        )
        c = clean_generated_text(
            raw,
            source_text=source_text,
            single_paragraph=eff_single_para,
            join_paragraphs=eff_join_para,
        )
        fa = audit_faithfulness_1to1(source_text, c, glossary=glossary, is_span_reroll=is_span_reroll)

        slop_ok, sv, burst = editorial_slop_gate(c, source_text=source_text, allow_quotes=False, min_words=min_w)
        dangling = has_dangling_colon(c)
        orphan_any, orphan_why = has_orphan_reference(c)
        orphan = bool(orphan_any and orphan_why != "dangling_colon")
        clipped = has_clipped_ending(c, is_short_copy=short_mode)

        # 1. Hard Zero-Hallucination penalties
        cost = (
            60.0 * len(fa["halluc_urls"])
            + 60.0 * len(fa["halluc_handles"])
            + 35.0 * (len(fa["halluc_dollars"]) + len(fa["halluc_percents"]))
            + 25.0 * len(fa["halluc_numbers"])
            + 18.0 * (len(fa["halluc_entities"]) + len(fa["halluc_topic"]))
        )
        # 2. Dominant Anchor Fact Recall penalties (anchor_recall dominates ranking!)
        cost += (
            35.0 * len(fa["missing_urls"])
            + 25.0 * len(fa["missing_handles"])
            + 22.0 * (len(fa["missing_dollars"]) + len(fa["missing_percents"]))
            + 14.0 * len(fa["missing_numbers"])
            + 12.0 * len(fa["missing_entities"])
            + 12.0 * len(fa.get("missing_phrases") or [])
            + 120.0 * (1.0 - fa["anchor_recall"])
        )
        # 3. Anti-Copy Ceiling: strongly reject verbatim AI phrasing copies (>14% non-anchor 4-gram overlap)
        copy_ov = fa["copy_4gram"]
        if (not short_mode) and copy_ov > 0.14:
            cost += (copy_ov - 0.14) * 95.0
            if copy_ov > 0.35:
                cost += 30.0
        # On short copy (taglines/titles), gently prefer a fresh voice rewrite over an identical echo
        cand_norm = re.sub(r"\s+", " ", c.lower()).strip()
        if short_mode and src_norm and cand_norm == src_norm:
            cost += 6.0
        # During revise() rerolls, heavily penalize echoing the rejected span verbatim
        if avoid_norm:
            avoid_ov = non_anchor_4gram_copy_ratio(avoid_text or "", c)
            if cand_norm == avoid_norm:
                cost += 90.0
            elif avoid_ov >= 0.55:
                cost += (avoid_ov - 0.45) * 80.0

        # 3b. Domain-agnostic probability geometry: external FDGPT/Binoculars, in-place base curvature, or vLLM PPL
        lg = logit_scores[idx] if (logit_scores and idx < len(logit_scores)) else None
        if isinstance(lg, dict):
            if "fast_detectgpt_z" in lg and "binoculars_ratio" in lg:
                z = float(lg["fast_detectgpt_z"])
                bino = float(lg["binoculars_ratio"])
                cost += abs(z - (-0.4)) * 1.2 + abs(bino - 0.99) * 8.0
                if z < -2.0:
                    cost += (abs(z) - 2.0) * 6.0
            elif "base_z" in lg:
                bz = float(lg["base_z"])
                bppl = float(lg.get("base_ppl", 0.0))
                if bz > 2.2:
                    cost += (bz - 2.2) * 3.0
                elif bz < -2.2:
                    cost += (abs(bz) - 2.2) * 2.5
                else:
                    cost += abs(bz - 0.3) * 0.6
                if bppl > 0:
                    if bppl < 9.5:
                        cost += (9.5 - bppl) * 1.5
                    elif bppl > 36.0:
                        cost += min(12.0, (bppl - 36.0) * 0.35)
        elif cand_ppls and idx < len(cand_ppls) and cand_ppls[idx] > 0:
            ppl = float(cand_ppls[idx])
            if ppl < 9.5:
                cost += (9.5 - ppl) * 1.5
            elif ppl > 36.0:
                cost += min(12.0, (ppl - 36.0) * 0.35)

        # 3c. Dominant GPU-batched NLI semantic faithfulness guard (catches invented prose & polarity flips)
        nli_ent: float | None = None
        nli_con: float | None = None
        nli_unsup: float | None = None
        nli_viols: list[str] = []
        nli_item = nli_scores[idx] if (nli_scores and idx < len(nli_scores)) else None
        if isinstance(nli_item, dict):
            contradiction_max = float(nli_item.get("contradiction_max", 0.0))
            entailment_mean = float(nli_item.get("entailment_mean", 1.0))
            unsupported_frac = float(nli_item.get("unsupported_frac", 0.0))
            nli_con = round(contradiction_max, 4)
            nli_ent = round(entailment_mean, 4)
            nli_unsup = round(unsupported_frac, 4)
            if contradiction_max >= 0.45:
                cost += contradiction_max * 100.0
                nli_viols.append(f"nli_contradiction:{contradiction_max:.2f}")
                # High NLI contradiction MUST mark faithfulness.zero_hallucination = False!
                fa["zero_hallucination"] = False
                if "nli_contradiction" not in fa["issues"]:
                    fa["issues"].append("nli_contradiction")
            cost += unsupported_frac * 28.0
            if unsupported_frac > 0.40:
                nli_viols.append(f"nli_unsupported:{unsupported_frac:.2f}")
            cost += max(0.0, 0.75 - entailment_mean) * 20.0

        # 4. Length ratio, max_chars & span-scoped obedience
        ref_tw = int(target_words) if (target_words and int(target_words) > 0) else src_wc
        r = fa["cand_words"] / max(ref_tw, 1)
        length_viols: list[str] = []
        if is_span_reroll:
            if r > 1.65:
                cost += 80.0 + (r - 1.65) * 40.0
                length_viols.append("span_length_blowup")
            elif r < 0.45:
                cost += 80.0 + (0.45 - r) * 40.0
                length_viols.append("span_too_short")
        else:
            max_ratio = 1.50 if (short_mode or (fmt or "").lower() == "x_post") else 1.40
            if r < 0.60:
                cost += (0.60 - r) * 35.0
            elif r > max_ratio:
                cost += (r - max_ratio) * (35.0 if (short_mode or (fmt or "").lower() == "x_post") else 22.0)
                if r > 1.85:
                    cost += 45.0
                    length_viols.append("length_explosion")
        if eff_max_chars is not None and len(c) > eff_max_chars:
            cost += 45.0 + (len(c) - eff_max_chars) * 0.5
            length_viols.append("over_max_chars")
        if fa["cand_words"] < min_cand_words:
            cost += 30.0
        if clipped:
            cost += 100.0
        if dup_paras:
            cost += 100.0
        if multi_para_expanded:
            cost += 60.0

        # 5. Mid-doc opener, bro-emoji, contributor shoutout, comment CTA, glossary leak, forbidden terms, slop
        cand_low = c.lower()
        extra_viols: list[str] = []
        mid_doc_opener = bool(is_mid_document and _MID_DOC_OPENER_RE.search(c))
        if mid_doc_opener:
            cost += 80.0
            extra_viols.append("mid_doc_opener")
        if (not src_has_bro_emoji) and _BRO_EMOJI_RE.search(c):
            cost += 35.0
            extra_viols.append("bro_emoji")
        if (not src_has_contrib) and _CONTRIBUTOR_SHOUTOUT_RE.search(c):
            cost += 60.0
            extra_viols.append("contributor_shoutout")
        if (not src_has_comment_cta) and _COMMENT_CTA_RE.search(c):
            cost += 60.0
            extra_viols.append("comment_cta")
        if glossary and glossary_definition_leak(glossary, c, source_text=source_text):
            cost += 85.0
            extra_viols.append("glossary_leak")
        for ft in clean_forbidden:
            if re.search(rf"\b{re.escape(ft)}\b", cand_low):
                cost += 90.0
                extra_viols.append(f"forbidden_term:{ft}")

        prompt_echo = has_prompt_echo(c)
        if prompt_echo:
            cost += 100.0
        stilted_hits = [
            w for w in _STILTED_SWAP_WORDS
            if re.search(rf"\b{re.escape(w)}\b", cand_low) and not re.search(rf"\b{re.escape(w)}\b", src_low)
        ]
        if stilted_hits:
            cost += 6.0 * len(stilted_hits)
        if dangling:
            cost += 9.0
        if orphan:
            cost += 7.0
        non_ent_sv = [v for v in sv if not v.startswith(("new_entity:", "new_number:", "brand_leak:"))]
        for v in non_ent_sv:
            if v == "broken_grammar":
                cost += 60.0
            elif v.startswith("slop_word:"):
                cost += 25.0
            elif v in _STRUCTURAL_PATTERN_NAMES:
                cost += 20.0
            else:
                cost += 4.0

        all_viols = list(dict.fromkeys(
            (["prompt_echo"] if prompt_echo else [])
            + (["duplicate_paragraph"] if dup_paras else [])
            + (["multi_paragraph"] if multi_para_expanded else [])
            + (["clipped_ending"] if clipped else [])
            + length_viols
            + extra_viols
            + [f"stilted:{w}" for w in stilted_hits]
            + [f"halluc:{t}" for t in fa["hallucinated_tokens"]]
            + [f"missing:{a}" for a in fa["missing_anchors"]]
            + (["copy_ceiling"] if (not short_mode and copy_ov > 0.22) else [])
            + (["dangling_colon"] if dangling else [])
            + ([orphan_why] if (orphan and orphan_why) else [])
            + nli_viols
            + non_ent_sv
        ))
        entity_ok = (len(fa["halluc_entities"]) + len(fa["halluc_urls"]) + len(fa["halluc_handles"])) == 0
        topic_ok = len(fa["halluc_topic"]) == 0
        number_ok = (
            len(fa["halluc_dollars"])
            + len(fa["halluc_percents"])
            + len(fa["halluc_numbers"])
            + len(fa["missing_dollars"])
            + len(fa["missing_percents"])
        ) == 0
        slop_clean = len(non_ent_sv) == 0 and (len(extra_viols) == 0)
        nli_ok = (nli_con is None) or (nli_con < 0.45)
        passed_all = (
            (not prompt_echo)
            and (not dup_paras)
            and (not multi_para_expanded)
            and (not clipped)
            and (not length_viols)
            and fa["zero_hallucination"]
            and fa["anchor_recall"] >= 0.999
            and (short_mode or copy_ov <= 0.22)
            and slop_clean
            and nli_ok
            and (not dangling)
            and (not orphan)
            and fa["cand_words"] >= min_cand_words
        )
        scored_item: dict[str, Any] = {
            "index": idx,
            "text": c,
            "cost": round(cost, 4),
            "passed_all": passed_all,
            "entity_ok": entity_ok,
            "topic_ok": topic_ok,
            "number_ok": number_ok,
            "slop_ok": slop_clean,
            "dangling_colon": dangling,
            "orphan_ref": orphan,
            "clipped_ending": clipped,
            "burstiness_std": burst,
            "words": fa["cand_words"],
            "violations": all_viols,
            "faithfulness": fa,
        }
        if nli_ent is not None and nli_con is not None:
            scored_item["nli_entailment"] = nli_ent
            scored_item["nli_contradiction"] = nli_con
            scored_item["nli_unsupported_frac"] = nli_unsup
        scored.append(scored_item)

    best_idx = min(range(len(scored)), key=lambda i: (scored[i]["cost"], i))
    best = scored[best_idx]
    best_text = best["text"]
    best_fa = best["faithfulness"]

    # Safe post-selection rescue 1: if a mid-document span STILL begins with a reflex email greeting
    # followed by the real body sentence, strip ONLY that bogus greeting prefix cleanly.
    if is_mid_document and _STRIPPABLE_MID_DOC_GREETING_RE.match(best_text):
        stripped_greet = _STRIPPABLE_MID_DOC_GREETING_RE.sub("", best_text, count=1).strip()
        if stripped_greet and len(stripped_greet.split()) >= max(4, min_cand_words // 2):
            re_fa = audit_faithfulness_1to1(source_text, stripped_greet, glossary=glossary, is_span_reroll=is_span_reroll)
            if re_fa["anchor_recall"] >= best_fa["anchor_recall"] - 1e-6:
                best_text = stripped_greet
                if "nli_contradiction" in best_fa.get("issues", []):
                    re_fa["zero_hallucination"] = False
                    if "nli_contradiction" not in re_fa["issues"]:
                        re_fa["issues"].append("nli_contradiction")
                best_fa = re_fa

    # Safe post-selection rescue 2: if winner still exceeds max_chars or 1.5x target_words,
    # try cleanly trimming to the last complete sentence that preserves all anchors and fits budget!
    over_chars = eff_max_chars is not None and len(best_text) > eff_max_chars
    over_words = bool(target_words and int(target_words) > 0 and len(best_text.split()) > int(round(int(target_words) * 1.5)))
    if over_chars or over_words:
        trimmed = trim_to_complete_sentences(
            best_text,
            source_text=source_text,
            max_chars=eff_max_chars,
            max_words=int(round(int(target_words) * 1.5)) if (target_words and int(target_words) > 0) else None,
            glossary=glossary,
        )
        if trimmed:
            best_text = trimmed
            re_fa = audit_faithfulness_1to1(source_text, best_text, glossary=glossary, is_span_reroll=is_span_reroll)
            if "nli_contradiction" in best_fa.get("issues", []):
                re_fa["zero_hallucination"] = False
                if "nli_contradiction" not in re_fa["issues"]:
                    re_fa["issues"].append("nli_contradiction")
            best_fa = re_fa

    guards_out: dict[str, Any] = {
        "passed_all": best["passed_all"],
        "zero_hallucination": best_fa["zero_hallucination"],
        "anchor_recall": best_fa["anchor_recall"],
        "copy_4gram": best_fa["copy_4gram"],
        "entity_ok": best["entity_ok"],
        "topic_ok": best["topic_ok"],
        "number_ok": best["number_ok"],
        "slop_ok": best["slop_ok"],
        "dangling_colon": best["dangling_colon"],
        "orphan_ref": best["orphan_ref"],
        "clipped_ending": best["clipped_ending"],
        "violations": best["violations"],
        "guard_cost": best["cost"],
        "candidates_generated": len(candidates),
        "chosen_index": best_idx,
        "recipe_version": TRANSLATOR_RECIPE_VERSION,
    }
    if "nli_entailment" in best and "nli_contradiction" in best:
        guards_out["nli_entailment"] = best["nli_entailment"]
        guards_out["nli_contradiction"] = best["nli_contradiction"]
        if best.get("nli_unsupported_frac") is not None:
            guards_out["nli_unsupported_frac"] = best["nli_unsupported_frac"]
    return {
        "text": best_text,
        "chosen_index": best_idx,
        "guard_cost": best["cost"],
        "passed_all_guards": best["passed_all"],
        "faithfulness": _faithfulness_summary(best_fa),
        "guards": guards_out,
        "all_scores": scored,
    }


# ==============================================================================
# 6. AGENTIC TARGETED REVISION PRIMITIVES (ATOMIC PATCH + SPAN VOICE-LORA REROLL)
# ==============================================================================

def apply_atomic_replacements(
    draft: str,
    replacements: list[dict[str, Any]],
) -> dict[str, Any]:
    """Apply surgical atomic token/phrase patches without touching surrounding pre-RLHF LoRA prose.

    Each item in `replacements` accepts `{"find": "...", "replace": "..."}` (also accepts
    `old`/`new` aliases and optional `count`: int, default 1).
    """
    updated = str(draft or "")
    applied: list[dict[str, Any]] = []
    unmatched: list[str] = []

    for item in replacements or []:
        if not isinstance(item, dict):
            continue
        find_str = str(item.get("find") if item.get("find") is not None else item.get("old") or "")
        rep_str = str(item.get("replace") if item.get("replace") is not None else item.get("new") or "")
        if not find_str:
            continue
        rep_clean = detox_dashes_and_quotes(rep_str)
        max_count = int(item.get("count", 1))
        if max_count < 0:
            max_count = 0

        if find_str in updated:
            if max_count == 0:
                n_hits = updated.count(find_str)
                updated = updated.replace(find_str, rep_clean)
            else:
                n_hits = min(updated.count(find_str), max_count)
                updated = updated.replace(find_str, rep_clean, max_count)
            applied.append({"find": find_str, "replace": rep_clean, "count": n_hits, "match": "exact"})
            continue

        # Flexible whitespace fallback (handles minor newline/space differences)
        ws_pat = re.escape(find_str.strip()).replace(r"\ ", r"\s+")
        m = re.search(ws_pat, updated)
        if m:
            if max_count == 0:
                updated, n_hits = re.subn(ws_pat, lambda _: rep_clean, updated)
            else:
                updated, n_hits = re.subn(ws_pat, lambda _: rep_clean, updated, count=max_count)
            applied.append({"find": find_str, "replace": rep_clean, "count": n_hits, "match": "whitespace"})
        else:
            unmatched.append(find_str)

    return {
        "text": updated,
        "applied": applied,
        "unmatched": unmatched,
        "applied_count": sum(a["count"] for a in applied),
    }


def locate_target_span(
    draft: str,
    *,
    target_span: str | None = None,
    paragraph_index: int | None = None,
) -> dict[str, Any] | None:
    """Locate an exact substring or 0-based paragraph inside `draft`, returning (prefix, span, suffix)."""
    text = str(draft or "")
    if not text.strip():
        return None

    if target_span and target_span.strip():
        needle = target_span.strip()
        pos = text.find(needle)
        if pos != -1:
            return {
                "prefix": text[:pos],
                "span": text[pos : pos + len(needle)],
                "suffix": text[pos + len(needle) :],
                "locator": "target_span_exact",
            }
        ws_pat = re.escape(needle).replace(r"\ ", r"\s+")
        m = re.search(ws_pat, text)
        if m:
            return {
                "prefix": text[: m.start()],
                "span": text[m.start() : m.end()],
                "suffix": text[m.end() :],
                "locator": "target_span_whitespace",
            }
        raise ValueError("target_span was not found inside draft.")

    if paragraph_index is not None:
        idx = int(paragraph_index)
        # Preserve exact blank-line separators around each paragraph
        matches = list(re.finditer(r"[^\n]+(?:\n(?!\s*\n)[^\n]+)*", text))
        if idx < 0:
            idx = len(matches) + idx
        if idx < 0 or idx >= len(matches):
            raise ValueError(
                f"paragraph_index {paragraph_index} is out of range (draft has {len(matches)} paragraph(s))."
            )
        m = matches[idx]
        return {
            "prefix": text[: m.start()],
            "span": text[m.start() : m.end()],
            "suffix": text[m.end() :],
            "locator": f"paragraph_index:{idx}",
        }

    return None


def _last_sentence(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return ""
    sents = re.split(r"(?<=[.!?])\s+", t)
    return sents[-1].strip()[-240:]


def _first_sentence(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return ""
    sents = re.split(r"(?<=[.!?])\s+", t)
    return sents[0].strip()[:240]


_FORBIDDEN_FB_RE = re.compile(
    r"(?i:\b(?:remove(?:\s+all\s+mention\s+of)?|cut|drop|delete|omit|avoid|exclude|do\s+not\s+mention|don't\s+mention|no\s+mention\s+of)\s+)"
    r"([A-Z][A-Za-z0-9_.-]+(?:\s+[A-Z][A-Za-z0-9_.-]+)?|['\"][^'\"]{2,32}['\"])"
)


def extract_forbidden_terms_from_feedback(feedback: str | None) -> list[str]:
    """Extract explicitly excluded terms from deprecated feedback purely for candidate ranking penalty.

    NEVER echo feedback text into a pre-RLHF base model's prompt!
    """
    fb = (feedback or "").strip()
    if not fb:
        return []
    terms: list[str] = []
    seen: set[str] = set()
    for m in _FORBIDDEN_FB_RE.finditer(fb):
        raw = m.group(1).strip(" '\".,;:!?")
        if not raw or len(raw) < 2:
            continue
        low = raw.lower()
        if low in {"it", "this", "that", "them", "all", "any", "the", "a", "an", "completely", "entirely"}:
            continue
        if low not in seen:
            seen.add(low)
            terms.append(raw)
    return terms[:8]


def build_revise_span_prompt(
    *,
    original_span: str,
    voice: str,
    feedback: str | None = None,
    replacement_facts: str | None = None,
    fix_facts: str | None = None,
    prefix: str = "",
    suffix: str = "",
    glossary: dict[str, str] | list[str] | str | None = None,
    context: str | None = None,
    fmt: str = "auto",
    fallback_format: str = "prose",
    target_words: int | None = None,
    max_chars: int | None = None,
) -> tuple[str, str, int, dict[str, Any]]:
    """Build a pure-base voice-LoRA prompt to regenerate ONLY a targeted span/paragraph.

    CRITICAL PURE-BASE RULE: Prosode uses a pre-RLHF base model — NEVER put raw `feedback`,
    editing instructions ('make it shorter', 'remove X'), or surrounding prose into `Context:`
    or `Facts:` (base models print instructions verbatim or trigger pink-elephant echoes!).
    Pass ONLY positive factual content from `replacement_facts` (or `fix_facts` alias, or
    clean facts from `original_span`) + concise `Keep exact terms:` spelling list.
    """
    eff_facts = (replacement_facts or fix_facts or "").strip()
    forbidden = extract_forbidden_terms_from_feedback(feedback)

    if eff_facts:
        fact_seed = eff_facts
        choppy_notes = strip_prose_to_choppy_notes(fact_seed)
    else:
        # Clean fallback when caller sent deprecated `feedback` without `replacement_facts`/`fix_facts`:
        # NEVER echo `feedback` into Facts/Context! Use clean original span facts (minus excluded terms).
        cleaned_orig = original_span.strip()
        for ft in forbidden:
            cleaned_orig = re.sub(rf"\b{re.escape(ft)}\b", "", cleaned_orig, flags=re.IGNORECASE)
        cleaned_orig = re.sub(r"\s{2,}", " ", cleaned_orig).strip() or original_span.strip()
        fact_seed = cleaned_orig
        choppy_notes = strip_prose_to_choppy_notes(fact_seed)

    # Tight span word budget: honor explicit target_words or max_chars, else match replacement_facts / original_span
    span_words = max(1, len(original_span.split()))
    facts_words = max(1, len(fact_seed.split()))
    if target_words and int(target_words) > 0:
        span_tw = int(target_words)
    elif max_chars and int(max_chars) > 0:
        span_tw = max(4, min(facts_words + 6, int(int(max_chars) / 5.5)))
    elif eff_facts:
        span_tw = max(4, int(round(facts_words * (1.05 if facts_words <= 15 else 1.12))))
    else:
        span_tw = max(4, span_words)

    # Force span-scoped format when fmt='auto' so mid-doc spans never trigger full-article/title modes
    req_fmt = (fmt or "auto").strip().lower()
    span_fmt = ("sentence" if span_tw <= 18 else "paragraph") if req_fmt in ("", "auto", "default") else fmt
    struct = infer_input_structure(
        fact_seed,
        requested_format=span_fmt,
        fallback_format="paragraph",
        target_words=span_tw,
    )
    struct["forbidden_terms"] = forbidden

    # Pass ONLY explicit caller background context (never `feedback`, never surrounding draft prose)
    merged_ctx = context.strip() if (context and context.strip()) else None

    is_mid_doc = bool((prefix or "").strip())
    if is_mid_doc:
        span_hint = (
            f"Write ONE concise mid-document {'sentence' if span_tw <= 18 else 'paragraph'} "
            f"(~{span_tw} words) covering ONLY the facts below. No greeting, no intro, no extra paragraphs."
        )
    else:
        span_hint = (
            f"Write ONE concise {'sentence' if span_tw <= 18 else 'paragraph'} "
            f"(~{span_tw} words) covering ONLY the facts below. No extra paragraphs."
        )

    prompt = build_prompt(
        facts=choppy_notes,
        voice=voice,
        target_words=struct["target_words"],
        fmt=struct["format"],
        context=merged_ctx,
        glossary=glossary,
        structure_hint=span_hint,
    )
    audit_src = fact_seed
    return prompt, audit_src, struct["target_words"], struct
