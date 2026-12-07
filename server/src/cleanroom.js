/**
 * Prosode Zero-Orphan Cleanroom Preprocessor (JS port)
 *
 * Cleans user-supplied writing samples before LoRA fine-tuning:
 *  1. Detoxes em-dashes, en-dashes, double-hyphens, and curly quotes/apostrophes.
 *  2. Drops quote blocks / testimonial blocks / pasted AI prompts.
 *  3. Drops newsletter CTAs, footers, and subscription boilerplate.
 *  4. Drops conversational reply lead-ins that depend on unseen parent context.
 *  5. Drops samples referencing missing screenshots/images/videos/charts/tables
 *     or ending in a dangling colon.
 *  6. Deduplicates near-identical prefixes while preserving authentic cadence.
 */

const QUOTE_OPENERS = new Set(['"', "\u201c", "'", "\u2018", ">"]);

const NEWSLETTER_CTA_RE = new RegExp(
  [
    "^thanks for reading\\b",
    "^if you enjoyed this\\b",
    "^subscribe to (?:my|our|the)\\b",
    "^sign up for (?:my|our|the)\\b",
    "^join (?:my|our) newsletter\\b",
    "^follow me on\\b",
    "^clap if you\\b",
    "^want more\\?",
    "^check out my (?:newsletter|podcast|course|book)\\b",
    "^free newsletter\\b",
    "^here'?s? a link to\\b",
    "^affiliate link\\b",
    "^disclosure:",
    "^note: this article contains affiliate\\b",
    "^read more from\\b",
    "^published in \\S+",
    "^get an email whenever\\b",
    "\\bclick here to subscribe\\b",
    "\\bunsubscribe (?:here|at any time|from this list)\\b",
    "\\bforward this email to a friend\\b",
    "\\bview this email in your browser\\b",
  ].join("|"),
  "i"
);

const AI_PASTE_OR_PROMPT_RE = new RegExp(
  [
    "^(?:prompt|chatgpt|gpt-4|gpt-5|claude|output|response|system prompt|user)\\s*:",
    "^```",
    '^"(?:act as|you are an? |ignore previous|write a )',
    "^here(?:'s|\u2019s) (?:a|the) (?:prompt|example output|chatgpt response)",
  ].join("|"),
  "i"
);

const REPLY_LEAD_IN_RE = new RegExp(
  [
    "^(?:re:|fw:|fwd:|on .+ wrote:)",
    "^(?:in reply to|replying to|as i mentioned above|like you said|to your point above|per my last email)\\b",
  ].join("|"),
  "i"
);

const SHORT_REACTION_LEAD_IN_RE =
  /^(?:yeah|yep|yup|nah|nope|totally|exactly|agreed|this|100%|same|lol|lmao|haha|true|fair enough|good point|great point|thanks!|thank you!|for sure|makes sense|spot on|so true)\b/i;

const ORPHAN_MEDIA_OR_COLON_RE = new RegExp(
  [
    ":\\s*$",
    "[\u{1f447}\u{1f9f5}]",
    "\\b(?:" +
      [
        "look at this",
        "watch this",
        "check this out",
        "see this",
        "in this video",
        "in this photo",
        "in this image",
        "in this screenshot",
        "in this chart",
        "in this table",
        "this screenshot",
        "this image",
        "this photo",
        "this video",
        "this graph",
        "this chart",
        "this table",
        "screenshot below",
        "screenshot above",
        "above screenshot",
        "image below",
        "image above",
        "video below",
        "chart below",
        "table below",
        "table above",
        "figure\\s+\\d+",
        "see attached",
        "attached screenshot",
        "attached image",
        "attached file",
        "pic\\.twitter",
        "here'?s a video",
        "here'?s a screenshot",
        "here'?s the chart",
        "here'?s the table",
        "thread below",
        "link below",
        "link in bio",
        "as shown here",
        "as shown below",
        "shown below",
        "as follows",
        "looks like this",
        "came back with this",
        "responded like this",
      ].join("|") +
      ")\\b",
  ].join("|"),
  "iu"
);

/**
 * Cleanly remove em-dashes, en-dashes, double-hyphens, and curly quotes.
 */
export function detoxDashesAndQuotes(text) {
  let t = String(text ?? "");
  // Normalize curly quotes and apostrophes to ASCII
  t = t
    .replace(/\u201c/g, '"')
    .replace(/\u201d/g, '"')
    .replace(/\u2018/g, "'")
    .replace(/\u2019/g, "'");
  // Numeric ranges using en/em-dash: 10–20 -> 10-20
  t = t.replace(/(\d)\s*[\u2013\u2014]\s*(\d)/g, "$1-$2");
  // Paired parenthetical em/en-dashes -> comma clause
  t = t.replace(/\s*[\u2014\u2013]\s*([^.\n\u2014\u2013]{3,90}?)\s*[\u2014\u2013]\s*/g, ", $1, ");
  // Single em-dash before Capital -> period; remaining em-dash -> comma
  t = t.replace(/\s*\u2014\s*([A-Z])/g, ". $1");
  t = t.replace(/\s*\u2014\s*/g, ", ");
  // Spaced en-dash -> comma; bare en-dash -> hyphen
  t = t.replace(/\s+\u2013\s+/g, ", ");
  t = t.replace(/\u2013/g, "-");
  // Spaced double-hyphens used as dashes
  t = t.replace(/\s+--\s+/g, ", ");
  t = t.replace(/(?<!-)--(?!-)/g, ", ");
  // Tidy double punctuation and horizontal whitespace (preserve intentional line breaks)
  t = t.replace(/,\s*,/g, ",");
  t = t.replace(/\.\s*,/g, ".");
  t = t.replace(/[ \t]{2,}/g, " ");
  t = t.replace(/^[ \t]+|[ \t]+$/gm, "");
  return t.trim();
}

/**
 * Detect customer/executive testimonials, blockquotes, or heavily quoted pastes.
 */
export function isQuoteBlock(text) {
  const t = String(text ?? "").trim();
  if (!t) return true;
  if (QUOTE_OPENERS.has(t[0])) return true;

  const paras = t
    .split(/\n{2,}/)
    .map((p) => p.trim())
    .filter(Boolean);
  if (paras.length > 0) {
    const quotedParas = paras.filter((p) => QUOTE_OPENERS.has(p[0])).length;
    if (quotedParas / paras.length >= 0.45) return true;
  }

  let quotedChars = 0;
  const quoteMatches = t.matchAll(/[\u201c"][^\u201d"]{25,}[\u201d"]/g);
  for (const m of quoteMatches) {
    quotedChars += m[0].length;
  }
  if (quotedChars / Math.max(t.length, 1) > 0.35) return true;

  return false;
}

/**
 * Parse raw pasted text or JSON arrays into an array of sample inputs.
 */
export function parseRawSamplesInput(input) {
  if (Array.isArray(input)) {
    return input;
  }
  if (typeof input === "string") {
    const trimmed = input.trim();
    if (!trimmed) return [];
    // Support explicit separator lines (`---`) first, then triple newlines.
    if (/\n\s*---+\s*\n/.test(trimmed)) {
      return trimmed
        .split(/\n\s*---+\s*\n/)
        .map((s) => s.trim())
        .filter(Boolean);
    }
    if (/\n{3,}/.test(trimmed)) {
      return trimmed
        .split(/\n{3,}/)
        .map((s) => s.trim())
        .filter(Boolean);
    }
    return trimmed
      .split(/\n{2,}/)
      .map((s) => s.trim())
      .filter(Boolean);
  }
  return [];
}

/**
 * Strip quoted email reply chains, forwarded headers, and mobile/email signature tails
 * so automated scrapes of Gmail, Outlook, or LinkedIn sent messages stay clean.
 */
export function stripEmailQuotedTailsAndSignatures(text) {
  let t = String(text ?? "").replace(/\r\n/g, "\n");
  // Drop standard quoted email reply chains ("On Tue, Dec 2, 2026 John wrote: ...")
  t = t.replace(/\n+\s*On\s+(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|\d{1,4})[^\n]{4,120}\bwrote:\s*[\s\S]*$/i, "");
  // Drop Outlook / forwarded dividers
  t = t.replace(/\n+\s*-{2,}\s*(?:Original Message|Forwarded message)\s*-{2,}[\s\S]*$/i, "");
  t = t.replace(/\n+\s*From:\s+[^\n]+\n\s*(?:Sent|Date):\s+[^\n]+[\s\S]*$/i, "");
  // Drop standard RFC 3676 signature delimiter ("\n-- \n...")
  t = t.replace(/\n--\s*\n[\s\S]*$/, "");
  // Drop mobile auto-signatures
  t = t.replace(/\n+\s*Sent from my (?:iPhone|iPad|Android|Galaxy|Pixel|mobile device|BlackBerry)[^\n]*$/i, "");
  t = t.replace(/\n+\s*Get Outlook for (?:iOS|Android)[^\n]*$/i, "");
  // Drop trailing blockquote lines ("> ...") appended after user's reply
  t = t.replace(/(?:\n+>\s?[^\n]*)+$/, "");
  return t.trim();
}

/**
 * Clean a single writing sample.
 * Returns { ok: boolean, reason: string, text: string, words: number, chars: number }.
 */
export function cleanSingleSample(raw, opts = {}) {
  const minWords = Number.isFinite(opts.minWords) ? opts.minWords : 10;
  const obj = typeof raw === "string" ? { text: raw } : raw && typeof raw === "object" ? raw : { text: "" };
  const original = stripEmailQuotedTailsAndSignatures(String(obj.text ?? "").trim());

  if (!original) {
    return { ok: false, reason: "empty", text: "", words: 0, chars: 0 };
  }

  // Drop obvious quote/testimonial blocks BEFORE stripping characters
  if (isQuoteBlock(original) || AI_PASTE_OR_PROMPT_RE.test(original)) {
    return { ok: false, reason: "quote_block", text: "", words: 0, chars: 0 };
  }

  // Check newsletter/CTA boilerplate
  if (NEWSLETTER_CTA_RE.test(original)) {
    return { ok: false, reason: "newsletter_cta", text: "", words: 0, chars: 0 };
  }

  // Check explicit conversational reply lead-ins (before stripping @mentions)
  if (/^(?:@\w+\s+)+/.test(original) || REPLY_LEAD_IN_RE.test(original)) {
    return { ok: false, reason: "reply_lead_in", text: "", words: 0, chars: 0 };
  }

  // Strip raw URLs and normalize blank lines
  let t = original.replace(/https?:\/\/\S+/gi, "").trim();
  t = t.replace(/\r\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim();

  // Detox em-dashes, en-dashes, double-hyphens, and curly quotes
  t = detoxDashesAndQuotes(t);

  const words = t.split(/\s+/).filter(Boolean);

  // Short conversational reaction replies ("Yeah totally agree with this")
  if (SHORT_REACTION_LEAD_IN_RE.test(t) && words.length < 25) {
    return { ok: false, reason: "reply_lead_in", text: "", words: words.length, chars: t.length };
  }

  // Orphaned media/table/screenshot/video references or dangling trailing colon
  if (ORPHAN_MEDIA_OR_COLON_RE.test(t)) {
    return { ok: false, reason: "orphan_media_or_colon", text: "", words: words.length, chars: t.length };
  }

  if (words.length < minWords) {
    return { ok: false, reason: "too_short", text: "", words: words.length, chars: t.length };
  }

  // Short quote-tweet or media captions if caller passed metadata flags
  if (obj.is_quote && words.length < 28) {
    return { ok: false, reason: "quote_block", text: "", words: words.length, chars: t.length };
  }
  if (obj.has_media && words.length < 22) {
    return { ok: false, reason: "orphan_media_or_colon", text: "", words: words.length, chars: t.length };
  }

  // Drop hashtag / mention spam
  const tagCount = words.filter((w) => w.startsWith("#") || w.startsWith("@")).length;
  if (tagCount / words.length > 0.25) {
    return { ok: false, reason: "tag_spam", text: "", words: words.length, chars: t.length };
  }

  return { ok: true, reason: "ok", text: t, words: words.length, chars: t.length };
}

/**
 * Run Zero-Orphan Cleanroom preprocessing across an array of samples.
 * Returns { cleaned, keptCount, droppedCount, dropReasons }.
 */
export function cleanroomPreprocess(samples, opts = {}) {
  const list = Array.isArray(samples) ? samples : parseRawSamplesInput(samples);
  const cleaned = [];
  const dropReasons = {};
  const seenPrefixes = new Set();
  let droppedCount = 0;

  for (const item of list) {
    const res = cleanSingleSample(item, opts);
    if (!res.ok) {
      droppedCount += 1;
      dropReasons[res.reason] = (dropReasons[res.reason] || 0) + 1;
      continue;
    }

    const dedupeKey = res.text.slice(0, 72).toLowerCase().replace(/\s+/g, " ");
    if (seenPrefixes.has(dedupeKey)) {
      droppedCount += 1;
      dropReasons.duplicate = (dropReasons.duplicate || 0) + 1;
      continue;
    }
    seenPrefixes.add(dedupeKey);

    cleaned.push({
      text: res.text,
      words: res.words,
      chars: res.chars,
    });
  }

  return {
    cleaned,
    keptCount: cleaned.length,
    droppedCount,
    dropReasons,
  };
}
