/**
 * Prosode External Integrations & Pricing Math (Pure Web APIs)
 *
 *  - Exact micro-dollar pricing ($1.20/1M input, $4.50/1M output, $10/extra voice;
 *    grandfathered early users created before LEGACY_PRICING_CUTOFF stay on $0.40/$1.50)
 *  - Stripe Checkout + Web Crypto HMAC-SHA256 webhook verification
 *  - Resend transactional emails
 *  - 100% Daytona Cold-GPU training & multi-LoRA inference dispatcher (via ./daytona.js)
 */

import { constantTimeEqual, toHex } from "./auth.js";
import {
  deleteSandboxById,
  invokeDaytonaInference,
  invokeDaytonaRevise,
  isDaytonaConfigured,
  isWarmInferenceEnabled,
  pollAndBootstrapTrainingSandbox,
  spawnTrainingSandbox,
} from "./daytona.js";

export { deleteSandboxById, pollAndBootstrapTrainingSandbox };

const textEncoder = new TextEncoder();

function parseUtcTimestampMs(ts) {
  if (!ts) return NaN;
  const raw = String(ts).trim();
  if (!raw) return NaN;
  const iso = raw.includes("T") ? (/[zZ]|[+-]\d{2}:?\d{2}$/.test(raw) ? raw : `${raw}Z`) : `${raw.replace(" ", "T")}Z`;
  return Date.parse(iso);
}

export function isGrandfatheredUser(user, env = {}) {
  const cutoffStr = String(env.LEGACY_PRICING_CUTOFF || "2026-12-09 22:45:00").trim();
  if (!cutoffStr || !user || !user.created_at) return false;
  const userMs = parseUtcTimestampMs(user.created_at);
  const cutoffMs = parseUtcTimestampMs(cutoffStr);
  if (!Number.isFinite(userMs) || !Number.isFinite(cutoffMs)) return false;
  return userMs < cutoffMs;
}

export function getPricingConfig(env = {}, user = null) {
  const standardInput = Number(env.INPUT_PRICE_PER_M_CENTS || 120);
  const standardOutput = Number(env.OUTPUT_PRICE_PER_M_CENTS || 450);
  const legacyInput = Number(env.LEGACY_INPUT_PRICE_PER_M_CENTS || 40);
  const legacyOutput = Number(env.LEGACY_OUTPUT_PRICE_PER_M_CENTS || 150);
  const legacy = user ? isGrandfatheredUser(user, env) : false;
  const extraVoicePriceCents = Number(env.EXTRA_VOICE_PRICE_CENTS || 1000);
  return {
    maxContextTokens: Number(env.MAX_CONTEXT_TOKENS || 32000),
    inputPricePerMCents: legacy ? legacyInput : standardInput,
    outputPricePerMCents: legacy ? legacyOutput : standardOutput,
    standardInputPricePerMCents: standardInput,
    standardOutputPricePerMCents: standardOutput,
    legacyPricing: legacy,
    pricingTier: legacy ? "legacy" : "standard",
    extraVoicePriceCents,
    extraVoicePriceMicros: extraVoicePriceCents * 10000,
    publicBaseUrl: String(env.PUBLIC_BASE_URL || "https://prosode.dev").replace(/\/+$/, ""),
    defaultBaseModel: String(env.DEFAULT_BASE_MODEL || "Qwen/Qwen3.5-9B-Base"),
  };
}

/**
 * Rough token estimator (~4 chars per token) for pre-flight 32k context window guard.
 */
export function estimateTokens(text) {
  const s = String(text ?? "");
  if (!s) return 0;
  return Math.ceil(s.length / 4);
}

/**
 * Exact micro-dollar cost calculation (1 USD = 1,000,000 micros; 1 cent = 10,000 micros).
 *
 * Standard: 120 cents / 1M input ($1.20), 450 cents / 1M output ($4.50).
 * Legacy grandfathered accounts: 40 cents / 1M input ($0.40), 150 cents / 1M output ($1.50).
 */
export function calculateCostMicros(inputTokens, outputTokens, env = {}, user = null) {
  const { inputPricePerMCents, outputPricePerMCents } = getPricingConfig(env, user);
  const inTok = Math.max(0, Math.floor(Number(inputTokens) || 0));
  const outTok = Math.max(0, Math.floor(Number(outputTokens) || 0));
  return Math.ceil((inTok * inputPricePerMCents + outTok * outputPricePerMCents) / 100);
}

export function microsToUsdString(micros) {
  return (Number(micros || 0) / 1_000_000).toFixed(4);
}

// ============================================================================
// STRIPE (Checkout Sessions + HMAC-SHA256 Webhook Verification)
// ============================================================================

export async function createCheckoutSession(
  env,
  { user, kind = "credits", amountCents, voiceId = null, voiceSlug = null, successUrl, cancelUrl }
) {
  if (!env.STRIPE_SECRET_KEY) {
    return { ok: false, status: 503, error: "Stripe billing not configured yet" };
  }

  const pricing = getPricingConfig(env);
  const isExtraVoice = kind === "extra_voice";
  const cents = isExtraVoice
    ? pricing.extraVoicePriceCents
    : Math.max(500, Math.min(50000, Math.round(Number(amountCents) || 1000)));

  const productName = isExtraVoice
    ? `Prosode custom voice fine-tune${voiceSlug ? ` (${voiceSlug})` : ""}`
    : `Prosode API credit top-up ($${(cents / 100).toFixed(2)})`;

  const params = new URLSearchParams();
  params.set("mode", "payment");
  params.set("success_url", successUrl || `${pricing.publicBaseUrl}/app?checkout=success`);
  params.set("cancel_url", cancelUrl || `${pricing.publicBaseUrl}/app?checkout=cancelled`);
  params.set("line_items[0][price_data][currency]", "usd");
  params.set("line_items[0][price_data][unit_amount]", String(cents));
  params.set("line_items[0][price_data][product_data][name]", productName);
  params.set("line_items[0][quantity]", "1");
  params.set("metadata[kind]", isExtraVoice ? "extra_voice" : "credits");
  params.set("metadata[user_id]", user.id);
  params.set("metadata[credit_micros]", String(cents * 10000));
  if (voiceId) params.set("metadata[voice_id]", voiceId);
  if (voiceSlug) params.set("metadata[voice_slug]", voiceSlug);

  if (user.stripe_customer_id) {
    params.set("customer", user.stripe_customer_id);
  } else if (user.email) {
    params.set("customer_email", user.email);
  }

  const res = await fetch("https://api.stripe.com/v1/checkout/sessions", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${env.STRIPE_SECRET_KEY}`,
      "Content-Type": "application/x-www-form-urlencoded",
    },
    body: params.toString(),
  });

  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    return {
      ok: false,
      status: 502,
      error: data?.error?.message || `Stripe Checkout failed (${res.status})`,
    };
  }

  return {
    ok: true,
    id: data.id,
    url: data.url,
    amount_cents: cents,
    kind: isExtraVoice ? "extra_voice" : "credits",
  };
}

/**
 * Verify Stripe-Signature header using Web Crypto HMAC-SHA256.
 */
export async function verifyStripeSignature(rawBody, signatureHeader, webhookSecret, toleranceSec = 300) {
  if (!signatureHeader || !webhookSecret) return false;

  const parts = String(signatureHeader).split(",").map((p) => p.trim());
  let timestamp = null;
  const v1Sigs = [];

  for (const p of parts) {
    const idx = p.indexOf("=");
    if (idx === -1) continue;
    const k = p.slice(0, idx);
    const v = p.slice(idx + 1);
    if (k === "t") timestamp = Number(v);
    if (k === "v1") v1Sigs.push(v);
  }

  if (!timestamp || !Number.isFinite(timestamp) || v1Sigs.length === 0) {
    return false;
  }

  const nowSec = Math.floor(Date.now() / 1000);
  if (Math.abs(nowSec - timestamp) > toleranceSec) {
    return false;
  }

  const key = await crypto.subtle.importKey(
    "raw",
    textEncoder.encode(webhookSecret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"]
  );
  const signedPayload = `${timestamp}.${rawBody}`;
  const sigBytes = await crypto.subtle.sign("HMAC", key, textEncoder.encode(signedPayload));
  const expectedHex = toHex(sigBytes);

  for (const candidate of v1Sigs) {
    if (await constantTimeEqual(candidate, expectedHex)) {
      return true;
    }
  }
  return false;
}

/**
 * Handle verified Stripe webhook events (`checkout.session.completed`).
 */
export async function handleStripeWebhook(request, env, { onVoiceUnlocked } = {}) {
  if (!env.STRIPE_WEBHOOK_SECRET) {
    return { ok: false, status: 503, error: "Stripe webhook secret not configured yet" };
  }

  const rawBody = await request.text();
  const sigHeader = request.headers.get("stripe-signature") || "";
  const valid = await verifyStripeSignature(rawBody, sigHeader, env.STRIPE_WEBHOOK_SECRET);
  if (!valid) {
    return { ok: false, status: 400, error: "Invalid Stripe webhook signature" };
  }

  let event;
  try {
    event = JSON.parse(rawBody);
  } catch {
    return { ok: false, status: 400, error: "Malformed Stripe webhook JSON" };
  }

  if (event.type !== "checkout.session.completed") {
    return { ok: true, ignored: true, type: event.type };
  }

  const session = event.data?.object || {};
  const meta = session.metadata || {};
  const userId = meta.user_id;
  const kind = meta.kind || "credits";
  const amountCents = Number(session.amount_total || 0);
  const creditMicros = Number(meta.credit_micros || amountCents * 10000);

  if (!userId) {
    return { ok: true, ignored: true, reason: "missing_user_id_metadata" };
  }

  if (session.customer) {
    await env.DB.prepare(
      `UPDATE users SET stripe_customer_id = COALESCE(stripe_customer_id, ?) WHERE id = ?`
    )
      .bind(String(session.customer), userId)
      .run();
  }

  if (kind === "extra_voice" && meta.voice_id && typeof onVoiceUnlocked === "function") {
    const unlockResult = await onVoiceUnlocked({
      voiceId: meta.voice_id,
      userId,
      costCents: amountCents || getPricingConfig(env).extraVoicePriceCents,
      sessionId: session.id,
    });
    return { ok: true, handled: "extra_voice", unlockResult };
  }

  // Default: credit user's balance (works for both credit top-ups and prepaid extra-voice credits)
  if (creditMicros > 0) {
    await env.DB.prepare(
      `UPDATE users SET credit_balance_micros = credit_balance_micros + ? WHERE id = ?`
    )
      .bind(creditMicros, userId)
      .run();
  }

  return { ok: true, handled: "credits", user_id: userId, credit_micros: creditMicros };
}

// ============================================================================
// RESEND (Transactional Email)
// ============================================================================

export async function sendEmail(env, { to, subject, text }) {
  if (!env.RESEND_API_KEY) {
    return { ok: false, skipped: true, reason: "resend_not_configured" };
  }
  if (!to) {
    return { ok: false, skipped: true, reason: "missing_recipient" };
  }

  const from = env.RESEND_FROM || "Prosode <hello@prosode.dev>";
  const res = await fetch("https://api.resend.com/emails", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${env.RESEND_API_KEY}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      from,
      to: [to],
      subject,
      text,
    }),
  });

  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    return { ok: false, status: res.status, error: data?.message || "Resend API error" };
  }
  return { ok: true, id: data.id };
}

export async function sendVoiceReadyEmail(env, { to, slug, sampleCount, metrics }) {
  const baseUrl = getPricingConfig(env).publicBaseUrl;
  const lines = [
    `Your voice ${slug} is ready.`,
    "",
    `Samples trained: ${sampleCount || 0}`,
  ];
  if (metrics && typeof metrics === "object" && Object.keys(metrics).length > 0) {
    const summaryParts = [];
    if (metrics.train_loss != null) summaryParts.push(`loss ${Number(metrics.train_loss).toFixed(3)}`);
    if (metrics.duration_sec != null) summaryParts.push(`${Math.round(metrics.duration_sec)}s`);
    if (summaryParts.length > 0) {
      lines.push(`Training summary: ${summaryParts.join(", ")}`);
    }
  }
  lines.push(
    "",
    "Test it in your workspace:",
    `${baseUrl}/app`,
    "",
    "Or call it from the API:",
    `curl ${baseUrl}/v1/draft \\`,
    `  -H "Authorization: Bearer $PROSODE_API_KEY" \\`,
    `  -H "Content-Type: application/json" \\`,
    `  -d '{"model":"${slug}","source_text":"Write your complete factual draft here with every exact number, name, and URL."}'`,
    "",
    "Prosode"
  );

  return sendEmail(env, {
    to,
    subject: `Your voice ${slug} is ready`,
    text: lines.join("\n"),
  });
}

// ============================================================================
// GPU BACKEND DISPATCHER (100% Daytona REST API, Cold by Default, $0/hr Idle)
// ============================================================================

export { isDaytonaConfigured, isWarmInferenceEnabled };

export async function dispatchTrainingJob(env, payload, options = {}) {
  return spawnTrainingSandbox(env, payload, options);
}

function normalizeEngineResponse(res, fallbackError = "Daytona inference failed") {
  if (!res.ok) {
    return {
      ok: false,
      configured: Boolean(res.configured),
      warming: Boolean(res.warming),
      sandboxId: res.sandboxId || null,
      status: res.status || 502,
      error: res.error || fallbackError,
    };
  }

  const data = res.data || {};
  const text =
    typeof data.text === "string"
      ? data.text
      : typeof data.draft === "string"
        ? data.draft
        : typeof data?.choices?.[0]?.message?.content === "string"
          ? data.choices[0].message.content
          : "";

  const inputTokens = Number(
    data.input_tokens ?? data?.usage?.prompt_tokens ?? data?.usage?.input_tokens ?? 0
  );
  const outputTokens = Number(
    data.output_tokens ??
      data?.usage?.completion_tokens ??
      data?.usage?.output_tokens ??
      (data.revise_mode === "atomic" ? 0 : estimateTokens(text))
  );

  const rawFaith = data.faithfulness && typeof data.faithfulness === "object" ? data.faithfulness : null;
  const faithfulness = rawFaith
    ? {
        anchor_recall: rawFaith.anchor_recall ?? null,
        zero_hallucination: rawFaith.zero_hallucination ?? null,
        copy_4gram: rawFaith.copy_4gram ?? null,
        missing_anchors: Array.isArray(rawFaith.missing_anchors) ? rawFaith.missing_anchors : [],
        hallucinated_tokens: Array.isArray(rawFaith.hallucinated_tokens) ? rawFaith.hallucinated_tokens : [],
        len_ratio: rawFaith.len_ratio ?? null,
      }
    : null;

  return {
    ok: true,
    configured: true,
    provider: "daytona",
    sandboxId: res.sandboxId || data.sandbox_id || null,
    coldStart: Boolean(res.coldStart),
    text,
    inferredFormat: typeof data.inferred_format === "string" ? data.inferred_format : null,
    reviseMode: typeof data.revise_mode === "string" ? data.revise_mode : null,
    revisedSpan: typeof data.revised_span === "string" ? data.revised_span : null,
    originalSpan: typeof data.original_span === "string" ? data.original_span : null,
    appliedReplacements: Array.isArray(data.applied_replacements) ? data.applied_replacements : null,
    unmatchedReplacements: Array.isArray(data.unmatched_replacements) ? data.unmatched_replacements : null,
    faithfulness,
    inputTokens,
    outputTokens,
    latencyMs: Number(res.latencyMs || 0),
    raw: data,
  };
}

export async function callInferenceEngine(env, payload) {
  const res = await invokeDaytonaInference(env, payload);
  return normalizeEngineResponse(res, "Daytona inference failed");
}

export async function callReviseEngine(env, payload) {
  const res = await invokeDaytonaRevise(env, payload);
  return normalizeEngineResponse(res, "Daytona revision failed");
}
