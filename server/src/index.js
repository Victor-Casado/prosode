/**
 * Prosode Control Plane & API Router (Cloudflare Worker)
 *
 * Bindings:
 *  - env.DB            (D1: prosode-db)
 *  - env.ADAPTERS      (R2: prosode-adapters)
 *  - env.WAITLIST      (KV: PROSODE_WAITLIST)
 *  - env.INFER_SANDBOX (KV: PROSODE_INFER_SANDBOX, caches active Daytona inference sandbox)
 *  - env.ASSETS        (Static assets: ./public)
 */

import {
  authenticateRequest,
  generateApiKey,
  generateId,
  verifyInternalSecret,
} from "./auth.js";
import {
  cleanSingleSample,
  cleanroomPreprocess,
  detoxDashesAndQuotes,
  parseRawSamplesInput,
} from "./cleanroom.js";
import {
  calculateCostMicros,
  callInferenceEngine,
  callReviseEngine,
  createCheckoutSession,
  deleteSandboxById,
  dispatchTrainingJob,
  estimateTokens,
  getPricingConfig,
  handleStripeWebhook,
  isDaytonaConfigured,
  isWarmInferenceEnabled,
  microsToUsdString,
  pollAndBootstrapTrainingSandbox,
  sendEmail,
  sendVoiceReadyEmail,
} from "./integrations.js";
import {
  LATEST_MCP_VERSION,
  MCP_PROMPTS,
  MCP_RESOURCES,
  MCP_TOOLS,
  buildCollectionPlaybookMarkdown,
  buildGuideMarkdown,
  handleMcpPayload,
} from "./mcp.js";
import {
  buildAuthorizationServerMetadata,
  buildProtectedResourceMetadata,
  buildWwwAuthenticateHeader,
  handleOAuthApprove,
  handleOAuthClientLookup,
  handleOAuthRegister,
  handleOAuthRevoke,
  handleOAuthToken,
  listOAuthConnections,
  renderOAuthErrorHtml,
  revokeOAuthConnection,
  validateAuthorizeParams,
} from "./oauth.js";
import { BLOG_POSTS } from "./blog_manifest.js";

const BLOG_POST_SLUGS = new Set(BLOG_POSTS.map((post) => post.slug));

function prefersMarkdown(request) {
  const accept = String(request.headers.get("Accept") || "").toLowerCase();
  if (!accept.includes("text/markdown")) return false;
  if (!accept.includes("text/html")) return true;
  let mdQ = 0;
  let htmlQ = 0;
  for (const part of accept.split(",")) {
    const [rawType, ...params] = part.trim().split(";");
    const media = rawType.trim();
    let q = 1;
    for (const p of params) {
      const [k, v] = p.trim().split("=");
      if (k === "q" && v !== undefined) {
        const parsed = Number.parseFloat(v);
        if (Number.isFinite(parsed)) q = parsed;
      }
    }
    if (media === "text/markdown") mdQ = Math.max(mdQ, q);
    if (media === "text/html") htmlQ = Math.max(htmlQ, q);
  }
  return mdQ >= htmlQ;
}

const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, PATCH, DELETE, OPTIONS",
  "Access-Control-Allow-Headers":
    "Authorization, Content-Type, X-API-Key, Accept, MCP-Protocol-Version, Mcp-Session-Id",
  "Access-Control-Expose-Headers": "WWW-Authenticate, MCP-Protocol-Version, Mcp-Session-Id, Retry-After",
};

const VALID_CONTEXT_TYPES = new Set([
  "cold_email",
  "x_post",
  "article",
  "announcement",
  "general",
]);

function jsonResponse(data, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...CORS_HEADERS,
      ...extraHeaders,
    },
  });
}

const MAX_JSON_BODY_BYTES = 2 * 1024 * 1024; // 2 MB cap
const MAX_CONCURRENT_TRAIN_JOBS = 2;
const MAX_TRAIN_SAMPLES = 1000;
const MAX_ATOMIC_REPLACEMENTS = 50;
const MAX_REPLACEMENT_FIND_CHARS = 4000;
const MAX_ATOMIC_DRAFT_CHARS = 200_000;
const MAX_GLOSSARY_TERMS = 50;
const MAX_GLOSSARY_CHARS = 8000;

function safeDecodeURIComponent(raw) {
  try {
    return decodeURIComponent(raw);
  } catch {
    return null;
  }
}

function normalizeGlossaryInput(raw) {
  if (!raw) return null;
  if (typeof raw === "string") {
    const trimmed = raw.trim().slice(0, MAX_GLOSSARY_CHARS);
    return trimmed || null;
  }
  if (typeof raw === "object" && !Array.isArray(raw)) {
    const out = {};
    let totalChars = 0;
    let count = 0;
    for (const [k, v] of Object.entries(raw)) {
      if (count >= MAX_GLOSSARY_TERMS) break;
      const key = String(k || "").trim().slice(0, 120);
      const val = String(v ?? "").trim().slice(0, 400);
      if (!key || !val) continue;
      if (totalChars + key.length + val.length > MAX_GLOSSARY_CHARS) break;
      out[key] = val;
      totalChars += key.length + val.length;
      count += 1;
    }
    return count > 0 ? out : null;
  }
  return null;
}

function isUnlimitedUser(env, user) {
  const email = String(user?.email || "").trim().toLowerCase();
  if (!email) return false;
  const raw = String(env?.UNLIMITED_EMAILS || "zotorx@gmail.com");
  const allowed = new Set(
    raw
      .split(",")
      .map((s) => s.trim().toLowerCase())
      .filter(Boolean)
  );
  return allowed.has(email);
}

async function readJsonBody(request, { expectObject = false } = {}) {
  const lenHdr = Number(request.headers.get("content-length") || 0);
  if (lenHdr > MAX_JSON_BODY_BYTES) {
    return { ok: false, status: 413, error: "Request body exceeds 2 MB limit." };
  }
  try {
    const raw = await request.text();
    if (raw.length > MAX_JSON_BODY_BYTES) {
      return { ok: false, status: 413, error: "Request body exceeds 2 MB limit." };
    }
    const data = JSON.parse(raw || "{}");
    if (expectObject && (!data || typeof data !== "object" || Array.isArray(data))) {
      return { ok: false, status: 400, error: "Request body must be a JSON object." };
    }
    return { ok: true, data };
  } catch {
    return { ok: false, status: 400, error: "Invalid JSON request body" };
  }
}

function normalizeSlug(rawSlug) {
  const s = String(rawSlug || "")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 48);
  return s;
}

function safeParseJson(str) {
  if (!str) return null;
  try {
    return JSON.parse(str);
  } catch {
    return null;
  }
}

const VALID_EDIT_VERDICTS = new Set(["edited", "approved", "rejected"]);
const VALID_EDIT_SOURCES = new Set(["mcp", "playground", "api"]);
const VALID_DRAFT_MODES = new Set(["auto", "translate", "notes"]);
const RECOMMENDED_RETRAIN_THRESHOLD = 5;

function isBulletedNotesText(str) {
  const lines = String(str || "")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  return lines.length > 0 && lines.every((l) => /^[-*•]\s+/.test(l));
}

function formatVoiceRow(row, latestJob = null) {
  if (!row) return null;
  const freeRetrainsUsed = Number(row.free_retrains_used || 0);
  // Strip internal infrastructure fields (r2_samples_key, r2_adapter_key, user_id) from public API & MCP listings
  return {
    id: row.id,
    slug: row.slug,
    display_name: row.display_name,
    voice_description: row.voice_description || null,
    context_type: row.context_type,
    base_model: row.base_model,
    status: row.status,
    generation: Number(row.generation || 1),
    free_retrains_used: freeRetrainsUsed,
    free_retrain_available: freeRetrainsUsed === 0,
    pending_edits_count: Number(row.pending_edits_count || 0),
    total_edits_count: Number(row.total_edits_count || 0),
    sample_count: Number(row.sample_count || 0),
    dropped_count: Number(row.dropped_count || 0),
    metrics: safeParseJson(row.metrics_json),
    error_message: row.error_message || null,
    created_at: row.created_at,
    updated_at: row.updated_at,
    ...(row.latest_job_status ? { latest_job_status: row.latest_job_status } : {}),
    ...(latestJob ? { latest_job: latestJob } : {}),
  };
}

// ============================================================================
// SHARED WORKSPACE SERVICES (Used by REST endpoints, Stripe webhooks, and MCP)
// ============================================================================

function createServices(env, ctx = null) {
  const pricing = getPricingConfig(env);

  async function listVoices(user) {
    const { results } = await env.DB.prepare(
      `SELECT v.id, v.slug, v.display_name, v.voice_description, v.context_type, v.base_model, v.status,
              COALESCE(v.generation, 1) AS generation,
              COALESCE(v.free_retrains_used, 0) AS free_retrains_used,
              v.sample_count, v.dropped_count, v.r2_samples_key, v.r2_adapter_key,
              v.metrics_json, v.error_message, v.created_at, v.updated_at,
              (SELECT COUNT(*) FROM voice_edits e
               WHERE e.voice_id = v.id AND e.consumed_in_generation IS NULL AND e.verdict != 'rejected') AS pending_edits_count,
              (SELECT COUNT(*) FROM voice_edits e
               WHERE e.voice_id = v.id) AS total_edits_count,
              (SELECT j.status FROM training_jobs j
               WHERE j.voice_id = v.id ORDER BY j.created_at DESC LIMIT 1) AS latest_job_status
       FROM voices v
       WHERE v.user_id = ? AND v.status != 'deleted'
       ORDER BY v.created_at DESC`
    )
      .bind(user.id)
      .all();

    return {
      ok: true,
      voices: (results || []).map((r) => formatVoiceRow(r)),
    };
  }

  async function findVoiceForUser(userId, idOrSlug) {
    return env.DB.prepare(
      `SELECT v.id, v.user_id, v.slug, v.display_name, v.voice_description, v.context_type, v.base_model, v.status,
              COALESCE(v.generation, 1) AS generation,
              COALESCE(v.free_retrains_used, 0) AS free_retrains_used,
              v.sample_count, v.dropped_count, v.r2_samples_key, v.r2_adapter_key,
              v.metrics_json, v.error_message, v.created_at, v.updated_at,
              (SELECT COUNT(*) FROM voice_edits e
               WHERE e.voice_id = v.id AND e.consumed_in_generation IS NULL AND e.verdict != 'rejected') AS pending_edits_count,
              (SELECT COUNT(*) FROM voice_edits e
               WHERE e.voice_id = v.id) AS total_edits_count,
              (SELECT j.status FROM training_jobs j
               WHERE j.voice_id = v.id ORDER BY j.created_at DESC LIMIT 1) AS latest_job_status
       FROM voices v
       WHERE v.user_id = ? AND v.status != 'deleted' AND (v.id = ? OR v.slug = ?)
       LIMIT 1`
    )
      .bind(userId, idOrSlug, idOrSlug)
      .first();
  }

  async function getVoice(user, idOrSlug) {
    let voice = await findVoiceForUser(user.id, idOrSlug);
    if (!voice) {
      return { ok: false, status: 404, error: "Voice not found" };
    }
    let latestJob = await env.DB.prepare(
      `SELECT id, provider, provider_job_id, status, progress_pct, cost_cents,
              paid_via, started_at, finished_at, created_at
       FROM training_jobs
       WHERE voice_id = ?
       ORDER BY created_at DESC
       LIMIT 1`
    )
      .bind(voice.id)
      .first();

    // Idempotent lazy bootstrap: if GPU sandbox was still creating during POST /v1/voices or /retrain,
    // launch training immediately once Daytona reports state === 'started'.
    if (
      latestJob &&
      latestJob.status === "queued" &&
      latestJob.provider_job_id &&
      isDaytonaConfigured(env)
    ) {
      const keepVoiceLive = voice.status === "ready" && Boolean(voice.r2_adapter_key);
      const nextGen = Number(voice.generation || 1) + 1;
      const targetAdapterKey = keepVoiceLive
        ? `adapters/${user.id}/${voice.id}/adapter_gen${nextGen}.tar.gz`
        : `adapters/${user.id}/${voice.id}/adapter.tar.gz`;
      const targetSamplesKey = keepVoiceLive
        ? `samples/${user.id}/${voice.id}/train_gen${nextGen}.jsonl`
        : voice.r2_samples_key;
      const webhookUrl = `${pricing.publicBaseUrl}/internal/jobs/${latestJob.id}/webhook`;
      const boot = await pollAndBootstrapTrainingSandbox(env, latestJob.provider_job_id, {
        job_id: latestJob.id,
        voice_id: voice.id,
        voice_description: describeVoice(voice),
        samples_r2_key: targetSamplesKey,
        base_model: voice.base_model,
        adapter_key: targetAdapterKey,
        callback_url: webhookUrl,
        format: voice.context_type || "post",
      });
      if (boot.launched) {
        const stmts = [
          env.DB.prepare(
            `UPDATE training_jobs SET status = 'training', progress_pct = 10, started_at = datetime('now') WHERE id = ?`
          ).bind(latestJob.id),
        ];
        if (!keepVoiceLive) {
          stmts.push(
            env.DB.prepare(
              `UPDATE voices SET status = 'training', updated_at = datetime('now') WHERE id = ?`
            ).bind(voice.id)
          );
          voice = { ...voice, status: "training" };
        }
        await env.DB.batch(stmts);
        voice = { ...voice, latest_job_status: "training" };
        latestJob = { ...latestJob, status: "training", progress_pct: 10 };
      } else if (boot.failed) {
        const stmts = [
          env.DB.prepare(
            `UPDATE training_jobs SET status = 'failed', finished_at = datetime('now') WHERE id = ?`
          ).bind(latestJob.id),
        ];
        if (!keepVoiceLive) {
          stmts.push(
            env.DB.prepare(
              `UPDATE voices SET status = 'failed', error_message = ?, updated_at = datetime('now') WHERE id = ?`
            ).bind(boot.error || "Daytona training sandbox failed", voice.id)
          );
          voice = { ...voice, status: "failed", error_message: boot.error || "Daytona training sandbox failed" };
        }
        await env.DB.batch(stmts);
        voice = { ...voice, latest_job_status: "failed" };
        latestJob = { ...latestJob, status: "failed" };
      }
    }

    return { ok: true, voice: formatVoiceRow(voice, latestJob || null) };
  }

  function describeVoice(voice) {
    const custom = String(voice?.voice_description || "").trim();
    if (custom) return custom;
    const label = voice.display_name || voice.slug || "custom voice";
    const ctx = voice.context_type || "general";
    return `Authentic ${ctx.replace(/_/g, " ")} writing voice for ${label}`;
  }

  async function queueAndDispatchTraining({
    user,
    voice,
    paidVia,
    costCents,
    targetAdapterKey = null,
    samplesR2Key = null,
    keepVoiceLive = false,
  }) {
    const jobId = generateId("job");
    const adapterKey = targetAdapterKey || `adapters/${user.id}/${voice.id}/adapter.tar.gz`;
    const samplesKey = samplesR2Key || voice.r2_samples_key;
    const webhookUrl = `${pricing.publicBaseUrl}/internal/jobs/${jobId}/webhook`;

    await env.DB.prepare(
      `INSERT INTO training_jobs (id, voice_id, user_id, provider, status, progress_pct, cost_cents, paid_via)
       VALUES (?, ?, ?, 'daytona', 'queued', 0, ?, ?)`
    )
      .bind(jobId, voice.id, user.id, costCents, paidVia)
      .run();

    // Matches prosode-gpu/daytona_train_job.py manifest schema exactly
    const dispatch = await dispatchTrainingJob(
      env,
      {
        job_id: jobId,
        voice_id: voice.id,
        voice_description: describeVoice(voice),
        samples_r2_key: samplesKey,
        base_model: voice.base_model,
        adapter_key: adapterKey,
        callback_url: webhookUrl,
        format: voice.context_type || "post",
      },
      { ctx }
    );

    if (dispatch.dispatched && dispatch.providerJobId) {
      const nextStatus = dispatch.launched ? "training" : "queued";
      const nextPct = dispatch.launched ? 10 : 5;
      await env.DB.prepare(
        `UPDATE training_jobs
         SET provider_job_id = ?,
             status = ?,
             progress_pct = ?,
             started_at = CASE WHEN ? THEN datetime('now') ELSE started_at END
         WHERE id = ?`
      )
        .bind(String(dispatch.providerJobId), nextStatus, nextPct, dispatch.launched ? 1 : 0, jobId)
        .run();
      if (!keepVoiceLive) {
        await env.DB.prepare(
          `UPDATE voices SET status = ?, updated_at = datetime('now') WHERE id = ?`
        )
          .bind(nextStatus, voice.id)
          .run();
      } else {
        await env.DB.prepare(`UPDATE voices SET updated_at = datetime('now') WHERE id = ?`)
          .bind(voice.id)
          .run();
      }
    } else if (dispatch.configured && !dispatch.dispatched) {
      await env.DB.prepare(
        `UPDATE training_jobs SET status = 'failed', finished_at = datetime('now') WHERE id = ?`
      )
        .bind(jobId)
        .run();
      if (!keepVoiceLive) {
        await env.DB.prepare(
          `UPDATE voices SET status = 'failed', error_message = ?, updated_at = datetime('now') WHERE id = ?`
        )
          .bind(dispatch.error || "Dispatch failed", voice.id)
          .run();
      }
    }

    return { jobId, dispatch, adapterKey, samplesKey };
  }

  async function createVoice(user, body) {
    const slug = normalizeSlug(body?.slug || body?.model);
    if (!slug || slug.length < 2) {
      return {
        ok: false,
        status: 400,
        error: "Please provide a valid voice slug (2-48 lowercase letters, numbers, _ or -).",
      };
    }

    const displayName = String(body?.display_name || body?.name || slug).trim().slice(0, 80) || slug;
    const voiceDescription =
      typeof body?.voice_description === "string" && body.voice_description.trim()
        ? body.voice_description.trim().slice(0, 1000)
        : null;
    const rawCtx = String(body?.context_type || "general").trim().toLowerCase();
    const contextType = VALID_CONTEXT_TYPES.has(rawCtx) ? rawCtx : "general";
    const baseModel = String(body?.base_model || pricing.defaultBaseModel).trim().slice(0, 120);

    const existing = await env.DB.prepare(
      `SELECT id, status, r2_samples_key FROM voices WHERE user_id = ? AND slug = ? AND status != 'deleted' LIMIT 1`
    )
      .bind(user.id, slug)
      .first();
    if (existing) {
      if (existing.status === "pending_payment") {
        // Replace abandoned unpaid checkout attempt cleanly instead of blocking the slug
        if (existing.r2_samples_key) {
          await env.ADAPTERS.delete(existing.r2_samples_key).catch(() => {});
        }
        await env.DB.prepare(`DELETE FROM voices WHERE id = ? AND user_id = ?`)
          .bind(existing.id, user.id)
          .run();
      } else {
        return {
          ok: false,
          status: 409,
          error: `A voice with slug '${slug}' already exists in your workspace.`,
        };
      }
    }

    // Concurrency guard: prevent runaway GPU spend (max 2 active training jobs per user)
    const activeJobsRow = await env.DB.prepare(
      `SELECT COUNT(*) AS cnt FROM training_jobs
       WHERE user_id = ? AND status IN ('queued', 'cleaning', 'training')`
    )
      .bind(user.id)
      .first();
    if (Number(activeJobsRow?.cnt || 0) >= MAX_CONCURRENT_TRAIN_JOBS) {
      return {
        ok: false,
        status: 429,
        error: `You already have ${MAX_CONCURRENT_TRAIN_JOBS} voice training jobs running. Wait for one to finish before starting another.`,
      };
    }

    const rawSamples = parseRawSamplesInput(body?.samples ?? body?.raw_text ?? []);
    if (rawSamples.length === 0) {
      return {
        ok: false,
        status: 400,
        error: "Provide at least 5 real writing samples in 'samples' (or 'raw_text').",
      };
    }
    if (rawSamples.length > MAX_TRAIN_SAMPLES) {
      return {
        ok: false,
        status: 400,
        error: `Maximum ${MAX_TRAIN_SAMPLES} writing samples per voice (20 to 200 recommended).`,
      };
    }

    const cleanResult = cleanroomPreprocess(rawSamples);
    if (cleanResult.keptCount < 5) {
      return {
        ok: false,
        status: 400,
        error: `Only ${cleanResult.keptCount} clean samples remained after Zero-Orphan Cleanroom filtering (minimum 5 required; 15-100 recommended).`,
        cleanroom: {
          kept_count: cleanResult.keptCount,
          dropped_count: cleanResult.droppedCount,
          drop_reasons: cleanResult.dropReasons,
        },
      };
    }

    // Re-read fresh billing state from D1 before deciding free tier vs $10 credit vs checkout
    const freshUser = await env.DB.prepare(
      `SELECT id, email, stripe_customer_id, free_voice_used, credit_balance_micros FROM users WHERE id = ? LIMIT 1`
    )
      .bind(user.id)
      .first();
    if (!freshUser) {
      return { ok: false, status: 404, error: "User record not found" };
    }

    const voiceId = generateId("voc");
    const r2SamplesKey = `samples/${user.id}/${voiceId}/train.jsonl`;
    const jsonlPayload =
      cleanResult.cleaned
        .map((item, idx) =>
          JSON.stringify({
            id: `${voiceId}_${idx + 1}`,
            context_type: contextType,
            words: item.words,
            text: item.text,
          })
        )
        .join("\n") + "\n";

    let paidVia = null;
    let costCents = 0;

    if (isUnlimitedUser(env, freshUser)) {
      paidVia = "unlimited";
      costCents = 0;
    }

    if (!paidVia && Number(freshUser.free_voice_used) === 0) {
      const claim = await env.DB.prepare(
        `UPDATE users SET free_voice_used = 1 WHERE id = ? AND free_voice_used = 0`
      )
        .bind(user.id)
        .run();
      if (claim?.meta?.changes === 1) {
        paidVia = "free_tier";
        costCents = 0;
      }
    }

    if (!paidVia && Number(freshUser.credit_balance_micros) >= pricing.extraVoicePriceMicros) {
      const debit = await env.DB.prepare(
        `UPDATE users
         SET credit_balance_micros = credit_balance_micros - ?
         WHERE id = ? AND credit_balance_micros >= ?`
      )
        .bind(pricing.extraVoicePriceMicros, user.id, pricing.extraVoicePriceMicros)
        .run();
      if (debit?.meta?.changes === 1) {
        paidVia = "credits";
        costCents = pricing.extraVoicePriceCents;
      }
    }

    if (!paidVia) {
      // Optionally create pending_payment voice + Stripe Checkout link when requested
      if (body?.create_checkout && env.STRIPE_SECRET_KEY) {
        await env.ADAPTERS.put(r2SamplesKey, jsonlPayload, {
          httpMetadata: { contentType: "application/x-ndjson" },
        });
        await env.DB.prepare(
          `INSERT INTO voices
             (id, user_id, slug, display_name, voice_description, context_type, base_model, status, sample_count, dropped_count, r2_samples_key)
           VALUES (?, ?, ?, ?, ?, ?, ?, 'pending_payment', ?, ?, ?)`
        )
          .bind(
            voiceId,
            user.id,
            slug,
            displayName,
            voiceDescription,
            contextType,
            baseModel,
            cleanResult.keptCount,
            cleanResult.droppedCount,
            r2SamplesKey
          )
          .run();

        const checkout = await createCheckoutSession(env, {
          user: freshUser,
          kind: "extra_voice",
          voiceId,
          voiceSlug: slug,
        });

        return {
          ok: false,
          status: 402,
          error: "Your 1 free custom voice has been used. Complete the $10 checkout to start training.",
          voice_id: voiceId,
          required_cents: pricing.extraVoicePriceCents,
          checkout_url: checkout.ok ? checkout.url : null,
        };
      }

      return {
        ok: false,
        status: 402,
        error: `Your 1 free custom voice has been used. Each additional voice costs $${(
          pricing.extraVoicePriceCents / 100
        ).toFixed(0)}. Add credits via /api/billing/checkout or pass create_checkout: true.`,
        required_cents: pricing.extraVoicePriceCents,
        credit_balance_micros: Number(freshUser.credit_balance_micros || 0),
      };
    }

    // Upload cleaned training samples JSONL to R2
    await env.ADAPTERS.put(r2SamplesKey, jsonlPayload, {
      httpMetadata: { contentType: "application/x-ndjson" },
    });

    await env.DB.prepare(
      `INSERT INTO voices
         (id, user_id, slug, display_name, voice_description, context_type, base_model, status, sample_count, dropped_count, r2_samples_key)
       VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?)`
    )
      .bind(
        voiceId,
        user.id,
        slug,
        displayName,
        voiceDescription,
        contextType,
        baseModel,
        cleanResult.keptCount,
        cleanResult.droppedCount,
        r2SamplesKey
      )
      .run();

    const voiceRow = await findVoiceForUser(user.id, voiceId);
    const { jobId, dispatch } = await queueAndDispatchTraining({
      user,
      voice: voiceRow,
      paidVia,
      costCents,
    });
    const updatedVoice = await findVoiceForUser(user.id, voiceId);

    return {
      ok: true,
      status: 202,
      voice: formatVoiceRow(updatedVoice),
      job_id: jobId,
      provider: "daytona",
      provider_job_id: dispatch.providerJobId || null,
      paid_via: paidVia,
      cost_cents: costCents,
      gpu_dispatched: Boolean(dispatch.dispatched),
      ...(dispatch.configured ? {} : { note: "Training queued; DAYTONA_API_KEY not configured yet." }),
      cleanroom: {
        kept_count: cleanResult.keptCount,
        dropped_count: cleanResult.droppedCount,
        drop_reasons: cleanResult.dropReasons,
      },
    };
  }

  async function updateVoice(user, idOrSlug, body = {}) {
    const voice = await findVoiceForUser(user.id, idOrSlug);
    if (!voice) {
      return { ok: false, status: 404, error: "Voice not found" };
    }

    const hasName = body.name !== undefined || body.display_name !== undefined;
    const hasDesc = body.voice_description !== undefined;
    if (!hasName && !hasDesc) {
      return {
        ok: false,
        status: 400,
        error: "Provide 'name' (or 'display_name') and/or 'voice_description' to update.",
      };
    }

    let nextDisplayName = voice.display_name;
    if (hasName) {
      const rawName = String(body.display_name ?? body.name ?? "").trim().slice(0, 80);
      if (!rawName) {
        return { ok: false, status: 400, error: "Voice name cannot be empty." };
      }
      nextDisplayName = rawName;
    }

    let nextDescription = voice.voice_description || null;
    if (hasDesc) {
      const rawDesc = String(body.voice_description ?? "").trim().slice(0, 1000);
      nextDescription = rawDesc || null;
    }

    await env.DB.prepare(
      `UPDATE voices
       SET display_name = ?,
           voice_description = ?,
           updated_at = datetime('now')
       WHERE id = ? AND user_id = ?`
    )
      .bind(nextDisplayName, nextDescription, voice.id, user.id)
      .run();

    const updated = await findVoiceForUser(user.id, voice.id);
    return { ok: true, voice: formatVoiceRow(updated) };
  }

  async function deleteVoice(user, idOrSlug) {
    const voice = await findVoiceForUser(user.id, idOrSlug);
    if (!voice) {
      return { ok: false, status: 404, error: "Voice not found" };
    }

    const r2Deletes = [];
    if (voice.r2_samples_key) r2Deletes.push(env.ADAPTERS.delete(voice.r2_samples_key));
    if (voice.r2_adapter_key) r2Deletes.push(env.ADAPTERS.delete(voice.r2_adapter_key));
    if (r2Deletes.length > 0) {
      await Promise.allSettled(r2Deletes);
    }

    await env.DB.prepare(`DELETE FROM voices WHERE id = ? AND user_id = ?`)
      .bind(voice.id, user.id)
      .run();

    return { ok: true, deleted: true, id: voice.id, slug: voice.slug };
  }

  async function unlockPaidVoice({ voiceId, userId, costCents }) {
    const voice = await env.DB.prepare(
      `SELECT id, user_id, slug, display_name, voice_description, context_type, base_model, status,
              COALESCE(generation, 1) AS generation,
              COALESCE(free_retrains_used, 0) AS free_retrains_used,
              r2_samples_key, r2_adapter_key
       FROM voices WHERE id = ? AND user_id = ? LIMIT 1`
    )
      .bind(voiceId, userId)
      .first();

    if (!voice) {
      return { unlocked: false, reason: "voice_not_found" };
    }

    if (voice.status === "pending_payment") {
      await env.DB.prepare(
        `UPDATE voices SET status = 'queued', updated_at = datetime('now') WHERE id = ?`
      )
        .bind(voice.id)
        .run();

      const { jobId, dispatch } = await queueAndDispatchTraining({
        user: { id: userId },
        voice,
        paidVia: "stripe_checkout",
        costCents,
      });
      return { unlocked: true, job_id: jobId, dispatched: Boolean(dispatch.dispatched) };
    }

    // Gen 2+ retrain checkout completion: existing adapter stays live while nextGen trains
    if (voice.status === "ready") {
      const nextGen = Number(voice.generation || 1) + 1;
      const genSamplesKey = `samples/${userId}/${voice.id}/train_gen${nextGen}.jsonl`;
      const genAdapterKey = `adapters/${userId}/${voice.id}/adapter_gen${nextGen}.tar.gz`;
      const staged = await env.ADAPTERS.get(genSamplesKey);
      if (!staged) {
        return { unlocked: false, reason: "retrain_dataset_not_staged" };
      }

      const { jobId, dispatch } = await queueAndDispatchTraining({
        user: { id: userId },
        voice,
        paidVia: "stripe_checkout",
        costCents,
        samplesR2Key: genSamplesKey,
        targetAdapterKey: genAdapterKey,
        keepVoiceLive: true,
      });
      return {
        unlocked: true,
        retrain: true,
        target_generation: nextGen,
        job_id: jobId,
        dispatched: Boolean(dispatch.dispatched),
      };
    }

    return { unlocked: false, reason: "voice_not_pending" };
  }

  async function saveVoiceEdit(
    user,
    idOrSlug,
    {
      original_draft,
      edited_text,
      notes = "",
      edit_note = "",
      verdict = "edited",
      request_id = null,
      source = "api",
    } = {}
  ) {
    const voice = await findVoiceForUser(user.id, idOrSlug);
    if (!voice) {
      return { ok: false, status: 404, error: "Voice not found" };
    }

    const normVerdict = String(verdict || "edited").trim().toLowerCase();
    if (!VALID_EDIT_VERDICTS.has(normVerdict)) {
      return {
        ok: false,
        status: 400,
        error: "Invalid verdict. Must be 'edited', 'approved', or 'rejected'.",
      };
    }

    const originalDraft = String(original_draft || "").trim();
    let editedText = String(edited_text || "").trim();
    if (normVerdict === "approved" && !editedText) {
      editedText = originalDraft;
    } else if (normVerdict === "rejected" && !editedText) {
      editedText = originalDraft;
    }

    if (!originalDraft && !editedText) {
      return {
        ok: false,
        status: 400,
        error: "Provide non-empty 'original_draft' and 'edited_text'.",
      };
    }
    if (!editedText) {
      return {
        ok: false,
        status: 400,
        error: "Provide non-empty 'edited_text' with the final text.",
      };
    }

    const finalOriginalDraft = originalDraft || editedText;
    const notesText = Array.isArray(notes)
      ? notes.map((n) => String(n).trim()).filter(Boolean).join("\n").slice(0, 8000)
      : String(notes || "").trim().slice(0, 8000);
    const editNoteText = String(edit_note || "").trim().slice(0, 1000);
    const requestId = request_id ? String(request_id).trim().slice(0, 128) : null;
    const normSource = String(source || "api").trim().toLowerCase();
    const safeSource = VALID_EDIT_SOURCES.has(normSource) ? normSource : "api";
    const generation = Number(voice.generation || 1);
    const editId = generateId("edt");
    const createdAt = new Date().toISOString();

    await env.DB.prepare(
      `INSERT INTO voice_edits
         (id, voice_id, user_id, generation, request_id, verdict, notes_text, original_draft, edited_text, edit_note, source, created_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
    )
      .bind(
        editId,
        voice.id,
        user.id,
        generation,
        requestId,
        normVerdict,
        notesText || null,
        finalOriginalDraft,
        editedText,
        editNoteText || null,
        safeSource,
        createdAt
      )
      .run();

    const pendingRow = await env.DB.prepare(
      `SELECT COUNT(*) AS cnt
       FROM voice_edits
       WHERE voice_id = ? AND consumed_in_generation IS NULL AND verdict != 'rejected'`
    )
      .bind(voice.id)
      .first();
    const pendingEditsCount = Number(pendingRow?.cnt || 0);

    return {
      ok: true,
      status: 201,
      edit: {
        id: editId,
        voice_id: voice.id,
        generation,
        request_id: requestId,
        verdict: normVerdict,
        notes_text: notesText || null,
        original_draft: finalOriginalDraft,
        edited_text: editedText,
        edit_note: editNoteText || null,
        source: safeSource,
        consumed_in_generation: null,
        created_at: createdAt,
      },
      voice_slug: voice.slug,
      generation,
      pending_edits_count: pendingEditsCount,
      recommended_retrain_threshold: RECOMMENDED_RETRAIN_THRESHOLD,
    };
  }

  async function listVoiceEdits(user, idOrSlug, { pendingOnly = false, limit = 50 } = {}) {
    const voice = await findVoiceForUser(user.id, idOrSlug);
    if (!voice) {
      return { ok: false, status: 404, error: "Voice not found" };
    }

    const safeLimit = Math.max(1, Math.min(200, Math.round(Number(limit) || 50)));
    const whereExtra = pendingOnly ? " AND consumed_in_generation IS NULL" : "";
    const { results } = await env.DB.prepare(
      `SELECT id, voice_id, generation, request_id, verdict, notes_text,
              original_draft, edited_text, edit_note, source, consumed_in_generation, created_at
       FROM voice_edits
       WHERE voice_id = ? AND user_id = ?${whereExtra}
       ORDER BY created_at DESC
       LIMIT ?`
    )
      .bind(voice.id, user.id, safeLimit)
      .all();

    return {
      ok: true,
      voice_id: voice.id,
      voice_slug: voice.slug,
      generation: Number(voice.generation || 1),
      pending_count: Number(voice.pending_edits_count || 0),
      total_count: Number(voice.total_edits_count || 0),
      recommended_retrain_threshold: RECOMMENDED_RETRAIN_THRESHOLD,
      edits: (results || []).map((r) => ({
        id: r.id,
        voice_id: r.voice_id,
        generation: Number(r.generation || 1),
        request_id: r.request_id || null,
        verdict: r.verdict,
        notes_text: r.notes_text || null,
        original_draft: r.original_draft,
        edited_text: r.edited_text,
        edit_note: r.edit_note || null,
        source: r.source,
        consumed_in_generation: r.consumed_in_generation != null ? Number(r.consumed_in_generation) : null,
        created_at: r.created_at,
      })),
    };
  }

  async function deleteVoiceEdit(user, idOrSlug, editId) {
    const voice = await findVoiceForUser(user.id, idOrSlug);
    if (!voice) {
      return { ok: false, status: 404, error: "Voice not found" };
    }

    const res = await env.DB.prepare(
      `DELETE FROM voice_edits WHERE id = ? AND voice_id = ? AND user_id = ?`
    )
      .bind(editId, voice.id, user.id)
      .run();

    if (!res?.meta?.changes) {
      return { ok: false, status: 404, error: "Voice edit not found" };
    }

    const pendingRow = await env.DB.prepare(
      `SELECT COUNT(*) AS cnt
       FROM voice_edits
       WHERE voice_id = ? AND consumed_in_generation IS NULL AND verdict != 'rejected'`
    )
      .bind(voice.id)
      .first();

    return {
      ok: true,
      deleted: true,
      id: editId,
      voice_slug: voice.slug,
      pending_edits_count: Number(pendingRow?.cnt || 0),
    };
  }

  async function retrainVoice(
    user,
    idOrSlug,
    { extra_samples = [], additional_samples = [], voice_description = undefined, create_checkout = false } = {}
  ) {
    const voice = await findVoiceForUser(user.id, idOrSlug);
    if (!voice) {
      return { ok: false, status: 404, error: "Voice not found" };
    }

    // Concurrency guard: prevent runaway GPU spend (max 2 active training jobs per user)
    const activeJobsRow = await env.DB.prepare(
      `SELECT COUNT(*) AS cnt FROM training_jobs
       WHERE user_id = ? AND status IN ('queued', 'cleaning', 'training')`
    )
      .bind(user.id)
      .first();
    if (Number(activeJobsRow?.cnt || 0) >= MAX_CONCURRENT_TRAIN_JOBS) {
      return {
        ok: false,
        status: 429,
        error: `You already have ${MAX_CONCURRENT_TRAIN_JOBS} voice training jobs running. Wait for one to finish before starting another.`,
      };
    }

    const rawExtraSamples = [
      ...parseRawSamplesInput(extra_samples ?? []),
      ...parseRawSamplesInput(additional_samples ?? []),
    ];
    if (rawExtraSamples.length > MAX_TRAIN_SAMPLES) {
      return {
        ok: false,
        status: 400,
        error: `Maximum ${MAX_TRAIN_SAMPLES} additional samples per retrain.`,
      };
    }
    const hasDescriptionUpdate =
      typeof voice_description === "string" && voice_description.trim().length > 0;
    const trimmedVoiceDescription = hasDescriptionUpdate
      ? voice_description.trim().slice(0, 1000)
      : null;

    const { results: editRows } = await env.DB.prepare(
      `SELECT id, verdict, edited_text, consumed_in_generation
       FROM voice_edits
       WHERE voice_id = ? AND user_id = ? AND verdict != 'rejected'
       ORDER BY created_at ASC`
    )
      .bind(voice.id, user.id)
      .all();

    const allEdits = editRows || [];
    const pendingEdits = allEdits.filter((e) => e.consumed_in_generation == null);

    if (pendingEdits.length === 0 && rawExtraSamples.length === 0 && !hasDescriptionUpdate) {
      return {
        ok: false,
        status: 400,
        error: `No pending edits, additional_samples, or updated voice_description found for '${voice.slug}'. Save at least 1 edit, pass additional_samples, or provide an updated voice_description before retraining.`,
      };
    }

    // 1. Read original samples JSONL from R2
    const originalRecords = [];
    if (voice.r2_samples_key) {
      const obj = await env.ADAPTERS.get(voice.r2_samples_key);
      if (obj) {
        const rawJsonl = await obj.text();
        for (const line of rawJsonl.split(/\r?\n/)) {
          const trimmed = line.trim();
          if (!trimmed) continue;
          try {
            const parsed = JSON.parse(trimmed);
            if (parsed && typeof parsed.text === "string" && parsed.text.trim()) {
              originalRecords.push({
                id: parsed.id || `${voice.id}_orig_${originalRecords.length + 1}`,
                context_type: parsed.context_type || voice.context_type || "general",
                words: Number(parsed.words || parsed.text.trim().split(/\s+/).length),
                text: parsed.text.trim(),
              });
            }
          } catch {
            // ignore malformed JSONL lines
          }
        }
      }
    }

    // 2. Include all non-rejected cloud edits (pending 'edited' items get 2x upsampling weight)
    const editRecords = [];
    let pendingEditsUsed = 0;
    let historicalEditsUsed = 0;
    for (const edit of allEdits) {
      const cleaned = cleanSingleSample(edit.edited_text, { minWords: 3 });
      const text = cleaned.ok ? cleaned.text : detoxDashesAndQuotes(String(edit.edited_text || "").trim());
      const words = text.split(/\s+/).filter(Boolean).length;
      if (!text || words < 3) continue;

      const isPending = edit.consumed_in_generation == null;
      const weight = isPending && edit.verdict === "edited" ? 2 : 1;
      if (isPending) pendingEditsUsed += 1;
      else historicalEditsUsed += 1;

      for (let w = 0; w < weight; w += 1) {
        editRecords.push({
          id: `${edit.id}${weight > 1 ? `_w${w + 1}` : ""}`,
          context_type: voice.context_type || "general",
          words,
          text,
        });
      }
    }

    // 3. Clean any optional additional_samples / extra_samples through Zero-Orphan Cleanroom
    const extraClean = rawExtraSamples.length > 0
      ? cleanroomPreprocess(rawExtraSamples)
      : { cleaned: [], keptCount: 0, droppedCount: 0, dropReasons: {} };
    const extraRecords = extraClean.cleaned.map((item, idx) => ({
      id: `${voice.id}_extra_${idx + 1}`,
      context_type: voice.context_type || "general",
      words: item.words,
      text: item.text,
    }));

    const mergedRecords = [...originalRecords, ...editRecords, ...extraRecords];
    if (mergedRecords.length < 5) {
      return {
        ok: false,
        status: 400,
        error: `Only ${mergedRecords.length} clean training samples available for retrain (minimum 5 required).`,
      };
    }

    // Persist updated voice_description on the voice before staging & dispatching to Daytona
    let voiceForDispatch = voice;
    if (hasDescriptionUpdate) {
      await env.DB.prepare(
        `UPDATE voices SET voice_description = ?, updated_at = datetime('now') WHERE id = ? AND user_id = ?`
      )
        .bind(trimmedVoiceDescription, voice.id, user.id)
        .run();
      voiceForDispatch = { ...voice, voice_description: trimmedVoiceDescription };
    }

    const currentGen = Number(voice.generation || 1);
    const nextGen = currentGen + 1;
    const genSamplesKey = `samples/${user.id}/${voice.id}/train_gen${nextGen}.jsonl`;
    const genAdapterKey = `adapters/${user.id}/${voice.id}/adapter_gen${nextGen}.tar.gz`;
    const jsonlPayload = mergedRecords.map((rec) => JSON.stringify(rec)).join("\n") + "\n";

    // Re-read fresh billing state from D1
    const freshUser = await env.DB.prepare(
      `SELECT id, email, stripe_customer_id, credit_balance_micros FROM users WHERE id = ? LIMIT 1`
    )
      .bind(user.id)
      .first();
    if (!freshUser) {
      return { ok: false, status: 404, error: "User record not found" };
    }

    // Stage merged Gen N+1 dataset in R2 (needed both for immediate training and Stripe checkout unlock)
    await env.ADAPTERS.put(genSamplesKey, jsonlPayload, {
      httpMetadata: { contentType: "application/x-ndjson" },
    });

    let paidVia = null;
    let costCents = 0;

    if (isUnlimitedUser(env, freshUser)) {
      paidVia = "unlimited";
      costCents = 0;
    }

    // Every voice includes 1 free Generation-2 polish retrain
    if (!paidVia && Number(voice.free_retrains_used || 0) === 0) {
      const freeClaim = await env.DB.prepare(
        `UPDATE voices
         SET free_retrains_used = 1, updated_at = datetime('now')
         WHERE id = ? AND user_id = ? AND COALESCE(free_retrains_used, 0) = 0`
      )
        .bind(voice.id, user.id)
        .run();
      if (freeClaim?.meta?.changes === 1) {
        paidVia = "free_retrain";
        costCents = 0;
      }
    }

    if (!paidVia && Number(freshUser.credit_balance_micros) >= pricing.extraVoicePriceMicros) {
      const debit = await env.DB.prepare(
        `UPDATE users
         SET credit_balance_micros = credit_balance_micros - ?
         WHERE id = ? AND credit_balance_micros >= ?`
      )
        .bind(pricing.extraVoicePriceMicros, user.id, pricing.extraVoicePriceMicros)
        .run();
      if (debit?.meta?.changes === 1) {
        paidVia = "credits";
        costCents = pricing.extraVoicePriceCents;
      }
    }

    if (!paidVia) {
      if (create_checkout && env.STRIPE_SECRET_KEY) {
        const checkout = await createCheckoutSession(env, {
          user: freshUser,
          kind: "extra_voice",
          voiceId: voice.id,
          voiceSlug: `${voice.slug} (Gen ${nextGen} retrain)`,
        });
        return {
          ok: false,
          status: 402,
          error: `Your 1 free polish retrain for '${voice.slug}' has been used. Retraining to Generation ${nextGen} costs $${(
            pricing.extraVoicePriceCents / 100
          ).toFixed(0)}. Complete checkout to start training while Gen ${currentGen} stays live.`,
          voice_id: voice.id,
          voice_slug: voice.slug,
          target_generation: nextGen,
          required_cents: pricing.extraVoicePriceCents,
          checkout_url: checkout.ok ? checkout.url : null,
        };
      }

      return {
        ok: false,
        status: 402,
        error: `Your 1 free polish retrain for '${voice.slug}' has been used. Retraining to Generation ${nextGen} costs $${(
          pricing.extraVoicePriceCents / 100
        ).toFixed(0)}. Add credits via /api/billing/checkout or pass create_checkout: true.`,
        voice_id: voice.id,
        voice_slug: voice.slug,
        target_generation: nextGen,
        required_cents: pricing.extraVoicePriceCents,
        credit_balance_micros: Number(freshUser.credit_balance_micros || 0),
      };
    }

    const keepVoiceLive = voice.status === "ready" && Boolean(voice.r2_adapter_key);
    const { jobId, dispatch } = await queueAndDispatchTraining({
      user,
      voice: voiceForDispatch,
      paidVia,
      costCents,
      samplesR2Key: genSamplesKey,
      targetAdapterKey: genAdapterKey,
      keepVoiceLive,
    });
    const updatedVoice = await findVoiceForUser(user.id, voice.id);

    return {
      ok: true,
      status: 202,
      voice: formatVoiceRow(updatedVoice),
      job_id: jobId,
      generation: currentGen,
      target_generation: nextGen,
      zero_downtime: keepVoiceLive,
      is_free_retrain: paidVia === "free_retrain",
      provider: "daytona",
      provider_job_id: dispatch.providerJobId || null,
      paid_via: paidVia,
      cost_cents: costCents,
      gpu_dispatched: Boolean(dispatch.dispatched),
      dataset_summary: {
        original_samples: originalRecords.length,
        pending_edits_used: pendingEditsUsed,
        historical_edits_used: historicalEditsUsed,
        extra_samples_kept: extraClean.keptCount,
        total_training_records: mergedRecords.length,
      },
      ...(dispatch.configured ? {} : { note: "Retrain queued; DAYTONA_API_KEY not configured yet." }),
    };
  }

  async function draftInVoice(
    auth,
    {
      model,
      source_text = "",
      draft = "",
      text = "",
      notes = null,
      context = "",
      glossary = null,
      format = "auto",
      messages = null,
      mode = "auto",
      max_tokens = 512,
      temperature = 0.84,
      target_words = null,
      max_chars = null,
    }
  ) {
    const modelId = String(model || "").trim();
    if (!modelId) {
      return { ok: false, status: 400, error: "Missing 'model' (voice slug or ID)." };
    }

    const voice = await findVoiceForUser(auth.user.id, modelId);
    if (!voice) {
      return { ok: false, status: 404, error: `Voice '${modelId}' not found in your workspace.` };
    }
    if (voice.status !== "ready") {
      return {
        ok: false,
        status: 409,
        error: `Voice '${voice.slug}' is currently '${voice.status}' and not ready for drafting yet.`,
      };
    }

    // Real balance guard: block drafting at $0.00 and return clickable $20 top-up link
    const balRow = await env.DB.prepare(
      `SELECT id, email, stripe_customer_id, credit_balance_micros, created_at FROM users WHERE id = ? LIMIT 1`
    )
      .bind(auth.user.id)
      .first();
    const unlimited = isUnlimitedUser(env, balRow || auth.user);
    const balanceMicros = Number(balRow?.credit_balance_micros || 0);
    if (!unlimited && balanceMicros <= 0) {
      let checkoutUrl = null;
      if (env.STRIPE_SECRET_KEY && balRow) {
        const ck = await createCheckoutSession(env, {
          user: balRow,
          kind: "credits",
          amountCents: 2000,
        });
        if (ck.ok) checkoutUrl = ck.url;
      }
      return {
        ok: false,
        status: 402,
        error: "Your API credit balance is $0.00. Top up credits in Billing to continue drafting.",
        credit_balance_micros: 0,
        checkout_url: checkoutUrl,
      };
    }

    const resolvedSourceText = String(source_text || draft || text || "").trim();
    const normalizedNotes = Array.isArray(notes)
      ? notes.map((n) => String(n).trim()).filter(Boolean)
      : typeof notes === "string" && notes.trim()
        ? notes
            .split(/\n+/)
            .map((n) => n.replace(/^[-*•]\s*/, "").trim())
            .filter(Boolean)
        : [];

    const contextText = String(context || "");
    const cleanGlossary = normalizeGlossaryInput(glossary);
    const glossaryText = cleanGlossary
      ? typeof cleanGlossary === "string"
        ? cleanGlossary
        : JSON.stringify(cleanGlossary)
      : "";
    const messagesText = Array.isArray(messages)
      ? messages
          .map((m) => (typeof m?.content === "string" ? m.content : JSON.stringify(m?.content || "")))
          .join("\n")
      : "";

    const combinedInput = [resolvedSourceText, normalizedNotes.join("\n"), contextText, glossaryText, messagesText]
      .filter(Boolean)
      .join("\n\n");

    if (!combinedInput.trim()) {
      return { ok: false, status: 400, error: "Provide 'source_text' (or 'notes' / 'messages') to draft." };
    }

    const estimatedInputTokens = estimateTokens(combinedInput);
    if (estimatedInputTokens > pricing.maxContextTokens) {
      return {
        ok: false,
        status: 400,
        error: `Input exceeds maximum context window of ${pricing.maxContextTokens} tokens (estimated ${estimatedInputTokens} tokens).`,
        max_context_tokens: pricing.maxContextTokens,
        estimated_input_tokens: estimatedInputTokens,
      };
    }

    const clampedMaxTokens = Math.max(16, Math.min(4096, Number(max_tokens) || 512));
    const rawMode = String(mode || "auto").trim().toLowerCase();
    const resolvedMode = VALID_DRAFT_MODES.has(rawMode) ? rawMode : "auto";
    const resolvedTemp =
      temperature !== undefined && temperature !== null && temperature !== "" && Number.isFinite(Number(temperature))
        ? Math.max(0.05, Math.min(2.0, Number(temperature)))
        : 0.84;
    const resolvedFormat = String(format || "auto").trim().toLowerCase().slice(0, 40) || "auto";

    const factsString =
      normalizedNotes.length > 0
        ? normalizedNotes.map((n) => (n.startsWith("-") ? n : `- ${n}`)).join("\n")
        : resolvedSourceText || messagesText;

    // Matches prosode-gpu/daytona_infer_server.py InferRequest schema (innate structure + glossary)
    const inferPayload = {
      voice_id: voice.id,
      adapter_key: voice.r2_adapter_key || null,
      ...(resolvedSourceText ? { source_text: resolvedSourceText } : {}),
      facts: factsString,
      voice_description: describeVoice(voice),
      format: resolvedFormat,
      voice_context_type: voice.context_type || "post",
      ...(target_words && Number(target_words) >= 3 ? { target_words: Math.min(2000, Math.round(Number(target_words))) } : {}),
      ...(max_chars && Number(max_chars) >= 20 ? { max_chars: Math.min(20000, Math.round(Number(max_chars))) } : {}),
      context: contextText || null,
      ...(cleanGlossary ? { glossary: cleanGlossary } : {}),
      mode: resolvedMode,
      num_candidates: 6,
      max_tokens: clampedMaxTokens,
      temperature: resolvedTemp,
    };
    const inferRes = await callInferenceEngine(env, inferPayload);

    if (!inferRes.ok) {
      if (inferRes.warming) {
        return {
          ok: false,
          status: 503,
          warming: true,
          retry_after_sec: 15,
          error:
            "Prosode's inference engine is starting up from cold start (typically 60-150s when cold; ~2-5s once warm). Poll/retry every 15 seconds.",
        };
      }
      return {
        ok: false,
        status: inferRes.status || 502,
        error: String(inferRes.error || "Inference request failed.").replace(/\bdaytona\b/gi, "inference"),
      };
    }

    const inputTokens = inferRes.inputTokens > 0 ? inferRes.inputTokens : estimatedInputTokens;
    const outputTokens = inferRes.outputTokens > 0 ? inferRes.outputTokens : estimateTokens(inferRes.text);
    const costMicros = unlimited ? 0 : calculateCostMicros(inputTokens, outputTokens, env, balRow || auth.user);
    const usageId = generateId("usg");

    await env.DB.batch([
      env.DB.prepare(
        `INSERT INTO usage_events
           (id, user_id, voice_id, api_key_id, input_tokens, output_tokens, cost_micros, latency_ms)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
      ).bind(
        usageId,
        auth.user.id,
        voice.id,
        auth.apiKey?.id || null,
        inputTokens,
        outputTokens,
        costMicros,
        Math.round(inferRes.latencyMs || 0)
      ),
      env.DB.prepare(
        `UPDATE users
         SET credit_balance_micros = MAX(0, credit_balance_micros - ?)
         WHERE id = ?`
      ).bind(costMicros, auth.user.id),
    ]);

    const mergedFaithfulness = inferRes.faithfulness
      ? {
          ...inferRes.faithfulness,
          ...(Array.isArray(inferRes.raw?.faithfulness?.issues)
            ? { issues: inferRes.raw.faithfulness.issues }
            : {}),
          ...(Array.isArray(inferRes.raw?.faithfulness?.unsupported_sentences) &&
          inferRes.raw.faithfulness.unsupported_sentences.length
            ? { unsupported_sentences: inferRes.raw.faithfulness.unsupported_sentences }
            : {}),
        }
      : null;

    return {
      ok: true,
      id: usageId,
      model: voice.slug,
      voice_id: voice.id,
      generation: Number(voice.generation || 1),
      draft: inferRes.text,
      ...(inferRes.inferredFormat ? { inferred_format: inferRes.inferredFormat } : {}),
      ...(mergedFaithfulness ? { faithfulness: mergedFaithfulness } : {}),
      usage: {
        input_tokens: inputTokens,
        output_tokens: outputTokens,
        total_tokens: inputTokens + outputTokens,
        cost_micros: costMicros,
        cost_usd: microsToUsdString(costMicros),
        latency_ms: Math.round(inferRes.latencyMs || 0),
      },
    };
  }

  function applyEdgeAtomicReplacements(draftText, replacements) {
    let updated = String(draftText || "");
    const applied = [];
    const unmatched = [];

    for (const item of (replacements || []).slice(0, MAX_ATOMIC_REPLACEMENTS)) {
      if (!item || typeof item !== "object") continue;
      const findStr = String(item.find ?? item.old ?? "").slice(0, MAX_REPLACEMENT_FIND_CHARS);
      const repRaw = String(item.replace ?? item.new ?? "").slice(0, MAX_REPLACEMENT_FIND_CHARS);
      if (!findStr) continue;
      const repClean = detoxDashesAndQuotes(repRaw);
      const maxCount = Number.isFinite(Number(item.count)) ? Math.max(0, Math.floor(Number(item.count))) : 1;

      if (updated.includes(findStr)) {
        let count = 0;
        if (maxCount === 0) {
          const parts = updated.split(findStr);
          count = parts.length - 1;
          updated = parts.join(repClean);
        } else {
          for (let i = 0; i < maxCount && updated.includes(findStr); i++) {
            updated = updated.replace(findStr, repClean);
            count += 1;
          }
        }
        applied.push({ find: findStr, replace: repClean, count, match: "exact" });
        continue;
      }

      const trimmedFind = findStr.trim();
      if (!trimmedFind) {
        unmatched.push(findStr);
        continue;
      }

      const escaped = trimmedFind.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/\s+/g, "\\s+");
      const re = new RegExp(escaped, maxCount === 0 ? "g" : "");
      if (re.test(updated)) {
        let count = 0;
        updated = updated.replace(new RegExp(escaped, maxCount === 0 ? "g" : ""), () => {
          count += 1;
          return repClean;
        });
        applied.push({ find: findStr, replace: repClean, count, match: "whitespace" });
      } else {
        unmatched.push(findStr);
      }
    }

    return { text: updated, applied, unmatched };
  }

  async function reviseInVoice(
    auth,
    {
      model,
      draft = "",
      mode = "",
      source_text = "",
      replacements = null,
      target_span = "",
      paragraph_index = null,
      replacement_facts = "",
      feedback = "",
      fix_facts = "",
      context = "",
      glossary = null,
      format = "auto",
      target_words = null,
      max_chars = null,
      max_tokens = 512,
      temperature = 0.84,
    }
  ) {
    const modelId = String(model || "").trim();
    if (!modelId) {
      return { ok: false, status: 400, error: "Missing 'model' (voice slug or ID)." };
    }
    const cleanDraft = String(draft || "").trim();
    if (!cleanDraft) {
      return { ok: false, status: 400, error: "Provide a non-empty 'draft' to revise." };
    }
    if (cleanDraft.length > MAX_ATOMIC_DRAFT_CHARS) {
      return { ok: false, status: 400, error: `Draft exceeds maximum length of ${MAX_ATOMIC_DRAFT_CHARS} characters.` };
    }

    const reqMode = String(mode || "").trim().toLowerCase();
    if (reqMode && !["auto", "atomic", "reroll_span", "reroll_full"].includes(reqMode)) {
      return {
        ok: false,
        status: 400,
        error: "Invalid 'mode'. Use 'atomic', 'reroll_span', or 'reroll_full'.",
      };
    }

    const repList = Array.isArray(replacements) ? replacements : [];
    if (repList.length > MAX_ATOMIC_REPLACEMENTS) {
      return {
        ok: false,
        status: 400,
        error: `Too many replacements (maximum ${MAX_ATOMIC_REPLACEMENTS} per call).`,
      };
    }

    let parsedParagraphIndex = null;
    if (paragraph_index !== null && paragraph_index !== undefined && String(paragraph_index).trim() !== "") {
      const n = Number(paragraph_index);
      if (!Number.isInteger(n) || n < -1000 || n > 1000) {
        return {
          ok: false,
          status: 400,
          error: "Invalid 'paragraph_index'. Provide an integer index (0-based, or negative from the end).",
        };
      }
      parsedParagraphIndex = n;
    }

    const cleanGlossary = normalizeGlossaryInput(glossary);
    const effectiveFacts = String(replacement_facts || fix_facts || "").trim();
    const hasReps = repList.length > 0;
    const hasSpan = Boolean(String(target_span || "").trim() || parsedParagraphIndex !== null);
    const hasFacts = Boolean(effectiveFacts);
    const hasFeedback = Boolean(String(feedback || "").trim());
    const hasGlossary = Boolean(cleanGlossary);

    if (reqMode === "atomic" && !hasReps) {
      return { ok: false, status: 400, error: "mode='atomic' requires non-empty 'replacements'." };
    }
    if (reqMode === "reroll_span" && !hasSpan) {
      return { ok: false, status: 400, error: "mode='reroll_span' requires 'target_span' or 'paragraph_index'." };
    }
    if (!hasReps && !hasSpan && !hasFacts && !hasFeedback && !hasGlossary && reqMode !== "reroll_full") {
      return {
        ok: false,
        status: 400,
        error:
          "Provide 'replacements' (atomic patch), 'replacement_facts'/'fix_facts' + 'target_span'/'paragraph_index' (span re-roll), or mode='reroll_full'.",
      };
    }

    const voice = await findVoiceForUser(auth.user.id, modelId);
    if (!voice) {
      return { ok: false, status: 404, error: `Voice '${modelId}' not found in your workspace.` };
    }
    if (voice.status !== "ready") {
      return {
        ok: false,
        status: 409,
        error: `Voice '${voice.slug}' is currently '${voice.status}' and not ready yet.`,
      };
    }

    // Pure atomic mode: execute instantly at the Cloudflare edge (<2ms, $0 GPU wake, $0 credits)
    if (reqMode === "atomic" || (hasReps && !hasSpan && !hasFacts && !hasFeedback && reqMode !== "reroll_full")) {
      const t0 = Date.now();
      const patched = applyEdgeAtomicReplacements(cleanDraft, repList);
      return {
        ok: true,
        id: generateId("rev"),
        model: voice.slug,
        voice_id: voice.id,
        generation: Number(voice.generation || 1),
        revise_mode: "atomic",
        draft: patched.text,
        applied_replacements: patched.applied,
        unmatched_replacements: patched.unmatched,
        usage: {
          input_tokens: 0,
          output_tokens: 0,
          total_tokens: 0,
          cost_micros: 0,
          cost_usd: "0.0000",
          latency_ms: Math.max(1, Date.now() - t0),
        },
      };
    }

    // Context window token cap for GPU revisions
    const glossaryText = cleanGlossary
      ? typeof cleanGlossary === "string"
        ? cleanGlossary
        : JSON.stringify(cleanGlossary)
      : "";
    const combinedReviseInput = [
      cleanDraft,
      String(source_text || ""),
      String(target_span || ""),
      effectiveFacts,
      String(context || ""),
      glossaryText,
    ]
      .filter(Boolean)
      .join("\n\n");
    const estimatedInputTokens = estimateTokens(combinedReviseInput);
    if (estimatedInputTokens > pricing.maxContextTokens) {
      return {
        ok: false,
        status: 400,
        error: `Revision input exceeds maximum context window of ${pricing.maxContextTokens} tokens (estimated ${estimatedInputTokens} tokens).`,
        max_context_tokens: pricing.maxContextTokens,
        estimated_input_tokens: estimatedInputTokens,
      };
    }

    // GPU voice-LoRA span or full re-roll: enforce balance guard first
    const balRow = await env.DB.prepare(
      `SELECT id, email, stripe_customer_id, credit_balance_micros, created_at FROM users WHERE id = ? LIMIT 1`
    )
      .bind(auth.user.id)
      .first();
    const unlimited = isUnlimitedUser(env, balRow || auth.user);
    const balanceMicros = Number(balRow?.credit_balance_micros || 0);
    if (!unlimited && balanceMicros <= 0) {
      let checkoutUrl = null;
      if (env.STRIPE_SECRET_KEY && balRow) {
        const ck = await createCheckoutSession(env, {
          user: balRow,
          kind: "credits",
          amountCents: 2000,
        });
        if (ck.ok) checkoutUrl = ck.url;
      }
      return {
        ok: false,
        status: 402,
        error: "Your API credit balance is $0.00. Top up credits in Billing to continue revising.",
        credit_balance_micros: 0,
        checkout_url: checkoutUrl,
      };
    }

    const clampedMaxTokens = Math.max(16, Math.min(4096, Number(max_tokens) || 512));
    const resolvedTemp =
      temperature !== undefined && temperature !== null && temperature !== "" && Number.isFinite(Number(temperature))
        ? Math.max(0.05, Math.min(2.0, Number(temperature)))
        : 0.84;

    const revisePayload = {
      voice_id: voice.id,
      adapter_key: voice.r2_adapter_key || null,
      draft: cleanDraft,
      ...(reqMode && reqMode !== "auto" ? { mode: reqMode } : {}),
      ...(source_text ? { source_text: String(source_text) } : {}),
      ...(hasReps ? { replacements: repList } : {}),
      ...(String(target_span || "").trim() ? { target_span: String(target_span).trim() } : {}),
      ...(parsedParagraphIndex !== null ? { paragraph_index: parsedParagraphIndex } : {}),
      ...(effectiveFacts ? { replacement_facts: effectiveFacts, fix_facts: effectiveFacts } : {}),
      ...(String(feedback || "").trim() ? { feedback: String(feedback).trim() } : {}),
      voice_description: describeVoice(voice),
      format: String(format || "auto").trim().toLowerCase().slice(0, 40) || "auto",
      voice_context_type: voice.context_type || "post",
      ...(target_words && Number(target_words) >= 3 ? { target_words: Math.min(2000, Math.round(Number(target_words))) } : {}),
      ...(max_chars && Number(max_chars) >= 20 ? { max_chars: Math.min(20000, Math.round(Number(max_chars))) } : {}),
      context: String(context || "") || null,
      ...(cleanGlossary ? { glossary: cleanGlossary } : {}),
      num_candidates: 6,
      max_tokens: clampedMaxTokens,
      temperature: resolvedTemp,
    };

    const revRes = await callReviseEngine(env, revisePayload);
    if (!revRes.ok) {
      if (revRes.warming) {
        return {
          ok: false,
          status: 503,
          warming: true,
          retry_after_sec: 15,
          error:
            "Prosode's inference engine is starting up from cold start (typically 60-150s when cold; ~2-5s once warm). Poll/retry every 15 seconds.",
        };
      }
      return {
        ok: false,
        status: revRes.status || 502,
        error: String(revRes.error || "Revision request failed.").replace(/\bdaytona\b/gi, "inference"),
      };
    }

    const inputTokens = revRes.inputTokens > 0 ? revRes.inputTokens : estimateTokens(cleanDraft);
    const outputTokens = revRes.outputTokens > 0 ? revRes.outputTokens : estimateTokens(revRes.revisedSpan || revRes.text);
    const costMicros = unlimited ? 0 : calculateCostMicros(inputTokens, outputTokens, env, balRow || auth.user);
    const usageId = generateId("rev");

    await env.DB.batch([
      env.DB.prepare(
        `INSERT INTO usage_events
           (id, user_id, voice_id, api_key_id, input_tokens, output_tokens, cost_micros, latency_ms)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
      ).bind(
        usageId,
        auth.user.id,
        voice.id,
        auth.apiKey?.id || null,
        inputTokens,
        outputTokens,
        costMicros,
        Math.round(revRes.latencyMs || 0)
      ),
      env.DB.prepare(
        `UPDATE users
         SET credit_balance_micros = MAX(0, credit_balance_micros - ?)
         WHERE id = ?`
      ).bind(costMicros, auth.user.id),
    ]);

    const mergedFaithfulness = revRes.faithfulness
      ? {
          ...revRes.faithfulness,
          ...(Array.isArray(revRes.raw?.faithfulness?.issues)
            ? { issues: revRes.raw.faithfulness.issues }
            : {}),
          ...(Array.isArray(revRes.raw?.faithfulness?.unsupported_sentences) &&
          revRes.raw.faithfulness.unsupported_sentences.length
            ? { unsupported_sentences: revRes.raw.faithfulness.unsupported_sentences }
            : {}),
        }
      : null;

    return {
      ok: true,
      id: usageId,
      model: voice.slug,
      voice_id: voice.id,
      generation: Number(voice.generation || 1),
      revise_mode: revRes.reviseMode || (reqMode === "reroll_full" ? "reroll_full" : hasSpan ? "reroll_span" : "reroll_full"),
      draft: revRes.text,
      ...(revRes.originalSpan ? { original_span: revRes.originalSpan } : {}),
      ...(revRes.revisedSpan ? { revised_span: revRes.revisedSpan } : {}),
      ...(revRes.appliedReplacements ? { applied_replacements: revRes.appliedReplacements } : {}),
      ...(revRes.inferredFormat ? { inferred_format: revRes.inferredFormat } : {}),
      ...(mergedFaithfulness ? { faithfulness: mergedFaithfulness } : {}),
      usage: {
        input_tokens: inputTokens,
        output_tokens: outputTokens,
        total_tokens: inputTokens + outputTokens,
        cost_micros: costMicros,
        cost_usd: microsToUsdString(costMicros),
        latency_ms: Math.round(revRes.latencyMs || 0),
      },
    };
  }

  async function getAccountStatus(user) {
    const freshUser = await env.DB.prepare(
      `SELECT id, email, free_voice_used, credit_balance_micros, created_at
       FROM users WHERE id = ? LIMIT 1`
    )
      .bind(user.id)
      .first();
    const counts = await env.DB.prepare(
      `SELECT COUNT(*) AS total,
              SUM(CASE WHEN status = 'ready' THEN 1 ELSE 0 END) AS ready
       FROM voices WHERE user_id = ? AND status != 'deleted'`
    )
      .bind(user.id)
      .first();

    const unlimited = isUnlimitedUser(env, freshUser || user);
    const userPricing = getPricingConfig(env, freshUser || user);
    const freeUsed = unlimited ? false : Number(freshUser?.free_voice_used || 0) === 1;
    const balanceMicros = Number(freshUser?.credit_balance_micros || 0);
    return {
      ok: true,
      email: freshUser?.email || user.email || null,
      unlimited,
      free_voice_available: unlimited || !freeUsed,
      credit_balance_usd: Number((balanceMicros / 1_000_000).toFixed(4)),
      voices_total: Number(counts?.total || 0),
      voices_ready: Number(counts?.ready || 0),
      pricing: {
        tier: userPricing.pricingTier,
        legacy_grandfathered: userPricing.legacyPricing,
        first_voice_usd: 0,
        first_retrain_per_voice_usd: 0,
        extra_voice_usd: userPricing.extraVoicePriceCents / 100,
        extra_retrain_usd: userPricing.extraVoicePriceCents / 100,
        input_per_1m_usd: userPricing.inputPricePerMCents / 100,
        output_per_1m_usd: userPricing.outputPricePerMCents / 100,
        max_context_tokens: userPricing.maxContextTokens,
      },
      billing_url: `${userPricing.publicBaseUrl}/app`,
    };
  }

  function previewCleanroom(samplesInput) {
    const rawSamples = parseRawSamplesInput(samplesInput ?? []);
    if (rawSamples.length === 0) {
      return { ok: false, error: "Provide at least one writing sample in 'samples'." };
    }
    const result = cleanroomPreprocess(rawSamples);
    return {
      ok: true,
      input_count: result.inputCount,
      kept_count: result.keptCount,
      dropped_count: result.droppedCount,
      drop_reasons: result.dropReasons,
      ready_for_training: result.keptCount >= 5,
      recommended_minimum: 20,
      sample_previews: result.cleaned.slice(0, 5).map((s) => ({
        words: s.words,
        preview: s.text.slice(0, 180),
      })),
    };
  }

  return {
    getAccountStatus,
    previewCleanroom,
    listVoices,
    getVoice,
    createVoice,
    updateVoice,
    deleteVoice,
    unlockPaidVoice,
    saveVoiceEdit,
    listVoiceEdits,
    deleteVoiceEdit,
    retrainVoice,
    draftInVoice,
    reviseInVoice,
  };
}

function buildLlmsTxt(baseUrl) {
  return [
    "# Prosode",
    "",
    "> Train 1-to-1 Faithful Voice Translator models on your writing. Connect coding agents with zero-key Browser OAuth 2.1 over Streamable HTTP MCP, or call the OpenAI-compatible HTTP API with a Bearer API key.",
    "",
    "## Pure Voice Prose Renderer + Pre-Delivery Editorial QA Workflow",
    "- Treat Prosode as a **pure voice prose renderer**: you (the frontier agent) own 100% of the thinking, research, and fact selection. Prefer passing crisp factual bullets via `notes` (or bulleted `source_text`) with every exact fact, number, dollar figure, date, name, URL, and `@handle` so the voice LoRA owns the rhythm; pass full `source_text` when translating an existing draft 1-to-1.",
    "- Pass `notes` / `source_text` to `draft_in_voice` (MCP) or `POST /v1/draft` (or `POST /v1/chat/completions`), plus optional `glossary` terms (exact spelling & faithfulness whitelisting), optional `format` (`'auto'` default), and optional `target_words`/`max_chars`. During cold startup (`warming: true`), poll/retry every 15s (up to 150s when cold; ~2-5s once warm).",
    "- **Always inspect before presenting to the user** (check `faithfulness.issues` and `unsupported_sentences`, never blindly trust `zero_hallucination: true`):",
    "  - **1-4 word surgical fixes or deletions (encouraged):** Immediately denoise tiny glitches (redundant lead-ins, pronoun swaps, typos, polarity slips like `'almost ready' -> 'ready'`, or deleting invented filler like `'open source'`) in flight with `revise_in_voice(mode='atomic', replacements=[{find, replace}])` (`1ms`, `$0`, leaves >97% pure base-LoRA tokens intact and detector-safe).",
    "  - **Whole-sentence or paragraph rewrites:** Never author new full sentences with your frontier LLM; once warm (~2s), call `revise_in_voice(mode='reroll_span', target_span|paragraph_index, replacement_facts='ONLY positive facts')` (or `mode='reroll_full'` for multi-paragraph fact edits).",
    "",
    "## Connect via MCP (Zero-Key Browser OAuth 2.1, Primary Flow)",
    `- Endpoint: ${baseUrl}/v1/mcp`,
    `- Protocol: MCP Streamable HTTP (${LATEST_MCP_VERSION})`,
    `- Auth: Standard MCP Browser OAuth 2.1 + PKCE (S256) with RFC 9728 / RFC 8414 / RFC 7591 discovery (no manual API key needed for Claude Code, Codex, or Cursor). Bearer API keys (\`prs_live_...\`) also remain supported for curl, OpenAI SDK, CI, and n8n.`,
    `- Protected Resource Metadata: ${baseUrl}/.well-known/oauth-protected-resource`,
    `- Authorization Server Metadata: ${baseUrl}/.well-known/oauth-authorization-server`,
    `- Server Card: ${baseUrl}/.well-known/mcp/server-card.json`,
    `- Agent Skill: ${baseUrl}/SKILL.md`,
    "",
    "### Quick CLI Install (Zero-Key OAuth 2.1)",
    "```bash",
    `# Claude Code (opens browser sign-in automatically)`,
    `claude mcp add --transport http prosode ${baseUrl}/v1/mcp`,
    "",
    `# Codex CLI (opens browser sign-in automatically)`,
    `codex mcp add prosode --url ${baseUrl}/v1/mcp`,
    "```",
    "",
    "### Cursor / MCP JSON (Zero-Key OAuth 2.1)",
    "```json",
    "{",
    '  "mcpServers": {',
    '    "prosode": {',
    '      "type": "http",',
    `      "url": "${baseUrl}/v1/mcp"`,
    "    }",
    "  }",
    "}",
    "```",
    "",
    "### Headless / CI / curl Auth (Bearer API Key)",
    `- Create a \`prs_live_...\` key at ${baseUrl}/app and send \`Authorization: Bearer $PROSODE_API_KEY\`.`,
    "",
    "### MCP Tools",
    ...MCP_TOOLS.map((t) => `- \`${t.name}\`: ${t.description}`),
    "",
    "### MCP Prompts",
    ...MCP_PROMPTS.map((p) => `- \`${p.name}\`: ${p.description}`),
    "",
    "## Direct HTTP / OpenAI-Compatible API",
    `- Draft / Translate endpoint: POST ${baseUrl}/v1/draft (accepts \`source_text\`, optional \`glossary\`, \`format\` ['auto' default], \`target_words\`, \`max_chars\`, or \`notes\`; returns \`draft\`, \`inferred_format\`, \`faithfulness\`, and \`usage\`)`,
    `- Targeted Revision endpoint: POST ${baseUrl}/v1/revise (accepts \`draft\` + \`mode\` ['atomic' | 'reroll_span' | 'reroll_full'], \`replacements\` for instant $0 edge atomic patches, OR \`target_span\`/\`paragraph_index\` + positive \`replacement_facts\` + \`glossary\` for pre-RLHF voice-LoRA span re-rolls)`,
    `- OpenAI Chat Completions: POST ${baseUrl}/v1/chat/completions (automatically translates prose user messages 1-to-1, or bulleted messages as notes; supports optional \`glossary\` and \`format\`)`,
    `- Voices API: GET/POST ${baseUrl}/v1/voices, GET/PATCH/DELETE ${baseUrl}/v1/voices/:id`,
    `- Cloud Edits API: POST/GET ${baseUrl}/v1/voices/:id/edits, DELETE ${baseUrl}/v1/voices/:id/edits/:editId`,
    `- Retrain API: POST ${baseUrl}/v1/voices/:id/retrain (merges original corpus, upsampled cloud edits, optional additional_samples, and updated voice_description with zero downtime)`,
    "",
    "## Pricing",
    "- First custom voice fine-tune: Free",
    "- Generation-2 polish retrain: 1 free per voice (included with every voice)",
    "- Each additional voice or Generation 3+ retrain: $10 flat (~3 min training, zero downtime during retrain)",
    "- Drafting usage: $1.20 / 1M input tokens, $4.50 / 1M output tokens",
    "- Max context window: 32k tokens",
    "- Weight export for self-hosting: Talk to us",
    "",
    "## Guides, Benchmarks & Interactive Tools",
    `- Empirical Voice & Detector Benchmarks: ${baseUrl}/benchmarks (Raw JSON: ${baseUrl}/benchmarks/data.json)`,
    `- Free AI Slop & RLHF Stiffness Checker: ${baseUrl}/tools/slop-checker`,
    `- Prompt Bloat vs. Voice Fine-Tuning Cost Calculator: ${baseUrl}/tools/prompt-vs-finetune-calculator`,
    `- Documentation: ${baseUrl}/docs`,
    `- Blog Index: ${baseUrl}/blog`,
    `- RSS Feed: ${baseUrl}/blog/rss.xml`,
    `- Complete Documentation & Full Articles: ${baseUrl}/llms-full.txt`,
    ...BLOG_POSTS.map((p) => `- [${p.title}](${baseUrl}/blog/${p.slug}): ${p.description}`),
  ].join("\n");
}

function buildSkillMarkdown(baseUrl) {
  return [
    "---",
    "name: prosode-voice",
    "description: Train private channel-specific voice models on a writer's past text (~3 min) or clone an admired public website's editorial style. Translate complete factual source_text 1-to-1 into that voice with K=6 anchor-recall, zero-hallucination, glossary support, innate format inference, and targeted revise_in_voice (atomic edge patches or span voice-LoRA re-rolls) via Prosode MCP (zero-key Browser OAuth 2.1) or HTTP API, save user edits to the cloud, and run 1 free Generation-2 polish retrain per voice (Gen 3+ $10 flat) with zero downtime.",
    "---",
    "",
    buildGuideMarkdown(),
    "",
    buildCollectionPlaybookMarkdown(),
    "",
    "## Setup (Zero-Key Browser OAuth 2.1 MCP)",
    `- MCP URL: \`${baseUrl}/v1/mcp\``,
    `- Claude Code: \`claude mcp add --transport http prosode ${baseUrl}/v1/mcp\``,
    `- Codex CLI: \`codex mcp add prosode --url ${baseUrl}/v1/mcp\``,
    `- Cursor JSON: \`{"mcpServers":{"prosode":{"type":"http","url":"${baseUrl}/v1/mcp"}}}\` (no Authorization header needed; your client completes OAuth 2.1 PKCE in the browser)`,
    `- OAuth Resource Metadata: \`${baseUrl}/.well-known/oauth-protected-resource\``,
    `- Server Card: \`${baseUrl}/.well-known/mcp/server-card.json\``,
    `- Headless / CI / curl Bearer API keys: create at \`${baseUrl}/app\` and pass \`Authorization: Bearer <PROSODE_API_KEY>\``,
  ].join("\n");
}

function buildServerCard(baseUrl) {
  return {
    name: "prosode",
    title: "Prosode Voice Models",
    description:
      "Fine-tuned private voice models trained on your writing in ~3 minutes. Create voices, run 1 free Generation-2 polish retrain per voice, and draft text in any channel voice over MCP.",
    version: "2.1.0",
    homepage: baseUrl,
    documentation: `${baseUrl}/llms.txt`,
    skill: `${baseUrl}/SKILL.md`,
    protocolVersion: LATEST_MCP_VERSION,
    transport: {
      type: "streamable-http",
      endpoint: `${baseUrl}/v1/mcp`,
    },
    authentication: {
      type: "oauth2",
      flow: "authorization_code",
      pkce: "S256",
      resourceMetadataUrl: `${baseUrl}/.well-known/oauth-protected-resource`,
      authorizationServerMetadataUrl: `${baseUrl}/.well-known/oauth-authorization-server`,
      registrationEndpoint: `${baseUrl}/oauth/register`,
      scopes: ["mcp:tools", "voices:read", "voices:write", "draft:write", "offline_access"],
      fallback: {
        type: "bearer",
        header: "Authorization",
        prefix: "Bearer ",
        tokenUrl: `${baseUrl}/app`,
        envVar: "PROSODE_API_KEY",
      },
    },
    capabilities: {
      tools: MCP_TOOLS.map((t) => ({ name: t.name, title: t.title, annotations: t.annotations })),
      prompts: MCP_PROMPTS.map((p) => p.name),
      resources: MCP_RESOURCES.map((r) => r.uri),
    },
  };
}

function buildAgentCard(baseUrl) {
  return {
    name: "Prosode",
    description:
      "Private fine-tuned writing voice models trained on 20 to 200 real emails, posts, or articles in ~3 minutes on pure pre-RLHF Qwen3.5-9B-Base weights. Translate complete factual drafts 1-to-1 into your authentic voice with K=4 anchor-recall, zero-hallucination, and anti-copy safeguards.",
    url: `${baseUrl}/v1/mcp`,
    version: "2.1.0",
    protocolVersion: "0.3.0",
    provider: {
      organization: "Prosode",
      url: baseUrl,
      contactEmail: "hello@prosode.dev",
    },
    documentationUrl: `${baseUrl}/llms.txt`,
    capabilities: {
      streaming: true,
      pushNotifications: false,
      stateTransitionHistory: false,
      extensions: [
        {
          uri: "https://modelcontextprotocol.io/specification/2025-11-25",
          description: "MCP Streamable HTTP server with zero-key Browser OAuth 2.1 (PKCE)",
          required: false,
        },
      ],
    },
    defaultInputModes: ["text/plain", "text/markdown", "application/json"],
    defaultOutputModes: ["text/plain", "text/markdown", "application/json"],
    securitySchemes: {
      oauth2: {
        type: "oauth2",
        description: "Browser OAuth 2.1 with PKCE (S256) and RFC 7591 Dynamic Client Registration",
        flows: {
          authorizationCode: {
            authorizationUrl: `${baseUrl}/oauth/authorize`,
            tokenUrl: `${baseUrl}/oauth/token`,
            scopes: {
              "mcp:tools": "Invoke Prosode MCP tools",
              "voices:read": "Read trained voice models and saved edits",
              "voices:write": "Train, update, retrain, and manage private voice models",
              "draft:write": "Generate drafts and 1-to-1 voice translations",
            },
          },
        },
        metadataUrls: {
          protectedResource: `${baseUrl}/.well-known/oauth-protected-resource`,
          authorizationServer: `${baseUrl}/.well-known/oauth-authorization-server`,
          registration: `${baseUrl}/oauth/register`,
        },
      },
      bearerAuth: {
        type: "http",
        scheme: "bearer",
        bearerFormat: "prs_live_...",
        description: `Create a Bearer API key at ${baseUrl}/app for headless scripts, CI, or OpenAI SDK clients.`,
      },
    },
    security: [
      { oauth2: ["mcp:tools", "voices:read", "voices:write", "draft:write"] },
      { bearerAuth: [] },
    ],
    endpoints: {
      mcp: {
        transport: "streamable-http",
        protocolVersion: LATEST_MCP_VERSION,
        url: `${baseUrl}/v1/mcp`,
        serverCard: `${baseUrl}/.well-known/mcp/server-card.json`,
      },
      httpApi: {
        draft: `${baseUrl}/v1/draft`,
        revise: `${baseUrl}/v1/revise`,
        chatCompletions: `${baseUrl}/v1/chat/completions`,
        voices: `${baseUrl}/v1/voices`,
      },
      discovery: {
        llmsTxt: `${baseUrl}/llms.txt`,
        llmsFullTxt: `${baseUrl}/llms-full.txt`,
        skill: `${baseUrl}/SKILL.md`,
        blog: `${baseUrl}/blog`,
        rss: `${baseUrl}/blog/rss.xml`,
        oauthProtectedResource: `${baseUrl}/.well-known/oauth-protected-resource`,
        oauthAuthorizationServer: `${baseUrl}/.well-known/oauth-authorization-server`,
      },
    },
    skills: [
      {
        id: "train_voice",
        name: "Train Private Voice Model",
        description:
          "Run Zero-Orphan Cleanroom filtering on 20 to 200 real writing samples and train a private LoRA voice adapter on pure pre-RLHF Qwen3.5-9B-Base weights in about 3 minutes.",
        tags: ["fine-tuning", "lora", "writing-style", "pre-rlhf"],
        inputModes: ["application/json", "text/plain"],
        outputModes: ["application/json"],
      },
      {
        id: "draft_in_voice",
        name: "1-to-1 Faithful Voice Translation and Drafting",
        description:
          "Translate complete factual source_text 1-to-1 into a trained voice model across a 32k context window with innate format inference, optional glossary definitions, and K=6 anchor-recall, zero-hallucination, and human logit-zone safeguards.",
        tags: ["writing", "voice-translation", "mcp", "openai-compatible"],
        inputModes: ["text/plain", "text/markdown", "application/json"],
        outputModes: ["text/plain", "text/markdown", "application/json"],
      },
      {
        id: "revise_in_voice",
        name: "Atomic Patch or Targeted Span Voice Re-Roll",
        description:
          "Fix factual slips or re-roll a single paragraph inside a Prosode draft without rewriting with a chat LLM: instant $0 edge atomic replacements or targeted pre-RLHF voice-LoRA span regeneration.",
        tags: ["revision", "atomic-edit", "span-reroll", "faithfulness"],
        inputModes: ["application/json"],
        outputModes: ["application/json"],
      },
      {
        id: "save_voice_edit",
        name: "Save Cloud Voice Edit",
        description:
          "Store before-and-after human or agent edits in the cloud for a voice model to queue preference pairs for Generation 2+ retraining.",
        tags: ["feedback", "edits", "voice-calibration"],
        inputModes: ["application/json"],
        outputModes: ["application/json"],
      },
      {
        id: "retrain_voice",
        name: "Zero-Downtime Gen-2+ Polish Retrain",
        description:
          "Run a zero-downtime Generation 2+ polish retrain (~3 minutes) merging the original corpus, 2x-weighted saved cloud edits, optional additional samples, and voice description (1 free Gen-2 retrain per voice).",
        tags: ["retrain", "polish", "zero-downtime"],
        inputModes: ["application/json"],
        outputModes: ["application/json"],
      },
    ],
  };
}

// ============================================================================
// MAIN CLOUDFLARE WORKER FETCH HANDLER
// ============================================================================

export default {
  async fetch(request, env, ctx) {
    try {
      return await handleFetchRequest(request, env, ctx);
    } catch (err) {
      console.error("Prosode Worker unhandled exception:", err);
      return jsonResponse(
        { ok: false, error: "An internal error occurred. Please retry in a moment." },
        500
      );
    }
  },
};

async function handleFetchRequest(request, env, ctx) {
    const url = new URL(request.url);
    const { pathname } = url;
    const method = request.method.toUpperCase();

    if (
      method === "OPTIONS" &&
      (pathname.startsWith("/api/") ||
        pathname.startsWith("/v1/") ||
        pathname.startsWith("/oauth/") ||
        pathname.startsWith("/.well-known/"))
    ) {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    // ------------------------------------------------------------------------
    // 0. LATE-2026 AX & OAUTH 2.1 DISCOVERY (RFC 9728, RFC 8414, RFC 7591)
    // ------------------------------------------------------------------------
    const isGetOrHead = method === "GET" || method === "HEAD";

    if (
      (pathname === "/.well-known/oauth-protected-resource" ||
        pathname === "/.well-known/oauth-protected-resource/v1/mcp") &&
      isGetOrHead
    ) {
      const pricing = getPricingConfig(env);
      const res = jsonResponse(buildProtectedResourceMetadata(pricing.publicBaseUrl), 200, {
        "Cache-Control": "public, max-age=300",
      });
      return method === "HEAD" ? new Response(null, { status: 200, headers: res.headers }) : res;
    }

    if (
      (pathname === "/.well-known/oauth-authorization-server" ||
        pathname === "/.well-known/openid-configuration") &&
      isGetOrHead
    ) {
      const pricing = getPricingConfig(env);
      const res = jsonResponse(buildAuthorizationServerMetadata(pricing.publicBaseUrl), 200, {
        "Cache-Control": "public, max-age=300",
      });
      return method === "HEAD" ? new Response(null, { status: 200, headers: res.headers }) : res;
    }

    if (pathname === "/.well-known/openai-apps-challenge" && isGetOrHead) {
      const challenge = String(env.OPENAI_APPS_CHALLENGE || "").trim();
      if (!challenge) {
        return new Response("Not found", { status: 404, headers: { "Content-Type": "text/plain; charset=utf-8", ...CORS_HEADERS } });
      }
      return new Response(method === "HEAD" ? null : challenge, {
        status: 200,
        headers: {
          "Content-Type": "text/plain; charset=utf-8",
          "Cache-Control": "no-store",
          ...CORS_HEADERS,
        },
      });
    }

    if (pathname === "/.well-known/glama.json" && isGetOrHead) {
      const claim = String(env.GLAMA_CLAIM || "").trim();
      if (!claim) {
        return jsonResponse({ ok: false, error: "Not configured" }, 404);
      }
      const res = jsonResponse(
        {
          $schema: "https://glama.ai/mcp/schemas/connector.json",
          claim,
        },
        200,
        { "Cache-Control": "public, max-age=300" }
      );
      return method === "HEAD" ? new Response(null, { status: 200, headers: res.headers }) : res;
    }

    if (pathname === "/oauth/register" && method === "POST") {
      const reg = await handleOAuthRegister(request, env);
      return jsonResponse(reg.body, reg.status, {
        "Cache-Control": "no-store",
        Pragma: "no-cache",
      });
    }

    if (pathname === "/oauth/authorize" && method === "GET") {
      const check = await validateAuthorizeParams(
        {
          response_type: url.searchParams.get("response_type"),
          client_id: url.searchParams.get("client_id"),
          redirect_uri: url.searchParams.get("redirect_uri"),
          code_challenge: url.searchParams.get("code_challenge"),
          code_challenge_method: url.searchParams.get("code_challenge_method"),
          state: url.searchParams.get("state"),
          scope: url.searchParams.get("scope"),
          resource: url.searchParams.get("resource"),
        },
        env
      );
      if (!check.ok) {
        return new Response(renderOAuthErrorHtml(check.error, check.error_description), {
          status: 400,
          headers: {
            "Content-Type": "text/html; charset=utf-8",
            "Cache-Control": "no-store",
          },
        });
      }
      if (env.ASSETS && typeof env.ASSETS.fetch === "function") {
        const pageUrl = new URL("/oauth-authorize.html", url.origin);
        const assetRes = await env.ASSETS.fetch(new Request(pageUrl.toString(), request));
        const headers = new Headers(assetRes.headers);
        headers.set("Cache-Control", "no-store");
        return new Response(assetRes.body, {
          status: assetRes.status,
          statusText: assetRes.statusText,
          headers,
        });
      }
      return new Response("<!DOCTYPE html><html><body>Prosode OAuth Authorize</body></html>", {
        status: 200,
        headers: {
          "Content-Type": "text/html; charset=utf-8",
          "Cache-Control": "no-store",
        },
      });
    }

    if (pathname === "/oauth/token" && method === "POST") {
      const tok = await handleOAuthToken(request, env);
      return jsonResponse(tok.body, tok.status, {
        "Cache-Control": "no-store",
        Pragma: "no-cache",
      });
    }

    if (pathname === "/oauth/revoke" && method === "POST") {
      const rev = await handleOAuthRevoke(request, env);
      return jsonResponse(rev.body, rev.status, {
        "Cache-Control": "no-store",
        Pragma: "no-cache",
      });
    }

    if (pathname === "/api/oauth/client" && method === "GET") {
      const res = await handleOAuthClientLookup(url, env);
      return jsonResponse(res.body, res.status, { "Cache-Control": "no-store" });
    }

    if (pathname === "/api/oauth/approve" && method === "POST") {
      const auth = await authenticateRequest(request, env, {
        allowApiKey: false,
        allowClerk: true,
        ctx,
      });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const parsed = await readJsonBody(request);
      if (!parsed.ok) return jsonResponse({ ok: false, error: parsed.error }, parsed.status || 400);

      const res = await handleOAuthApprove(auth.user, parsed.data || {}, env);
      return jsonResponse(res.body, res.status, {
        "Cache-Control": "no-store",
        Pragma: "no-cache",
      });
    }

    if (pathname === "/api/oauth/connections" && method === "GET") {
      const auth = await authenticateRequest(request, env, {
        allowApiKey: false,
        allowClerk: true,
        ctx,
      });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);
      return jsonResponse(await listOAuthConnections(auth.user, env));
    }

    const deleteOAuthConnMatch = pathname.match(/^\/api\/oauth\/connections\/([^/]+)$/);
    if (deleteOAuthConnMatch && method === "DELETE") {
      const auth = await authenticateRequest(request, env, {
        allowApiKey: false,
        allowClerk: true,
        ctx,
      });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const res = await revokeOAuthConnection(auth.user, decodeURIComponent(deleteOAuthConnMatch[1]), env);
      return jsonResponse(res, res.status || (res.ok ? 200 : 404));
    }

    if (pathname === "/llms.txt" && method === "GET") {
      const pricing = getPricingConfig(env);
      return new Response(buildLlmsTxt(pricing.publicBaseUrl), {
        status: 200,
        headers: {
          "Content-Type": "text/markdown; charset=utf-8",
          "Cache-Control": "public, max-age=300",
          ...CORS_HEADERS,
        },
      });
    }

    if (pathname === "/llms-full.txt" && method === "GET") {
      const pricing = getPricingConfig(env);
      if (env.ASSETS && typeof env.ASSETS.fetch === "function") {
        const assetUrl = new URL("/llms-full.txt", url.origin);
        const assetRes = await env.ASSETS.fetch(new Request(assetUrl.toString(), request));
        if (assetRes.ok) {
          const headers = new Headers(assetRes.headers);
          headers.set("Content-Type", "text/markdown; charset=utf-8");
          headers.set("Cache-Control", "public, max-age=300");
          for (const [k, v] of Object.entries(CORS_HEADERS)) headers.set(k, v);
          return new Response(assetRes.body, {
            status: assetRes.status,
            statusText: assetRes.statusText,
            headers,
          });
        }
      }
      return new Response(buildLlmsTxt(pricing.publicBaseUrl), {
        status: 200,
        headers: {
          "Content-Type": "text/markdown; charset=utf-8",
          "Cache-Control": "public, max-age=300",
          ...CORS_HEADERS,
        },
      });
    }

    if ((pathname === "/SKILL.md" || pathname === "/skill.md") && isGetOrHead) {
      const pricing = getPricingConfig(env);
      return new Response(method === "HEAD" ? null : buildSkillMarkdown(pricing.publicBaseUrl), {
        status: 200,
        headers: {
          "Content-Type": "text/markdown; charset=utf-8",
          "Cache-Control": "public, max-age=300",
          ...CORS_HEADERS,
        },
      });
    }

    if (
      (pathname === "/.well-known/mcp/server-card.json" || pathname === "/.well-known/mcp.json") &&
      isGetOrHead
    ) {
      const pricing = getPricingConfig(env);
      const res = jsonResponse(buildServerCard(pricing.publicBaseUrl), 200, {
        "Cache-Control": "public, max-age=300",
      });
      return method === "HEAD" ? new Response(null, { status: 200, headers: res.headers }) : res;
    }

    if (pathname === "/.well-known/agent-card.json" && isGetOrHead) {
      const pricing = getPricingConfig(env);
      const res = jsonResponse(buildAgentCard(pricing.publicBaseUrl), 200, {
        "Cache-Control": "public, max-age=300",
      });
      return method === "HEAD" ? new Response(null, { status: 200, headers: res.headers }) : res;
    }

    // ------------------------------------------------------------------------
    // 1. HEALTH & PUBLIC CONFIG
    // ------------------------------------------------------------------------
    if (pathname === "/api/health" && method === "GET") {
      let dbOk = false;
      let r2Ok = false;
      let kvOk = false;

      try {
        const row = await env.DB.prepare("SELECT 1 AS ok").first();
        dbOk = Boolean(row && Number(row.ok) === 1);
      } catch {
        dbOk = false;
      }

      try {
        await env.ADAPTERS.list({ limit: 1 });
        r2Ok = true;
      } catch {
        r2Ok = false;
      }

      try {
        await env.WAITLIST.list({ limit: 1 });
        kvOk = true;
      } catch {
        kvOk = false;
      }

      return jsonResponse({
        ok: dbOk && r2Ok && kvOk,
        service: "prosode",
        gpu_provider: "daytona",
        db: dbOk,
        r2: r2Ok,
        kv: kvOk,
        infer_kv: Boolean(env.INFER_SANDBOX),
        daytona_configured: isDaytonaConfigured(env),
        warm_inference: isWarmInferenceEnabled(env),
        clerk_configured: Boolean(env.CLERK_JWKS_URL || env.CLERK_ISSUER),
        stripe_configured: Boolean(env.STRIPE_SECRET_KEY && env.STRIPE_WEBHOOK_SECRET),
        resend_configured: Boolean(env.RESEND_API_KEY),
      });
    }

    if (pathname === "/api/config" && method === "GET") {
      const pricing = getPricingConfig(env);
      return jsonResponse({
        ok: true,
        gpu_provider: "daytona",
        warm_inference: isWarmInferenceEnabled(env),
        clerk_publishable_key: env.CLERK_PUBLISHABLE_KEY || null,
        clerk_configured: Boolean(env.CLERK_JWKS_URL || env.CLERK_ISSUER),
        stripe_configured: Boolean(env.STRIPE_SECRET_KEY),
        max_context_tokens: pricing.maxContextTokens,
        input_price_per_m_cents: pricing.inputPricePerMCents,
        output_price_per_m_cents: pricing.outputPricePerMCents,
        extra_voice_price_cents: pricing.extraVoicePriceCents,
        public_base_url: pricing.publicBaseUrl,
        default_base_model: pricing.defaultBaseModel,
      });
    }

    // Live Zero-Orphan Cleanroom preview (public, bounded payload; mounted at both /api/* and /v1/*)
    if ((pathname === "/api/cleanroom/preview" || pathname === "/v1/cleanroom/preview") && method === "POST") {
      const parsed = await readJsonBody(request);
      if (!parsed.ok) return jsonResponse({ ok: false, error: parsed.error }, parsed.status || 400);
      const rawSamples = parseRawSamplesInput(parsed.data?.samples ?? parsed.data?.raw_text ?? []);
      if (rawSamples.length > 500) {
        return jsonResponse({ ok: false, error: "Preview limited to 500 samples at a time." }, 400);
      }
      const result = cleanroomPreprocess(rawSamples);
      return jsonResponse({
        ok: true,
        input_count: rawSamples.length,
        kept_count: result.keptCount,
        dropped_count: result.droppedCount,
        drop_reasons: result.dropReasons,
        preview: result.cleaned.slice(0, 10),
      });
    }

    // ------------------------------------------------------------------------
    // 2. WAITLIST (Writes to BOTH KV WAITLIST and D1 waitlist_signups)
    // ------------------------------------------------------------------------
    if (pathname === "/api/waitlist" && method === "POST") {
      const parsed = await readJsonBody(request);
      if (!parsed.ok) {
        return jsonResponse({ ok: false, error: parsed.error || "Invalid request payload." }, parsed.status || 400);
      }

      const email = String(parsed.data?.email || "").trim().toLowerCase();
      const context = String(parsed.data?.context || "cold_email").trim().slice(0, 64);

      if (!email || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email) || email.length > 254) {
        return jsonResponse({ ok: false, error: "Please enter a valid email address." }, 400);
      }

      const now = new Date().toISOString();
      const referer = request.headers.get("referer") || "";
      const country = request.cf?.country || "";
      const record = { email, context, created_at: now, referer, country };

      await Promise.all([
        env.WAITLIST.put(`signup:${now}:${email}`, JSON.stringify(record)),
        env.WAITLIST.put(`email:${email}`, JSON.stringify(record)),
        env.DB.prepare(
          `INSERT INTO waitlist_signups (id, email, context, referer, country, created_at)
           VALUES (?, ?, ?, ?, ?, ?)`
        )
          .bind(generateId("wl"), email, context, referer, country, now)
          .run(),
      ]);

      const alertTo = env.ALERT_EMAIL || "jordan@jordangibbs.xyz";
      const alertPromise = sendEmail(env, {
        to: alertTo,
        subject: `New Prosode early access signup: ${email}`,
        text: `Email: ${email}\nFirst voice context: ${context}\nCountry: ${country || "unknown"}\nReferer: ${referer || "direct"}\nTime: ${now}\n`,
      }).catch(() => {});
      if (ctx && typeof ctx.waitUntil === "function") {
        ctx.waitUntil(alertPromise);
      }

      return jsonResponse({ ok: true, email, context });
    }

    // ------------------------------------------------------------------------
    // 3. INTERNAL GPU TRAINING WEBHOOK (Bearer OR Daytona HMAC X-Prosode-Signature)
    // ------------------------------------------------------------------------
    const internalJobMatch = pathname.match(/^\/internal\/jobs\/([^/]+)\/webhook$/);
    if (internalJobMatch && method === "POST") {
      const rawBody = await request.text();
      const sec = await verifyInternalSecret(request, env, rawBody);
      if (!sec.ok) return jsonResponse({ ok: false, error: sec.error }, sec.status);

      const jobId = decodeURIComponent(internalJobMatch[1]);
      let body;
      try {
        body = JSON.parse(rawBody || "{}");
      } catch {
        return jsonResponse({ ok: false, error: "Invalid JSON request body" }, 400);
      }

      const job = await env.DB.prepare(
        `SELECT j.id, j.voice_id, j.user_id, j.status AS prev_status, j.provider_job_id,
                v.slug, v.sample_count, v.status AS voice_status, v.r2_adapter_key AS prev_adapter_key,
                COALESCE(v.generation, 1) AS prev_generation, u.email
         FROM training_jobs j
         JOIN voices v ON v.id = j.voice_id
         JOIN users u ON u.id = j.user_id
         WHERE j.id = ?
         LIMIT 1`
      )
        .bind(jobId)
        .first();

      if (!job) {
        return jsonResponse({ ok: false, error: "Training job not found" }, 404);
      }

      const nextStatus = String(body.status || "training").toLowerCase();
      const defaultPct =
        nextStatus === "ready" ? 100 : nextStatus === "training" ? 40 : nextStatus === "cleaning" ? 15 : 0;
      const progressPct = Math.max(
        0,
        Math.min(100, Math.round(Number(body.progress_pct ?? body.progress ?? defaultPct)))
      );
      const providerJobId = body.provider_job_id || body.call_id || null;
      const r2AdapterKey = body.r2_adapter_key || body.adapter_key || null;
      const derivedMetrics =
        body.metrics ||
        body.audit_metrics ||
        (body.final_loss != null || body.train_seconds != null || body.clean_samples != null
          ? {
              train_loss: body.final_loss ?? null,
              duration_sec: body.total_seconds ?? body.train_seconds ?? null,
              train_seconds: body.train_seconds ?? null,
              adapter_bytes: body.adapter_bytes ?? null,
              clean_samples: body.clean_samples ?? null,
              clean_reasons: body.clean_reasons ?? null,
            }
          : null);
      const metricsJson = derivedMetrics ? JSON.stringify(derivedMetrics) : null;
      const errorMessage = body.error_message || body.error || null;
      const isTerminal = nextStatus === "ready" || nextStatus === "failed";

      const genMatch = r2AdapterKey ? String(r2AdapterKey).match(/_gen(\d+)/i) : null;
      const matchedGen = genMatch ? Number(genMatch[1]) : null;
      const prevGeneration = Number(job.prev_generation || 1);
      const isGenerationUpgrade = nextStatus === "ready" && matchedGen != null && matchedGen > prevGeneration;
      const keepExistingLive =
        job.voice_status === "ready" && Boolean(job.prev_adapter_key) && nextStatus !== "ready";

      const batchStmts = [
        env.DB.prepare(
          `UPDATE training_jobs
           SET status = ?,
               progress_pct = ?,
               provider_job_id = COALESCE(?, provider_job_id),
               started_at = COALESCE(started_at, datetime('now')),
               finished_at = CASE WHEN ? THEN datetime('now') ELSE finished_at END
           WHERE id = ?`
        ).bind(nextStatus, progressPct, providerJobId, isTerminal ? 1 : 0, jobId),
      ];

      if (isGenerationUpgrade) {
        const cleanSampleCount =
          Number.isFinite(Number(derivedMetrics?.clean_samples)) && Number(derivedMetrics.clean_samples) > 0
            ? Math.round(Number(derivedMetrics.clean_samples))
            : null;
        batchStmts.push(
          env.DB.prepare(
            `UPDATE voices
             SET status = 'ready',
                 generation = ?,
                 sample_count = COALESCE(?, sample_count),
                 r2_adapter_key = COALESCE(?, r2_adapter_key),
                 metrics_json = COALESCE(?, metrics_json),
                 error_message = NULL,
                 updated_at = datetime('now')
             WHERE id = ?`
          ).bind(matchedGen, cleanSampleCount, r2AdapterKey, metricsJson, job.voice_id),
          env.DB.prepare(
            `UPDATE voice_edits
             SET consumed_in_generation = ?
             WHERE voice_id = ? AND consumed_in_generation IS NULL`
          ).bind(matchedGen, job.voice_id)
        );
      } else if (keepExistingLive) {
        // Zero-downtime Gen N+1 retrain: keep Gen N status = 'ready' and active adapter untouched
        batchStmts.push(
          env.DB.prepare(
            `UPDATE voices
             SET error_message = ?,
                 updated_at = datetime('now')
             WHERE id = ?`
          ).bind(nextStatus === "failed" ? errorMessage : null, job.voice_id)
        );
      } else {
        batchStmts.push(
          env.DB.prepare(
            `UPDATE voices
             SET status = ?,
                 r2_adapter_key = COALESCE(?, r2_adapter_key),
                 metrics_json = COALESCE(?, metrics_json),
                 error_message = ?,
                 updated_at = datetime('now')
             WHERE id = ?`
          ).bind(nextStatus, r2AdapterKey, metricsJson, errorMessage, job.voice_id)
        );
      }

      await env.DB.batch(batchStmts);

      let emailResult = null;
      if (nextStatus === "ready" && job.prev_status !== "ready" && job.email) {
        emailResult = await sendVoiceReadyEmail(env, {
          to: job.email,
          slug: job.slug,
          sampleCount: job.sample_count,
          metrics: derivedMetrics,
        });
      }

      // Immediately reap strictly this job's ephemeral training GPU sandbox upon ready/failed ($0/hr idle)
      const reapSandboxId = body.sandbox_id || providerJobId || job.provider_job_id || null;
      if (isTerminal && reapSandboxId && isDaytonaConfigured(env)) {
        const reapPromise = deleteSandboxById(env, String(reapSandboxId)).catch(() => {});
        if (ctx && typeof ctx.waitUntil === "function") {
          ctx.waitUntil(reapPromise);
        }
      }

      return jsonResponse({
        ok: true,
        job_id: jobId,
        voice_id: job.voice_id,
        status: nextStatus,
        generation: isGenerationUpgrade ? matchedGen : prevGeneration,
        progress_pct: progressPct,
        email_sent: Boolean(emailResult?.ok),
      });
    }

    // ------------------------------------------------------------------------
    // 4. STRIPE WEBHOOK
    // ------------------------------------------------------------------------
    if (pathname === "/api/webhooks/stripe" && method === "POST") {
      const services = createServices(env, ctx);
      const result = await handleStripeWebhook(request, env, {
        onVoiceUnlocked: (opts) => services.unlockPaidVoice(opts),
      });
      if (!result.ok) {
        return jsonResponse({ ok: false, error: result.error }, result.status || 400);
      }
      return jsonResponse(result);
    }

    // ------------------------------------------------------------------------
    // 5. USER WORKSPACE ROUTES (/api/me, /api/keys, /api/billing/checkout)
    // ------------------------------------------------------------------------
    if (pathname === "/api/me" && method === "GET") {
      const auth = await authenticateRequest(request, env, {
        allowApiKey: true,
        allowClerk: true,
        ctx,
      });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const [voiceCounts, usageSummary] = await Promise.all([
        env.DB.prepare(
          `SELECT COUNT(*) AS total,
                  SUM(CASE WHEN status = 'ready' THEN 1 ELSE 0 END) AS ready
           FROM voices WHERE user_id = ? AND status != 'deleted'`
        )
          .bind(auth.user.id)
          .first(),
        env.DB.prepare(
          `SELECT COUNT(*) AS requests,
                  COALESCE(SUM(input_tokens), 0) AS input_tokens,
                  COALESCE(SUM(output_tokens), 0) AS output_tokens,
                  COALESCE(SUM(cost_micros), 0) AS cost_micros
           FROM usage_events
           WHERE user_id = ? AND created_at >= datetime('now', '-30 days')`
        )
          .bind(auth.user.id)
          .first(),
      ]);

      const unlimited = isUnlimitedUser(env, auth.user);
      const userPricing = getPricingConfig(env, auth.user);
      return jsonResponse({
        ok: true,
        auth_type: auth.authType,
        user: {
          id: auth.user.id,
          email: auth.user.email,
          unlimited,
          free_voice_used: unlimited ? false : Boolean(auth.user.free_voice_used),
          credit_balance_micros: auth.user.credit_balance_micros,
          credit_balance_usd: unlimited ? "Unlimited" : microsToUsdString(auth.user.credit_balance_micros),
          created_at: auth.user.created_at,
        },
        pricing: {
          tier: userPricing.pricingTier,
          legacy_grandfathered: userPricing.legacyPricing,
          input_price_per_m_cents: userPricing.inputPricePerMCents,
          output_price_per_m_cents: userPricing.outputPricePerMCents,
          extra_voice_price_cents: userPricing.extraVoicePriceCents,
        },
        voices_summary: {
          total: Number(voiceCounts?.total || 0),
          ready: Number(voiceCounts?.ready || 0),
        },
        usage_30d: {
          requests: Number(usageSummary?.requests || 0),
          input_tokens: Number(usageSummary?.input_tokens || 0),
          output_tokens: Number(usageSummary?.output_tokens || 0),
          cost_micros: Number(usageSummary?.cost_micros || 0),
          cost_usd: microsToUsdString(usageSummary?.cost_micros || 0),
        },
      });
    }

    if (pathname === "/api/usage" && method === "GET") {
      const auth = await authenticateRequest(request, env, {
        allowApiKey: true,
        allowClerk: true,
        ctx,
      });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const { results } = await env.DB.prepare(
        `SELECT u.id, COALESCE(v.slug, u.voice_id) AS model,
                u.input_tokens, u.output_tokens, u.cost_micros, u.latency_ms, u.created_at
         FROM usage_events u
         LEFT JOIN voices v ON v.id = u.voice_id
         WHERE u.user_id = ?
         ORDER BY u.created_at DESC
         LIMIT 25`
      )
        .bind(auth.user.id)
        .all();

      return jsonResponse({
        ok: true,
        events: (results || []).map((row) => ({
          id: row.id,
          model: row.model,
          input_tokens: Number(row.input_tokens || 0),
          output_tokens: Number(row.output_tokens || 0),
          cost_usd: microsToUsdString(row.cost_micros || 0),
          latency_ms: Number(row.latency_ms || 0),
          created_at: row.created_at,
        })),
      });
    }

    if (pathname === "/api/keys" && method === "GET") {
      const auth = await authenticateRequest(request, env, {
        allowApiKey: false,
        allowClerk: true,
        ctx,
      });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const { results } = await env.DB.prepare(
        `SELECT id, name, key_prefix, last_used_at, created_at
         FROM api_keys
         WHERE user_id = ? AND revoked_at IS NULL
         ORDER BY created_at DESC`
      )
        .bind(auth.user.id)
        .all();

      return jsonResponse({ ok: true, keys: results || [] });
    }

    if (pathname === "/api/keys" && method === "POST") {
      const auth = await authenticateRequest(request, env, {
        allowApiKey: false,
        allowClerk: true,
        ctx,
      });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const parsed = await readJsonBody(request);
      const name = String(parsed.ok ? parsed.data?.name || "Default key" : "Default key")
        .trim()
        .slice(0, 64) || "Default key";

      const keyId = generateId("key");
      const { plaintext, prefix, hash } = await generateApiKey();

      await env.DB.prepare(
        `INSERT INTO api_keys (id, user_id, name, key_prefix, key_hash)
         VALUES (?, ?, ?, ?, ?)`
      )
        .bind(keyId, auth.user.id, name, prefix, hash)
        .run();

      return jsonResponse(
        {
          ok: true,
          key: {
            id: keyId,
            name,
            key_prefix: prefix,
            plaintext,
            created_at: new Date().toISOString(),
          },
        },
        201
      );
    }

    const deleteKeyMatch = pathname.match(/^\/api\/keys\/([^/]+)$/);
    if (deleteKeyMatch && method === "DELETE") {
      const auth = await authenticateRequest(request, env, {
        allowApiKey: false,
        allowClerk: true,
        ctx,
      });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const keyId = decodeURIComponent(deleteKeyMatch[1]);
      const res = await env.DB.prepare(
        `UPDATE api_keys SET revoked_at = datetime('now')
         WHERE id = ? AND user_id = ? AND revoked_at IS NULL`
      )
        .bind(keyId, auth.user.id)
        .run();

      if (!res?.meta?.changes) {
        return jsonResponse({ ok: false, error: "API key not found" }, 404);
      }
      return jsonResponse({ ok: true, revoked: true, id: keyId });
    }

    if (pathname === "/api/billing/checkout" && method === "POST") {
      const auth = await authenticateRequest(request, env, {
        allowApiKey: true,
        allowClerk: true,
        ctx,
      });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const parsed = await readJsonBody(request);
      if (!parsed.ok) return jsonResponse({ ok: false, error: parsed.error }, parsed.status || 400);

      const session = await createCheckoutSession(env, {
        user: auth.user,
        kind: parsed.data?.kind || "credits",
        amountCents: parsed.data?.amount_cents,
        voiceId: parsed.data?.voice_id || null,
        voiceSlug: parsed.data?.voice_slug || null,
        successUrl: parsed.data?.success_url,
        cancelUrl: parsed.data?.cancel_url,
      });

      if (!session.ok) {
        return jsonResponse({ ok: false, error: session.error }, session.status || 502);
      }
      return jsonResponse({ ok: true, checkout_id: session.id, url: session.url, amount_cents: session.amount_cents });
    }

    // ------------------------------------------------------------------------
    // 6. VOICES API (/v1/voices, /v1/voices/:id)
    // ------------------------------------------------------------------------
    const services = createServices(env, ctx);

    if (pathname === "/v1/voices" && method === "GET") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);
      return jsonResponse(await services.listVoices(auth.user));
    }

    if (pathname === "/v1/voices" && method === "POST") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const parsed = await readJsonBody(request, { expectObject: true });
      if (!parsed.ok) return jsonResponse({ ok: false, error: parsed.error }, parsed.status || 400);

      const result = await services.createVoice(auth.user, parsed.data);
      return jsonResponse(result, result.status || (result.ok ? 202 : 400));
    }

    const voiceEditItemMatch = pathname.match(/^\/v1\/voices\/([^/]+)\/edits\/([^/]+)$/);
    if (voiceEditItemMatch && method === "DELETE") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const vId = safeDecodeURIComponent(voiceEditItemMatch[1]);
      const eId = safeDecodeURIComponent(voiceEditItemMatch[2]);
      if (!vId || !eId) return jsonResponse({ ok: false, error: "Malformed voice or edit identifier." }, 400);

      const res = await services.deleteVoiceEdit(auth.user, vId, eId);
      return jsonResponse(res, res.status || (res.ok ? 200 : 404));
    }

    const voiceEditsMatch = pathname.match(/^\/v1\/voices\/([^/]+)\/edits$/);
    if (voiceEditsMatch && method === "GET") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const vId = safeDecodeURIComponent(voiceEditsMatch[1]);
      if (!vId) return jsonResponse({ ok: false, error: "Malformed voice identifier." }, 400);

      const pendingParam = url.searchParams.get("pending_only");
      const pendingOnly = pendingParam === "true" || pendingParam === "1";
      const limitParam = url.searchParams.get("limit");
      const res = await services.listVoiceEdits(auth.user, vId, {
        pendingOnly,
        limit: limitParam ? Number(limitParam) : 50,
      });
      return jsonResponse(res, res.status || (res.ok ? 200 : 404));
    }

    if (voiceEditsMatch && method === "POST") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const vId = safeDecodeURIComponent(voiceEditsMatch[1]);
      if (!vId) return jsonResponse({ ok: false, error: "Malformed voice identifier." }, 400);

      const parsed = await readJsonBody(request, { expectObject: true });
      if (!parsed.ok) return jsonResponse({ ok: false, error: parsed.error }, parsed.status || 400);

      const res = await services.saveVoiceEdit(auth.user, vId, parsed.data || {});
      return jsonResponse(res, res.status || (res.ok ? 201 : 400));
    }

    const voiceRetrainMatch = pathname.match(/^\/v1\/voices\/([^/]+)\/retrain$/);
    if (voiceRetrainMatch && method === "POST") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const vId = safeDecodeURIComponent(voiceRetrainMatch[1]);
      if (!vId) return jsonResponse({ ok: false, error: "Malformed voice identifier." }, 400);

      const parsed = await readJsonBody(request, { expectObject: true });
      if (!parsed.ok) return jsonResponse({ ok: false, error: parsed.error }, parsed.status || 400);

      const res = await services.retrainVoice(auth.user, vId, parsed.data || {});
      return jsonResponse(res, res.status || (res.ok ? 202 : 400));
    }

    const voiceIdMatch = pathname.match(/^\/v1\/voices\/([^/]+)$/);
    if (voiceIdMatch && method === "GET") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const vId = safeDecodeURIComponent(voiceIdMatch[1]);
      if (!vId) return jsonResponse({ ok: false, error: "Malformed voice identifier." }, 400);

      const res = await services.getVoice(auth.user, vId);
      return jsonResponse(res, res.status || (res.ok ? 200 : 404));
    }

    if (voiceIdMatch && method === "PATCH") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const vId = safeDecodeURIComponent(voiceIdMatch[1]);
      if (!vId) return jsonResponse({ ok: false, error: "Malformed voice identifier." }, 400);

      const parsed = await readJsonBody(request, { expectObject: true });
      if (!parsed.ok) return jsonResponse({ ok: false, error: parsed.error }, parsed.status || 400);

      const res = await services.updateVoice(auth.user, vId, parsed.data || {});
      return jsonResponse(res, res.status || (res.ok ? 200 : 400));
    }

    if (voiceIdMatch && method === "DELETE") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const vId = safeDecodeURIComponent(voiceIdMatch[1]);
      if (!vId) return jsonResponse({ ok: false, error: "Malformed voice identifier." }, 400);

      const res = await services.deleteVoice(auth.user, vId);
      return jsonResponse(res, res.status || (res.ok ? 200 : 404));
    }

    // ------------------------------------------------------------------------
    // 7. DRAFT & OPENAI-COMPATIBLE CHAT COMPLETIONS
    // ------------------------------------------------------------------------
    if (pathname === "/v1/draft" && method === "POST") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const parsed = await readJsonBody(request, { expectObject: true });
      if (!parsed.ok) return jsonResponse({ ok: false, error: parsed.error }, parsed.status || 400);

      const result = await services.draftInVoice(auth, parsed.data || {});
      const extraHeaders = result.warming ? { "Retry-After": String(result.retry_after_sec || 15) } : {};
      return jsonResponse(result, result.status || (result.ok ? 200 : 400), extraHeaders);
    }

    if (pathname === "/v1/revise" && method === "POST") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const parsed = await readJsonBody(request, { expectObject: true });
      if (!parsed.ok) return jsonResponse({ ok: false, error: parsed.error }, parsed.status || 400);

      const result = await services.reviseInVoice(auth, parsed.data || {});
      const extraHeaders = result.warming ? { "Retry-After": String(result.retry_after_sec || 15) } : {};
      return jsonResponse(result, result.status || (result.ok ? 200 : 400), extraHeaders);
    }

    if (pathname === "/v1/chat/completions" && method === "POST") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) {
        return jsonResponse(
          { error: { message: auth.error, type: "authentication_error" } },
          auth.status
        );
      }

      const parsed = await readJsonBody(request, { expectObject: true });
      if (!parsed.ok) {
        return jsonResponse(
          { error: { message: parsed.error, type: "invalid_request_error" } },
          parsed.status || 400
        );
      }

      const body = parsed.data || {};
      const messages = Array.isArray(body.messages) ? body.messages : [];
      const userMsgs = messages.filter((m) => m.role === "user");
      const lastUserText = userMsgs.length > 0 ? String(userMsgs[userMsgs.length - 1].content || "") : "";
      const systemContext = messages
        .filter((m) => m.role === "system")
        .map((m) => String(m.content || ""))
        .join("\n\n");

      const bulleted = isBulletedNotesText(lastUserText);
      const result = await services.draftInVoice(auth, {
        model: body.model,
        source_text: bulleted ? "" : lastUserText,
        notes: bulleted ? lastUserText : null,
        context: systemContext,
        glossary: body.glossary || null,
        format: body.format || "auto",
        messages,
        mode: body.mode || "auto",
        max_tokens: body.max_tokens,
        temperature: body.temperature,
      });

      if (!result.ok) {
        const extraHeaders = result.warming ? { "Retry-After": String(result.retry_after_sec || 15) } : {};
        return jsonResponse(
          {
            error: {
              message: result.error,
              type: result.status === 402 ? "insufficient_quota" : "invalid_request_error",
              ...(result.checkout_url ? { checkout_url: result.checkout_url } : {}),
            },
          },
          result.status || 400,
          extraHeaders
        );
      }

      return jsonResponse({
        id: `chatcmpl-${result.id}`,
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: result.model,
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: result.draft },
            finish_reason: "stop",
          },
        ],
        ...(result.inferred_format ? { inferred_format: result.inferred_format } : {}),
        ...(result.faithfulness ? { faithfulness: result.faithfulness } : {}),
        usage: {
          prompt_tokens: result.usage.input_tokens,
          completion_tokens: result.usage.output_tokens,
          total_tokens: result.usage.total_tokens,
        },
      });
    }

    // ------------------------------------------------------------------------
    // 8. STREAMABLE HTTP MCP SERVER (/v1/mcp, OAuth 2.1 prs_oauth_... OR prs_live_...)
    // ------------------------------------------------------------------------
    if (pathname === "/v1/mcp" && method === "GET") {
      const baseUrl = getPricingConfig(env).publicBaseUrl;
      const auth = await authenticateRequest(request, env, {
        allowApiKey: true,
        allowClerk: false,
        ctx,
      });
      if (!auth.ok) {
        return jsonResponse(
          {
            ok: false,
            error: "Authentication required for Prosode MCP. Authorize via OAuth 2.1 or pass Authorization: Bearer prs_live_...",
            resource_metadata: `${baseUrl}/.well-known/oauth-protected-resource`,
          },
          401,
          {
            "WWW-Authenticate": buildWwwAuthenticateHeader(baseUrl, "mcp:tools"),
          }
        );
      }
      return new Response(
        JSON.stringify({
          ok: false,
          error: "Streamable HTTP MCP endpoint expects POST JSON-RPC requests.",
          server_card: `${baseUrl}/.well-known/mcp/server-card.json`,
        }),
        {
          status: 405,
          headers: {
            "Content-Type": "application/json; charset=utf-8",
            Allow: "POST, DELETE, OPTIONS",
            ...CORS_HEADERS,
          },
        }
      );
    }

    if (pathname === "/v1/mcp" && method === "DELETE") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    if (pathname === "/v1/mcp" && method === "POST") {
      const baseUrl = getPricingConfig(env).publicBaseUrl;
      const auth = await authenticateRequest(request, env, {
        allowApiKey: true,
        allowClerk: false,
        ctx,
      });
      if (!auth.ok) {
        return jsonResponse(
          {
            jsonrpc: "2.0",
            id: null,
            error: {
              code: -32001,
              message: `${auth.error}. Connect via MCP Browser OAuth 2.1 (${baseUrl}/.well-known/oauth-protected-resource) or create an API key at ${baseUrl}/app.`,
            },
          },
          401,
          {
            "WWW-Authenticate": buildWwwAuthenticateHeader(baseUrl, "mcp:tools"),
          }
        );
      }

      const parsed = await readJsonBody(request);
      if (!parsed.ok) {
        return jsonResponse(
          {
            jsonrpc: "2.0",
            id: null,
            error: { code: -32700, message: parsed.error || "Parse error: invalid JSON" },
          },
          parsed.status || 400
        );
      }

      auth.clientMeta = {
        userAgent: request.headers.get("user-agent") || "",
      };

      const mcpStartMs = Date.now();
      const mcpRes = await handleMcpPayload(parsed.data, auth, services);
      const mcpLatencyMs = Date.now() - mcpStartMs;

      // Privacy-safe funnel telemetry for tools/call (metadata only, zero content, 90-day retention)
      if (parsed.data?.method === "tools/call" && env?.DB && auth?.user?.id) {
        const toolName = String(parsed.data?.params?.name || "unknown").slice(0, 64);
        const isErr = Boolean(mcpRes?.payload?.error) || Boolean(mcpRes?.payload?.result?.isError);
        const outcome = isErr ? "error" : "ok";
        const clientName = String(auth?.oauth?.client_name || auth?.authType || "unknown").slice(0, 80);
        const ua = String(auth.clientMeta.userAgent || "").slice(0, 160);
        const logId = generateId("mcpc");
        const logPromise = env.DB.prepare(
          `INSERT INTO mcp_calls (id, user_id, client_name, user_agent, tool_name, outcome, latency_ms)
           VALUES (?, ?, ?, ?, ?, ?, ?)`
        )
          .bind(logId, auth.user.id, clientName, ua, toolName, outcome, mcpLatencyMs)
          .run()
          .catch(() => {});
        if (ctx && typeof ctx.waitUntil === "function") {
          ctx.waitUntil(logPromise);
        }
      }

      const mcpHeaders = {
        "MCP-Protocol-Version": mcpRes.protocolVersion || LATEST_MCP_VERSION,
      };
      if (mcpRes.payload === null) {
        return new Response(null, { status: mcpRes.status, headers: { ...CORS_HEADERS, ...mcpHeaders } });
      }
      return jsonResponse(mcpRes.payload, mcpRes.status, mcpHeaders);
    }

    // ------------------------------------------------------------------------
    // 9. STATIC PAGE ROUTES (/blog, /app, /privacy, /terms, /robots.txt, /sitemap.xml)
    // ------------------------------------------------------------------------
    if (pathname === "/robots.txt" && method === "GET") {
      const base = getPricingConfig(env).publicBaseUrl;
      const crawlers = [
        "Googlebot",
        "Bingbot",
        "OAI-SearchBot",
        "ChatGPT-User",
        "GPTBot",
        "Claude-SearchBot",
        "Claude-User",
        "ClaudeBot",
        "PerplexityBot",
        "Google-Extended",
        "Applebot",
        "*",
      ];
      const rules = crawlers
        .map(
          (ua) =>
            `User-agent: ${ua}\nAllow: /\nDisallow: /api/\nDisallow: /internal/\nDisallow: /oauth/`
        )
        .join("\n\n");
      return new Response(`${rules}\n\nSitemap: ${base}/sitemap.xml\n`, {
        status: 200,
        headers: { "Content-Type": "text/plain; charset=utf-8", "Cache-Control": "public, max-age=3600" },
      });
    }

    if (pathname === "/sitemap.xml" && method === "GET") {
      const base = getPricingConfig(env).publicBaseUrl;
      const defaultLastmod = "2026-12-09";
      const entries = [
        { path: "/", lastmod: defaultLastmod },
        { path: "/benchmarks", lastmod: defaultLastmod },
        { path: "/tools/slop-checker", lastmod: defaultLastmod },
        { path: "/tools/prompt-vs-finetune-calculator", lastmod: defaultLastmod },
        { path: "/blog", lastmod: defaultLastmod },
        ...BLOG_POSTS.map((p) => ({
          path: `/blog/${p.slug}`,
          lastmod: p.updated_date || p.published_date || defaultLastmod,
        })),
        { path: "/docs", lastmod: defaultLastmod },
        { path: "/support", lastmod: defaultLastmod },
        { path: "/privacy", lastmod: defaultLastmod },
        { path: "/terms", lastmod: defaultLastmod },
        { path: "/llms.txt", lastmod: defaultLastmod },
        { path: "/llms-full.txt", lastmod: defaultLastmod },
        { path: "/SKILL.md", lastmod: defaultLastmod },
      ];
      const xml =
        '<?xml version="1.0" encoding="UTF-8"?>\n' +
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' +
        entries
          .map((e) => `  <url><loc>${base}${e.path}</loc><lastmod>${e.lastmod}</lastmod></url>`)
          .join("\n") +
        "\n</urlset>\n";
      return new Response(xml, {
        status: 200,
        headers: { "Content-Type": "application/xml; charset=utf-8", "Cache-Control": "public, max-age=3600" },
      });
    }

    if (pathname === "/blog/rss.xml" && method === "GET") {
      if (env.ASSETS && typeof env.ASSETS.fetch === "function") {
        const rssUrl = new URL("/blog/rss.xml", url.origin);
        const rssRes = await env.ASSETS.fetch(new Request(rssUrl.toString(), request));
        const headers = new Headers(rssRes.headers);
        headers.set("Content-Type", "application/rss+xml; charset=utf-8");
        headers.set("Cache-Control", "public, max-age=3600");
        for (const [k, v] of Object.entries(CORS_HEADERS)) headers.set(k, v);
        return new Response(rssRes.body, {
          status: rssRes.status,
          statusText: rssRes.statusText,
          headers,
        });
      }
      return new Response("Not Found", { status: 404 });
    }

    if (
      (pathname === "/blog" || pathname === "/blog/" || pathname === "/blog/index.md") &&
      method === "GET"
    ) {
      const wantMd = pathname === "/blog/index.md" || prefersMarkdown(request);
      if (env.ASSETS && typeof env.ASSETS.fetch === "function") {
        const targetPath = wantMd ? "/blog/index.md" : "/blog/index.html";
        const assetUrl = new URL(targetPath, url.origin);
        const assetRes = await env.ASSETS.fetch(new Request(assetUrl.toString(), request));
        const headers = new Headers(assetRes.headers);
        headers.set("Vary", "Accept");
        if (wantMd) {
          headers.set("Content-Type", "text/markdown; charset=utf-8");
          headers.set(
            "Link",
            '</blog>; rel="canonical", </blog/rss.xml>; rel="alternate"; type="application/rss+xml"'
          );
          for (const [k, v] of Object.entries(CORS_HEADERS)) headers.set(k, v);
        } else {
          headers.set(
            "Link",
            '</blog/index.md>; rel="alternate"; type="text/markdown", </blog/rss.xml>; rel="alternate"; type="application/rss+xml"'
          );
        }
        return new Response(assetRes.body, {
          status: assetRes.status,
          statusText: assetRes.statusText,
          headers,
        });
      }
      return new Response("Not Found", { status: 404 });
    }

    const blogSlugMatch = pathname.match(/^\/blog\/([a-z0-9-]+?)(\.md)?\/?$/);
    if (blogSlugMatch && method === "GET") {
      const slug = blogSlugMatch[1];
      const explicitMd = Boolean(blogSlugMatch[2]);
      if (!BLOG_POST_SLUGS.has(slug)) {
        return new Response("Not Found", { status: 404 });
      }
      const wantMd = explicitMd || prefersMarkdown(request);
      if (env.ASSETS && typeof env.ASSETS.fetch === "function") {
        const targetPath = wantMd ? `/blog/${slug}.md` : `/blog/${slug}.html`;
        const assetUrl = new URL(targetPath, url.origin);
        const assetRes = await env.ASSETS.fetch(new Request(assetUrl.toString(), request));
        const headers = new Headers(assetRes.headers);
        headers.set("Vary", "Accept");
        if (wantMd) {
          headers.set("Content-Type", "text/markdown; charset=utf-8");
          headers.set("Link", `</blog/${slug}>; rel="canonical"`);
          for (const [k, v] of Object.entries(CORS_HEADERS)) headers.set(k, v);
        } else {
          headers.set("Link", `</blog/${slug}.md>; rel="alternate"; type="text/markdown"`);
        }
        return new Response(assetRes.body, {
          status: assetRes.status,
          statusText: assetRes.statusText,
          headers,
        });
      }
      return new Response("Not Found", { status: 404 });
    }

    if (pathname === "/" && method === "GET") {
      if (prefersMarkdown(request)) {
        const pricing = getPricingConfig(env);
        return new Response(buildLlmsTxt(pricing.publicBaseUrl), {
          status: 200,
          headers: {
            "Content-Type": "text/markdown; charset=utf-8",
            Vary: "Accept",
            ...CORS_HEADERS,
          },
        });
      }
      const htmlRes = await env.ASSETS.fetch(new Request(new URL("/index.html", url.origin).toString(), request));
      const nextHeaders = new Headers(htmlRes.headers);
      nextHeaders.set(
        "Link",
        '</llms.txt>; rel="alternate"; type="text/markdown", </llms-full.txt>; rel="alternate"; type="text/markdown", </SKILL.md>; rel="describedby"; type="text/markdown", </.well-known/mcp/server-card.json>; rel="describedby"; type="application/json", </.well-known/agent-card.json>; rel="describedby"; type="application/json"'
      );
      nextHeaders.set("Vary", "Accept");
      return new Response(htmlRes.body, { status: htmlRes.status, statusText: htmlRes.statusText, headers: nextHeaders });
    }

    if (pathname === "/app" || pathname === "/app/") {
      const appUrl = new URL("/app.html", url.origin);
      return env.ASSETS.fetch(new Request(appUrl.toString(), request));
    }

    if (pathname === "/docs" || pathname === "/docs/") {
      if (prefersMarkdown(request)) {
        const pricing = getPricingConfig(env);
        return new Response(buildLlmsTxt(pricing.publicBaseUrl), {
          status: 200,
          headers: {
            "Content-Type": "text/markdown; charset=utf-8",
            Vary: "Accept",
            Link: '</docs>; rel="canonical"',
            ...CORS_HEADERS,
          },
        });
      }
      const pageUrl = new URL("/docs.html", url.origin);
      const htmlRes = await env.ASSETS.fetch(new Request(pageUrl.toString(), request));
      const headers = new Headers(htmlRes.headers);
      headers.set("Vary", "Accept");
      headers.set("Link", '</llms.txt>; rel="alternate"; type="text/markdown"');
      return new Response(htmlRes.body, { status: htmlRes.status, statusText: htmlRes.statusText, headers });
    }

    if (
      (pathname === "/benchmarks" || pathname === "/benchmarks/" || pathname === "/benchmarks/index.md") &&
      method === "GET"
    ) {
      const wantMd = pathname === "/benchmarks/index.md" || prefersMarkdown(request);
      const targetPath = wantMd ? "/benchmarks/index.md" : "/benchmarks/index.html";
      const assetRes = await env.ASSETS.fetch(new Request(new URL(targetPath, url.origin).toString(), request));
      const headers = new Headers(assetRes.headers);
      headers.set("Vary", "Accept");
      if (wantMd) {
        headers.set("Content-Type", "text/markdown; charset=utf-8");
        headers.set("Link", '</benchmarks>; rel="canonical", </benchmarks/data.json>; rel="alternate"; type="application/json"');
        for (const [k, v] of Object.entries(CORS_HEADERS)) headers.set(k, v);
      } else {
        headers.set("Link", '</benchmarks/index.md>; rel="alternate"; type="text/markdown", </benchmarks/data.json>; rel="alternate"; type="application/json"');
      }
      return new Response(assetRes.body, { status: assetRes.status, statusText: assetRes.statusText, headers });
    }

    if (pathname === "/benchmarks/data.json" && method === "GET") {
      const assetRes = await env.ASSETS.fetch(new Request(new URL("/benchmarks/data.json", url.origin).toString(), request));
      const headers = new Headers(assetRes.headers);
      headers.set("Content-Type", "application/json; charset=utf-8");
      for (const [k, v] of Object.entries(CORS_HEADERS)) headers.set(k, v);
      return new Response(assetRes.body, { status: assetRes.status, statusText: assetRes.statusText, headers });
    }

    if (pathname === "/tools/slop-checker" || pathname === "/tools/slop-checker/") {
      const pageUrl = new URL("/tools/slop-checker/index.html", url.origin);
      return env.ASSETS.fetch(new Request(pageUrl.toString(), request));
    }

    if (
      pathname === "/tools/prompt-vs-finetune-calculator" ||
      pathname === "/tools/prompt-vs-finetune-calculator/"
    ) {
      const pageUrl = new URL("/tools/prompt-vs-finetune-calculator/index.html", url.origin);
      return env.ASSETS.fetch(new Request(pageUrl.toString(), request));
    }

    if (pathname === "/support" || pathname === "/support/") {
      const pageUrl = new URL("/support.html", url.origin);
      return env.ASSETS.fetch(new Request(pageUrl.toString(), request));
    }

    if (pathname === "/privacy" || pathname === "/privacy/") {
      const pageUrl = new URL("/privacy.html", url.origin);
      return env.ASSETS.fetch(new Request(pageUrl.toString(), request));
    }

    if (pathname === "/terms" || pathname === "/terms/") {
      const pageUrl = new URL("/terms.html", url.origin);
      return env.ASSETS.fetch(new Request(pageUrl.toString(), request));
    }

    // Return clean 404 JSON for unknown /api/*, /v1/*, /oauth/*, or /internal/* paths
    if (
      pathname.startsWith("/api/") ||
      pathname.startsWith("/v1/") ||
      pathname.startsWith("/oauth/") ||
      pathname.startsWith("/internal/")
    ) {
      return jsonResponse({ ok: false, error: `Route not found: ${method} ${pathname}` }, 404);
    }

    return env.ASSETS.fetch(request);
}
