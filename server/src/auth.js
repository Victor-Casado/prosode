/**
 * Prosode Authentication & Cryptography Helpers (Pure Web Crypto API)
 *
 * Supports:
 *  - API keys (`Authorization: Bearer prs_live_...` -> SHA-256 lookup in D1)
 *  - OAuth 2.1 access tokens (`Authorization: Bearer prs_oauth_...` -> SHA-256 lookup in D1)
 *  - Clerk session JWTs (`RS256` JWKS signature verification + auto-provisioning in D1)
 *  - Internal service webhook secrets (`PROSODE_INTERNAL_SECRET`, constant-time compare)
 */

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

// In-isolate JWKS cache (5 minutes TTL)
const jwksCache = new Map();
const JWKS_TTL_MS = 5 * 60 * 1000;

export function toHex(bytes) {
  const arr = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  let out = "";
  for (let i = 0; i < arr.length; i++) {
    out += arr[i].toString(16).padStart(2, "0");
  }
  return out;
}

export async function sha256Hex(input) {
  const data = textEncoder.encode(String(input));
  const digest = await crypto.subtle.digest("SHA-256", data);
  return toHex(digest);
}

export function generateId(prefix) {
  const bytes = new Uint8Array(12);
  crypto.getRandomValues(bytes);
  return `${prefix}_${toHex(bytes)}`;
}

export async function generateApiKey() {
  const bytes = new Uint8Array(24);
  crypto.getRandomValues(bytes);
  const secretPart = toHex(bytes);
  const plaintext = `prs_live_${secretPart}`;
  const prefix = plaintext.slice(0, 16);
  const hash = await sha256Hex(plaintext);
  return { plaintext, prefix, hash };
}

/**
 * Constant-time string comparison via SHA-256 fixed-length digests.
 */
export async function constantTimeEqual(a, b) {
  if (typeof a !== "string" || typeof b !== "string") return false;
  const [da, db] = await Promise.all([
    crypto.subtle.digest("SHA-256", textEncoder.encode(a)),
    crypto.subtle.digest("SHA-256", textEncoder.encode(b)),
  ]);
  const ua = new Uint8Array(da);
  const ub = new Uint8Array(db);
  let diff = 0;
  for (let i = 0; i < ua.length; i++) {
    diff |= ua[i] ^ ub[i];
  }
  return diff === 0 && a.length === b.length;
}

export function extractBearerToken(request) {
  const auth = request.headers.get("authorization") || "";
  if (/^bearer\s+/i.test(auth)) {
    return auth.replace(/^bearer\s+/i, "").trim();
  }
  const xKey = request.headers.get("x-api-key") || "";
  if (xKey.trim()) return xKey.trim();
  return null;
}

/**
 * Verify internal webhook / GPU callback auth.
 * Accepts EITHER:
 *  1. `Authorization: Bearer <PROSODE_INTERNAL_SECRET>` or `X-Prosode-Secret`
 *  2. Daytona training job HMAC-SHA256 webhook signature:
 *     `X-Prosode-Signature: sha256=<hex>` over `${X-Prosode-Timestamp}.${rawBody}`
 *     signed with `PROSODE_WEBHOOK_SECRET` (falling back to `PROSODE_INTERNAL_SECRET`).
 */
export async function verifyInternalSecret(request, env, rawBody = null) {
  const internalSecret = (env.PROSODE_INTERNAL_SECRET || "").trim();
  const webhookSecret = (env.PROSODE_WEBHOOK_SECRET || internalSecret).trim();

  if (!internalSecret && !webhookSecret) {
    return { ok: false, status: 503, error: "Internal webhook secret not configured yet" };
  }

  // Option 1: Direct Bearer / X-Prosode-Secret
  const provided =
    extractBearerToken(request) ||
    (request.headers.get("x-prosode-secret") || "").trim();
  if (provided && internalSecret && (await constantTimeEqual(provided, internalSecret))) {
    return { ok: true, mode: "bearer" };
  }

  // Option 2: Daytona HMAC-SHA256 X-Prosode-Signature
  const sigHeader = (request.headers.get("x-prosode-signature") || "").trim();
  const tsHeader = (request.headers.get("x-prosode-timestamp") || "").trim();
  if (sigHeader && tsHeader && webhookSecret && typeof rawBody === "string") {
    const tsNum = Number(tsHeader);
    const nowSec = Math.floor(Date.now() / 1000);
    if (!Number.isFinite(tsNum) || Math.abs(nowSec - tsNum) > 600) {
      return { ok: false, status: 401, error: "Stale webhook timestamp" };
    }
    const key = await crypto.subtle.importKey(
      "raw",
      textEncoder.encode(webhookSecret),
      { name: "HMAC", hash: "SHA-256" },
      false,
      ["sign"]
    );
    const mac = await crypto.subtle.sign(
      "HMAC",
      key,
      textEncoder.encode(`${tsHeader}.${rawBody}`)
    );
    const expectedSig = `sha256=${toHex(mac)}`;
    if (await constantTimeEqual(sigHeader, expectedSig)) {
      return { ok: true, mode: "hmac" };
    }
    return { ok: false, status: 401, error: "Invalid webhook HMAC signature" };
  }

  if (!provided && !sigHeader) {
    return { ok: false, status: 401, error: "Missing internal authorization or webhook signature" };
  }
  return { ok: false, status: 401, error: "Invalid internal secret" };
}

/**
 * Authenticate a `prs_oauth_...` OAuth 2.1 access token via SHA-256 lookup in D1.
 */
export async function authenticateOAuthToken(token, env, ctx) {
  if (!token || !token.startsWith("prs_oauth_")) {
    return { ok: false, status: 401, error: "Invalid OAuth token format" };
  }

  const tokenHash = await sha256Hex(token);
  const row = await env.DB.prepare(
    `SELECT
       t.id AS oauth_token_id,
       t.client_id AS client_id,
       t.scope AS scope,
       t.expires_at AS expires_at,
       c.client_name AS oauth_client_name,
       c.redirect_uris_json AS oauth_redirect_uris_json,
       u.id AS user_id,
       u.clerk_user_id,
       u.email,
       u.stripe_customer_id,
       u.free_voice_used,
       u.credit_balance_micros,
       u.created_at
     FROM oauth_tokens t
     JOIN users u ON u.id = t.user_id
     LEFT JOIN oauth_clients c ON c.client_id = t.client_id
     WHERE t.token_hash = ? AND t.revoked_at IS NULL
     LIMIT 1`
  )
    .bind(tokenHash)
    .first();

  if (!row) {
    return { ok: false, status: 401, error: "Invalid or revoked OAuth token" };
  }

  if (row.expires_at && new Date(row.expires_at).getTime() <= Date.now()) {
    return { ok: false, status: 401, error: "OAuth access token expired" };
  }

  const touchPromise = env.DB.prepare(
    `UPDATE oauth_tokens SET last_used_at = datetime('now') WHERE id = ?`
  )
    .bind(row.oauth_token_id)
    .run();
  if (ctx && typeof ctx.waitUntil === "function") {
    ctx.waitUntil(touchPromise);
  } else {
    await touchPromise;
  }

  return {
    ok: true,
    authType: "oauth",
    auth_type: "oauth",
    key_id: `oauth:${row.client_id}`,
    apiKey: null,
    oauth: {
      id: row.oauth_token_id,
      client_id: row.client_id,
      client_name: row.oauth_client_name || null,
      redirect_uris_json: row.oauth_redirect_uris_json || null,
      scope: row.scope,
    },
    user: {
      id: row.user_id,
      clerk_user_id: row.clerk_user_id,
      email: row.email,
      stripe_customer_id: row.stripe_customer_id,
      free_voice_used: Number(row.free_voice_used || 0),
      credit_balance_micros: Number(row.credit_balance_micros || 0),
      created_at: row.created_at,
    },
  };
}

/**
 * Authenticate a `prs_live_...` API key or `prs_oauth_...` OAuth token via SHA-256 lookup in D1.
 */
export async function authenticateApiKey(token, env, ctx) {
  if (token && token.startsWith("prs_oauth_")) {
    return authenticateOAuthToken(token, env, ctx);
  }

  if (!token || (!token.startsWith("prs_live_") && !token.startsWith("prs_test_"))) {
    return { ok: false, status: 401, error: "Invalid API key format" };
  }

  const keyHash = await sha256Hex(token);
  const row = await env.DB.prepare(
    `SELECT
       k.id AS api_key_id,
       k.name AS api_key_name,
       k.key_prefix AS api_key_prefix,
       u.id AS user_id,
       u.clerk_user_id,
       u.email,
       u.stripe_customer_id,
       u.free_voice_used,
       u.credit_balance_micros,
       u.created_at
     FROM api_keys k
     JOIN users u ON u.id = k.user_id
     WHERE k.key_hash = ? AND k.revoked_at IS NULL
     LIMIT 1`
  )
    .bind(keyHash)
    .first();

  if (!row) {
    return { ok: false, status: 401, error: "Invalid or revoked API key" };
  }

  const touchPromise = env.DB.prepare(
    `UPDATE api_keys SET last_used_at = datetime('now') WHERE id = ?`
  )
    .bind(row.api_key_id)
    .run();
  if (ctx && typeof ctx.waitUntil === "function") {
    ctx.waitUntil(touchPromise);
  } else {
    await touchPromise;
  }

  return {
    ok: true,
    authType: "api_key",
    auth_type: "api_key",
    key_id: row.api_key_id,
    apiKey: {
      id: row.api_key_id,
      name: row.api_key_name,
      prefix: row.api_key_prefix,
    },
    user: {
      id: row.user_id,
      clerk_user_id: row.clerk_user_id,
      email: row.email,
      stripe_customer_id: row.stripe_customer_id,
      free_voice_used: Number(row.free_voice_used || 0),
      credit_balance_micros: Number(row.credit_balance_micros || 0),
      created_at: row.created_at,
    },
  };
}

function base64UrlToUint8Array(b64url) {
  const padded = b64url.replace(/-/g, "+").replace(/_/g, "/") + "===".slice((b64url.length + 3) % 4);
  const bin = atob(padded);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  return bytes;
}

function decodeJwtSegment(segment) {
  const bytes = base64UrlToUint8Array(segment);
  return JSON.parse(textDecoder.decode(bytes));
}

async function fetchJwks(jwksUrl, forceRefresh = false) {
  const now = Date.now();
  const cached = jwksCache.get(jwksUrl);
  if (!forceRefresh && cached && cached.expiresAt > now) {
    return cached.keys;
  }
  const res = await fetch(jwksUrl, {
    headers: { Accept: "application/json" },
  });
  if (!res.ok) {
    throw new Error(`Failed to fetch Clerk JWKS (${res.status})`);
  }
  const data = await res.json();
  const keys = Array.isArray(data?.keys) ? data.keys : [];
  jwksCache.set(jwksUrl, { keys, expiresAt: now + JWKS_TTL_MS });
  return keys;
}

async function fetchClerkUserEmail(clerkUserId, env) {
  if (!env.CLERK_SECRET_KEY) return null;
  try {
    const res = await fetch(`https://api.clerk.com/v1/users/${encodeURIComponent(clerkUserId)}`, {
      headers: {
        Authorization: `Bearer ${env.CLERK_SECRET_KEY}`,
        Accept: "application/json",
      },
    });
    if (!res.ok) return null;
    const data = await res.json();
    const primaryId = data?.primary_email_address_id;
    const list = Array.isArray(data?.email_addresses) ? data.email_addresses : [];
    const primary = list.find((e) => e.id === primaryId) || list[0];
    return primary?.email_address || null;
  } catch {
    return null;
  }
}

/**
 * Verify a Clerk RS256 session JWT and auto-provision the user row in D1.
 */
export async function verifyClerkJwt(token, env) {
  const issuer = (env.CLERK_ISSUER || "").replace(/\/+$/, "");
  const jwksUrl = env.CLERK_JWKS_URL || (issuer ? `${issuer}/.well-known/jwks.json` : "");

  if (!jwksUrl) {
    return { ok: false, status: 503, error: "Auth not configured yet" };
  }

  const parts = String(token || "").split(".");
  if (parts.length !== 3) {
    return { ok: false, status: 401, error: "Malformed session token" };
  }

  let header;
  let payload;
  try {
    header = decodeJwtSegment(parts[0]);
    payload = decodeJwtSegment(parts[1]);
  } catch {
    return { ok: false, status: 401, error: "Invalid JWT encoding" };
  }

  if (header.alg !== "RS256") {
    return { ok: false, status: 401, error: `Unsupported JWT algorithm: ${header.alg}` };
  }

  const nowSec = Math.floor(Date.now() / 1000);
  if (typeof payload.exp === "number" && payload.exp < nowSec - 15) {
    return { ok: false, status: 401, error: "Session token expired" };
  }
  if (typeof payload.nbf === "number" && payload.nbf > nowSec + 30) {
    return { ok: false, status: 401, error: "Session token not yet valid" };
  }
  if (issuer && payload.iss && payload.iss.replace(/\/+$/, "") !== issuer) {
    return { ok: false, status: 401, error: "Invalid JWT issuer" };
  }
  if (!payload.sub) {
    return { ok: false, status: 401, error: "JWT missing subject" };
  }

  let keys;
  try {
    keys = await fetchJwks(jwksUrl, false);
  } catch (err) {
    return { ok: false, status: 503, error: err.message || "Unable to verify session token" };
  }

  let jwk = header.kid ? keys.find((k) => k.kid === header.kid) : keys[0];
  if (!jwk && header.kid) {
    try {
      keys = await fetchJwks(jwksUrl, true);
      jwk = keys.find((k) => k.kid === header.kid);
    } catch {
      jwk = null;
    }
  }
  if (!jwk) {
    return { ok: false, status: 401, error: "Signing key not found in JWKS" };
  }

  let verified = false;
  try {
    const key = await crypto.subtle.importKey(
      "jwk",
      jwk,
      { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" },
      false,
      ["verify"]
    );
    const sigBytes = base64UrlToUint8Array(parts[2]);
    const signingInput = textEncoder.encode(`${parts[0]}.${parts[1]}`);
    verified = await crypto.subtle.verify("RSASSA-PKCS1-v1_5", key, sigBytes, signingInput);
  } catch {
    verified = false;
  }

  if (!verified) {
    return { ok: false, status: 401, error: "Invalid JWT signature" };
  }

  // Auto-provision user row in D1
  const clerkUserId = String(payload.sub);
  let email =
    payload.email ||
    payload.primary_email_address ||
    (Array.isArray(payload.emails) ? payload.emails[0] : null) ||
    null;

  let user = await env.DB.prepare(
    `SELECT id, clerk_user_id, email, stripe_customer_id, free_voice_used, credit_balance_micros, created_at
     FROM users WHERE clerk_user_id = ? LIMIT 1`
  )
    .bind(clerkUserId)
    .first();

  if (!user) {
    if (!email) {
      email = await fetchClerkUserEmail(clerkUserId, env);
    }
    const newId = generateId("usr");
    const starterMicros = Number(env.STARTER_CREDIT_MICROS || 1_000_000); // $1.00 free starter drafting credits
    await env.DB.prepare(
      `INSERT OR IGNORE INTO users (id, clerk_user_id, email, credit_balance_micros) VALUES (?, ?, ?, ?)`
    )
      .bind(newId, clerkUserId, email, starterMicros)
      .run();

    user = await env.DB.prepare(
      `SELECT id, clerk_user_id, email, stripe_customer_id, free_voice_used, credit_balance_micros, created_at
       FROM users WHERE clerk_user_id = ? LIMIT 1`
    )
      .bind(clerkUserId)
      .first();
  } else if (!user.email && email) {
    await env.DB.prepare(`UPDATE users SET email = ? WHERE id = ?`)
      .bind(email, user.id)
      .run();
    user.email = email;
  }

  return {
    ok: true,
    authType: "clerk",
    claims: payload,
    apiKey: null,
    user: {
      id: user.id,
      clerk_user_id: user.clerk_user_id,
      email: user.email,
      stripe_customer_id: user.stripe_customer_id,
      free_voice_used: Number(user.free_voice_used || 0),
      credit_balance_micros: Number(user.credit_balance_micros || 0),
      created_at: user.created_at,
    },
  };
}

/**
 * Unified request authentication supporting API keys and/or Clerk JWTs.
 */
export async function authenticateRequest(request, env, options = {}) {
  const { allowApiKey = true, allowClerk = true, ctx = null } = options;
  const token = extractBearerToken(request);

  if (!token) {
    if (allowClerk && !allowApiKey && !env.CLERK_JWKS_URL && !env.CLERK_ISSUER) {
      return { ok: false, status: 503, error: "Auth not configured yet" };
    }
    return {
      ok: false,
      status: 401,
      error: "Missing Authorization header (Bearer token or API key required)",
    };
  }

  if (token.startsWith("prs_")) {
    if (!allowApiKey) {
      return { ok: false, status: 403, error: "This endpoint requires a signed-in user session" };
    }
    return authenticateApiKey(token, env, ctx);
  }

  if (!allowClerk) {
    return { ok: false, status: 401, error: "API key (prs_live_...) or OAuth token (prs_oauth_...) required" };
  }

  return verifyClerkJwt(token, env);
}
