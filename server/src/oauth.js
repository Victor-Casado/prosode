/**
 * Prosode Standard MCP Browser OAuth 2.1 + PKCE (S256)
 *
 * Implements:
 *  - RFC 9728: OAuth 2.0 Protected Resource Metadata
 *  - RFC 8414: OAuth 2.0 Authorization Server Metadata (+ OpenID alias)
 *  - RFC 7591: OAuth 2.0 Dynamic Client Registration (DCR)
 *  - OAuth 2.1 Authorization Code + strict PKCE S256
 *  - Refresh token rotation & RFC 7009 token revocation
 */

import { constantTimeEqual, generateId, sha256Hex, toHex } from "./auth.js";

const textEncoder = new TextEncoder();

export const OAUTH_SCOPES = [
  "mcp:tools",
  "voices:read",
  "voices:write",
  "draft:write",
  "offline_access",
];

export const DEFAULT_OAUTH_SCOPE = OAUTH_SCOPES.join(" ");
export const ACCESS_TOKEN_TTL_SEC = 30 * 24 * 60 * 60; // 30 days (2592000s)
export const REFRESH_TOKEN_TTL_SEC = 90 * 24 * 60 * 60; // 90 days (7776000s)
export const AUTH_CODE_TTL_SEC = 10 * 60; // 10 minutes (600s)

const DISALLOWED_CUSTOM_SCHEMES = new Set([
  "javascript:",
  "data:",
  "vbscript:",
  "file:",
  "blob:",
  "about:",
  "mailto:",
  "tel:",
]);

const MAX_OAUTH_BODY_BYTES = 256 * 1024;

function randomSecretHex(byteLen = 24) {
  const bytes = new Uint8Array(byteLen);
  crypto.getRandomValues(bytes);
  return toHex(bytes);
}

function bytesToBase64Url(bytes) {
  const arr = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  let bin = "";
  for (let i = 0; i < arr.length; i += 1) {
    bin += String.fromCharCode(arr[i]);
  }
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

export async function computePkceS256(verifier) {
  const digest = await crypto.subtle.digest("SHA-256", textEncoder.encode(String(verifier || "")));
  return bytesToBase64Url(new Uint8Array(digest));
}

export function buildProtectedResourceMetadata(baseUrl) {
  const base = String(baseUrl || "https://prosode.dev").replace(/\/+$/, "");
  return {
    resource: `${base}/v1/mcp`,
    authorization_servers: [base],
    bearer_methods_supported: ["header"],
    scopes_supported: [...OAUTH_SCOPES],
  };
}

export function buildAuthorizationServerMetadata(baseUrl) {
  const base = String(baseUrl || "https://prosode.dev").replace(/\/+$/, "");
  return {
    issuer: base,
    authorization_endpoint: `${base}/oauth/authorize`,
    token_endpoint: `${base}/oauth/token`,
    registration_endpoint: `${base}/oauth/register`,
    revocation_endpoint: `${base}/oauth/revoke`,
    response_types_supported: ["code"],
    grant_types_supported: ["authorization_code", "refresh_token"],
    code_challenge_methods_supported: ["S256"],
    token_endpoint_auth_methods_supported: ["none", "client_secret_post"],
    client_id_metadata_document_supported: true,
    scopes_supported: [...OAUTH_SCOPES],
  };
}

export function buildWwwAuthenticateHeader(baseUrl, scope = "mcp:tools") {
  const base = String(baseUrl || "https://prosode.dev").replace(/\/+$/, "");
  return `Bearer realm="prosode", resource_metadata="${base}/.well-known/oauth-protected-resource", scope="${scope}"`;
}

export function isValidRedirectUri(rawUri) {
  if (typeof rawUri !== "string") return false;
  const trimmed = rawUri.trim();
  if (!trimmed || trimmed.length > 2048 || trimmed.includes("#")) return false;

  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    return false;
  }

  const proto = parsed.protocol.toLowerCase();
  if (proto === "https:") {
    return Boolean(parsed.hostname);
  }
  if (proto === "http:") {
    const host = parsed.hostname.toLowerCase();
    return host === "localhost" || host === "127.0.0.1" || host === "[::1]" || host === "::1";
  }
  if (/^[a-z][a-z0-9+.-]*:$/.test(proto) && !DISALLOWED_CUSTOM_SCHEMES.has(proto)) {
    return true;
  }
  return false;
}

export async function readOAuthRequestBody(request) {
  const lenHdr = Number(request.headers.get("content-length") || 0);
  if (lenHdr > MAX_OAUTH_BODY_BYTES) {
    return { ok: false, status: 413, error: "invalid_request", error_description: "Request body too large." };
  }
  let raw = "";
  try {
    raw = await request.text();
  } catch {
    return { ok: false, status: 400, error: "invalid_request", error_description: "Could not read request body." };
  }
  if (raw.length > MAX_OAUTH_BODY_BYTES) {
    return { ok: false, status: 413, error: "invalid_request", error_description: "Request body too large." };
  }

  const contentType = String(request.headers.get("content-type") || "").toLowerCase();
  if (contentType.includes("application/x-www-form-urlencoded")) {
    const params = new URLSearchParams(raw);
    const data = {};
    for (const [k, v] of params.entries()) {
      data[k] = v;
    }
    return { ok: true, data };
  }

  if (contentType.includes("application/json")) {
    try {
      const data = JSON.parse(raw || "{}");
      if (!data || typeof data !== "object" || Array.isArray(data)) {
        return { ok: false, status: 400, error: "invalid_request", error_description: "JSON body must be an object." };
      }
      return { ok: true, data };
    } catch {
      return { ok: false, status: 400, error: "invalid_request", error_description: "Invalid JSON body." };
    }
  }

  const trimmed = raw.trim();
  if (!trimmed) return { ok: true, data: {} };
  if (trimmed.startsWith("{")) {
    try {
      const data = JSON.parse(trimmed);
      if (data && typeof data === "object" && !Array.isArray(data)) {
        return { ok: true, data };
      }
    } catch {
      // fall through to urlencoded parsing
    }
  }
  const params = new URLSearchParams(trimmed);
  const data = {};
  for (const [k, v] of params.entries()) {
    data[k] = v;
  }
  return { ok: true, data };
}

function normalizeRequestedScope(rawScope) {
  const parts = String(rawScope || "")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
  if (parts.length === 0) return DEFAULT_OAUTH_SCOPE;
  const allowed = new Set(OAUTH_SCOPES);
  const filtered = [...new Set(parts.filter((p) => allowed.has(p)))];
  return filtered.length > 0 ? filtered.join(" ") : "mcp:tools";
}

function safeParseArray(str) {
  try {
    const parsed = JSON.parse(str || "[]");
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export async function handleOAuthRegister(request, env) {
  const parsed = await readOAuthRequestBody(request);
  if (!parsed.ok) {
    return {
      status: parsed.status || 400,
      body: { error: parsed.error, error_description: parsed.error_description },
    };
  }

  const body = parsed.data || {};
  const rawUris = body.redirect_uris;
  if (!Array.isArray(rawUris) || rawUris.length === 0 || rawUris.length > 20) {
    return {
      status: 400,
      body: {
        error: "invalid_redirect_uri",
        error_description: "redirect_uris must be a non-empty array of valid URIs (max 20).",
      },
    };
  }

  const redirectUris = [];
  for (const item of rawUris) {
    if (!isValidRedirectUri(item)) {
      return {
        status: 400,
        body: {
          error: "invalid_redirect_uri",
          error_description: `Invalid redirect_uri: ${String(item || "").slice(0, 120)}`,
        },
      };
    }
    redirectUris.push(item.trim());
  }

  const clientName = String(body.client_name || "MCP Agent").trim().slice(0, 120) || "MCP Agent";
  const supportedGrants = new Set(["authorization_code", "refresh_token"]);
  const grantTypes =
    Array.isArray(body.grant_types) && body.grant_types.length > 0
      ? [...new Set(body.grant_types.filter((g) => supportedGrants.has(String(g))))]
      : ["authorization_code", "refresh_token"];
  if (grantTypes.length === 0) grantTypes.push("authorization_code");

  const responseTypes =
    Array.isArray(body.response_types) && body.response_types.includes("code")
      ? ["code"]
      : ["code"];

  const scope = normalizeRequestedScope(body.scope);
  const clientId = generateId("prs_cli");
  const authMethod = "none";

  await env.DB.prepare(
    `INSERT INTO oauth_clients
       (client_id, client_name, redirect_uris_json, grant_types_json, response_types_json, token_endpoint_auth_method, scope)
     VALUES (?, ?, ?, ?, ?, ?, ?)`
  )
    .bind(
      clientId,
      clientName,
      JSON.stringify(redirectUris),
      JSON.stringify(grantTypes),
      JSON.stringify(responseTypes),
      authMethod,
      scope
    )
    .run();

  return {
    status: 201,
    body: {
      client_id: clientId,
      client_name: clientName,
      redirect_uris: redirectUris,
      grant_types: grantTypes,
      response_types: responseTypes,
      token_endpoint_auth_method: authMethod,
      scope,
      client_id_issued_at: Math.floor(Date.now() / 1000),
    },
  };
}

function isValidCimdClientId(rawId) {
  if (typeof rawId !== "string" || rawId.length > 512) return false;
  let parsed;
  try {
    parsed = new URL(rawId);
  } catch {
    return false;
  }
  if (parsed.protocol !== "https:") return false;
  if (!parsed.pathname || parsed.pathname === "/") return false;
  if (parsed.username || parsed.password || parsed.hash) return false;
  const host = parsed.hostname.toLowerCase();
  if (
    !host ||
    host === "localhost" ||
    host.endsWith(".local") ||
    host.endsWith(".internal") ||
    /^\d{1,3}(\.\d{1,3}){3}$/.test(host) ||
    host.includes(":")
  ) {
    return false;
  }
  return true;
}

async function fetchAndCacheCimdClient(env, clientId) {
  if (!isValidCimdClientId(clientId)) return null;
  let resp;
  try {
    resp = await fetch(clientId, {
      method: "GET",
      headers: { Accept: "application/json" },
      redirect: "follow",
    });
  } catch {
    return null;
  }
  if (!resp || !resp.ok) return null;
  let rawText = "";
  try {
    rawText = await resp.text();
  } catch {
    return null;
  }
  if (!rawText || rawText.length > 65536) return null;
  let doc;
  try {
    doc = JSON.parse(rawText);
  } catch {
    return null;
  }
  if (!doc || typeof doc !== "object" || doc.client_id !== clientId) return null;
  const rawUris = doc.redirect_uris;
  if (!Array.isArray(rawUris) || rawUris.length === 0 || rawUris.length > 20) return null;
  const redirectUris = [];
  for (const u of rawUris) {
    if (!isValidRedirectUri(u)) return null;
    redirectUris.push(u.trim());
  }
  const clientName = String(doc.client_name || new URL(clientId).hostname).trim().slice(0, 120) || "MCP Client";
  const supportedGrants = new Set(["authorization_code", "refresh_token"]);
  const grantTypes =
    Array.isArray(doc.grant_types) && doc.grant_types.length > 0
      ? [...new Set(doc.grant_types.filter((g) => supportedGrants.has(String(g))))]
      : ["authorization_code", "refresh_token"];
  if (grantTypes.length === 0) grantTypes.push("authorization_code");
  const responseTypes = ["code"];
  const authMethod = doc.token_endpoint_auth_method === "client_secret_post" ? "client_secret_post" : "none";
  const scope = normalizeRequestedScope(doc.scope);

  try {
    await env.DB.prepare(
      `INSERT INTO oauth_clients
         (client_id, client_name, redirect_uris_json, grant_types_json, response_types_json, token_endpoint_auth_method, scope)
       VALUES (?, ?, ?, ?, ?, ?, ?)
       ON CONFLICT(client_id) DO UPDATE SET
         client_name = excluded.client_name,
         redirect_uris_json = excluded.redirect_uris_json,
         grant_types_json = excluded.grant_types_json,
         response_types_json = excluded.response_types_json,
         scope = excluded.scope`
    )
      .bind(
        clientId,
        clientName,
        JSON.stringify(redirectUris),
        JSON.stringify(grantTypes),
        JSON.stringify(responseTypes),
        authMethod,
        scope
      )
      .run();
  } catch {
    // non-fatal if cache insert races
  }

  return {
    client_id: clientId,
    client_name: clientName,
    redirect_uris: redirectUris,
    grant_types: grantTypes,
    response_types: responseTypes,
    token_endpoint_auth_method: authMethod,
    scope,
    created_at: new Date().toISOString(),
  };
}

export async function getOAuthClient(env, clientId) {
  const id = String(clientId || "").trim();
  if (!id) return null;
  const row = await env.DB.prepare(
    `SELECT client_id, client_name, redirect_uris_json, grant_types_json,
            response_types_json, token_endpoint_auth_method, scope, created_at
     FROM oauth_clients
     WHERE client_id = ?
     LIMIT 1`
  )
    .bind(id)
    .first();
  if (row) {
    return {
      client_id: row.client_id,
      client_name: row.client_name,
      redirect_uris: safeParseArray(row.redirect_uris_json),
      grant_types: safeParseArray(row.grant_types_json),
      response_types: safeParseArray(row.response_types_json),
      token_endpoint_auth_method: row.token_endpoint_auth_method || "none",
      scope: row.scope || DEFAULT_OAUTH_SCOPE,
      created_at: row.created_at,
    };
  }
  if (id.startsWith("https://")) {
    return fetchAndCacheCimdClient(env, id);
  }
  return null;
}

export async function validateAuthorizeParams(params, env) {
  const responseType = String(params.response_type || "").trim();
  const clientId = String(params.client_id || "").trim();
  const redirectUri = String(params.redirect_uri || "").trim();
  const codeChallenge = String(params.code_challenge || "").trim();
  const codeChallengeMethod = String(params.code_challenge_method || "").trim();
  const state = params.state != null ? String(params.state).slice(0, 8192) : "";
  const scope = normalizeRequestedScope(params.scope);
  const resource = params.resource ? String(params.resource).trim().slice(0, 2048) : null;

  if (responseType !== "code") {
    return {
      ok: false,
      error: "unsupported_response_type",
      error_description: "response_type must be 'code'.",
    };
  }
  if (!clientId) {
    return {
      ok: false,
      error: "invalid_request",
      error_description: "Missing client_id.",
    };
  }
  const client = await getOAuthClient(env, clientId);
  if (!client) {
    return {
      ok: false,
      error: "invalid_client",
      error_description: "Unknown OAuth client_id. Register via POST /oauth/register first.",
    };
  }
  if (!redirectUri || !client.redirect_uris.includes(redirectUri)) {
    return {
      ok: false,
      error: "invalid_redirect_uri",
      error_description: "redirect_uri does not match a registered URI for this client.",
    };
  }
  if (!codeChallenge || !/^[A-Za-z0-9_-]{43,128}$/.test(codeChallenge)) {
    return {
      ok: false,
      error: "invalid_request",
      error_description: "Missing or malformed PKCE code_challenge.",
    };
  }
  if (codeChallengeMethod !== "S256") {
    return {
      ok: false,
      error: "invalid_request",
      error_description: "code_challenge_method must be 'S256' (OAuth 2.1 strict PKCE).",
    };
  }

  return {
    ok: true,
    client,
    redirect_uri: redirectUri,
    code_challenge: codeChallenge,
    code_challenge_method: "S256",
    state,
    scope,
    resource,
  };
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function renderOAuthErrorHtml(error, description) {
  const safeErr = escapeHtml(error || "invalid_request");
  const safeDesc = escapeHtml(description || "Invalid authorization request.");
  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Prosode - Authorization Error</title>
  <style>
    body {
      margin: 0;
      min-height: 100vh;
      display: grid;
      place-items: center;
      padding: 24px;
      background: #FAF9F6;
      color: #141413;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    .card {
      max-width: 460px;
      width: 100%;
      background: #FFFFFF;
      border: 1px solid #E5E3DC;
      border-radius: 12px;
      padding: 28px;
    }
    .tag {
      display: inline-block;
      font-family: ui-monospace, SFMono-Regular, monospace;
      font-size: 12px;
      color: #9A3412;
      background: #FEF2F2;
      border: 1px solid #FECACA;
      border-radius: 6px;
      padding: 3px 8px;
      margin-bottom: 12px;
    }
    h1 {
      margin: 0 0 8px;
      font-size: 22px;
      font-weight: 600;
    }
    p {
      margin: 0 0 20px;
      color: #5A5955;
      line-height: 1.55;
      font-size: 14.5px;
    }
    a {
      display: inline-block;
      padding: 9px 16px;
      border-radius: 8px;
      background: #0B5E42;
      color: #FFFFFF;
      text-decoration: none;
      font-size: 14px;
      font-weight: 500;
    }
  </style>
</head>
<body>
  <main class="card">
    <span class="tag">${safeErr}</span>
    <h1>Could not start agent authorization</h1>
    <p>${safeDesc}</p>
    <a href="/app">Go to Prosode Workspace</a>
  </main>
</body>
</html>`;
}

export async function handleOAuthClientLookup(url, env) {
  const clientId = url.searchParams.get("client_id") || "";
  if (!clientId.trim()) {
    return { status: 400, body: { ok: false, error: "Missing client_id query parameter." } };
  }
  const client = await getOAuthClient(env, clientId);
  if (!client) {
    return { status: 404, body: { ok: false, error: "OAuth client not found." } };
  }
  return {
    status: 200,
    body: {
      ok: true,
      client: {
        client_id: client.client_id,
        client_name: client.client_name,
        redirect_uris: client.redirect_uris,
        scope: client.scope,
      },
    },
  };
}

export async function handleOAuthApprove(user, body, env) {
  const check = await validateAuthorizeParams(
    {
      response_type: "code",
      client_id: body?.client_id,
      redirect_uri: body?.redirect_uri,
      code_challenge: body?.code_challenge,
      code_challenge_method: body?.code_challenge_method,
      state: body?.state,
      scope: body?.scope,
      resource: body?.resource,
    },
    env
  );

  if (!check.ok) {
    return {
      status: 400,
      body: { ok: false, error: check.error, error_description: check.error_description },
    };
  }

  const code = `prs_code_${randomSecretHex(24)}`;
  const codeHash = await sha256Hex(code);
  const expiresAt = new Date(Date.now() + AUTH_CODE_TTL_SEC * 1000).toISOString();

  await env.DB.prepare(
    `INSERT INTO oauth_codes
       (code_hash, client_id, user_id, redirect_uri, code_challenge, code_challenge_method, scope, resource, expires_at)
     VALUES (?, ?, ?, ?, ?, 'S256', ?, ?, ?)`
  )
    .bind(
      codeHash,
      check.client.client_id,
      user.id,
      check.redirect_uri,
      check.code_challenge,
      check.scope,
      check.resource,
      expiresAt
    )
    .run();

  const target = new URL(check.redirect_uri);
  target.searchParams.set("code", code);
  if (check.state) {
    target.searchParams.set("state", check.state);
  }

  return {
    status: 200,
    body: {
      ok: true,
      redirect_url: target.toString(),
      expires_in: AUTH_CODE_TTL_SEC,
    },
  };
}

function extractClientIdFromBasicAuth(request) {
  const auth = request.headers.get("authorization") || "";
  if (!/^basic\s+/i.test(auth)) return null;
  try {
    const decoded = atob(auth.replace(/^basic\s+/i, "").trim());
    const idx = decoded.indexOf(":");
    return idx >= 0 ? decodeURIComponent(decoded.slice(0, idx)) : null;
  } catch {
    return null;
  }
}

export async function handleOAuthToken(request, env) {
  const parsed = await readOAuthRequestBody(request);
  if (!parsed.ok) {
    return {
      status: parsed.status || 400,
      body: { error: parsed.error, error_description: parsed.error_description },
    };
  }

  const data = parsed.data || {};
  const grantType = String(data.grant_type || "").trim();
  const reqClientId = String(data.client_id || extractClientIdFromBasicAuth(request) || "").trim();

  if (grantType === "authorization_code") {
    const code = String(data.code || "").trim();
    const redirectUri = String(data.redirect_uri || "").trim();
    const codeVerifier = String(data.code_verifier || "").trim();

    if (!code || !redirectUri || !codeVerifier) {
      return {
        status: 400,
        body: {
          error: "invalid_request",
          error_description: "authorization_code grant requires code, redirect_uri, and code_verifier.",
        },
      };
    }

    if (!/^[A-Za-z0-9\-._~]{43,128}$/.test(codeVerifier)) {
      return {
        status: 400,
        body: {
          error: "invalid_grant",
          error_description: "Invalid PKCE code_verifier format.",
        },
      };
    }

    const codeHash = await sha256Hex(code);
    const codeRow = await env.DB.prepare(
      `SELECT code_hash, client_id, user_id, redirect_uri, code_challenge,
              code_challenge_method, scope, resource, expires_at, used_at
       FROM oauth_codes
       WHERE code_hash = ?
       LIMIT 1`
    )
      .bind(codeHash)
      .first();

    if (!codeRow) {
      return {
        status: 400,
        body: { error: "invalid_grant", error_description: "Invalid authorization code." },
      };
    }
    if (codeRow.used_at) {
      return {
        status: 400,
        body: { error: "invalid_grant", error_description: "Authorization code has already been used." },
      };
    }
    if (new Date(codeRow.expires_at).getTime() <= Date.now()) {
      return {
        status: 400,
        body: { error: "invalid_grant", error_description: "Authorization code has expired." },
      };
    }
    if (reqClientId && codeRow.client_id !== reqClientId) {
      return {
        status: 400,
        body: { error: "invalid_grant", error_description: "client_id does not match authorization code." },
      };
    }
    if (codeRow.redirect_uri !== redirectUri) {
      return {
        status: 400,
        body: { error: "invalid_grant", error_description: "redirect_uri does not match authorization code." },
      };
    }

    // Strict PKCE S256 verification
    const expectedChallenge = await computePkceS256(codeVerifier);
    const pkceOk = await constantTimeEqual(expectedChallenge, String(codeRow.code_challenge || ""));
    if (!pkceOk) {
      return {
        status: 400,
        body: { error: "invalid_grant", error_description: "PKCE code_verifier verification failed." },
      };
    }

    // Atomically mark authorization code consumed
    const consume = await env.DB.prepare(
      `UPDATE oauth_codes SET used_at = datetime('now') WHERE code_hash = ? AND used_at IS NULL`
    )
      .bind(codeHash)
      .run();
    if (consume?.meta?.changes !== 1) {
      return {
        status: 400,
        body: { error: "invalid_grant", error_description: "Authorization code has already been used." },
      };
    }

    const tokenId = generateId("oat");
    const accessToken = `prs_oauth_${randomSecretHex(24)}`;
    const refreshToken = `prs_ref_${randomSecretHex(24)}`;
    const [tokenHash, refreshTokenHash] = await Promise.all([
      sha256Hex(accessToken),
      sha256Hex(refreshToken),
    ]);
    const nowMs = Date.now();
    const expiresAt = new Date(nowMs + ACCESS_TOKEN_TTL_SEC * 1000).toISOString();
    const refreshExpiresAt = new Date(nowMs + REFRESH_TOKEN_TTL_SEC * 1000).toISOString();

    await env.DB.prepare(
      `INSERT INTO oauth_tokens
         (id, client_id, user_id, token_hash, refresh_token_hash, scope, resource, expires_at, refresh_expires_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
    )
      .bind(
        tokenId,
        codeRow.client_id,
        codeRow.user_id,
        tokenHash,
        refreshTokenHash,
        codeRow.scope || DEFAULT_OAUTH_SCOPE,
        codeRow.resource || null,
        expiresAt,
        refreshExpiresAt
      )
      .run();

    return {
      status: 200,
      body: {
        access_token: accessToken,
        token_type: "Bearer",
        expires_in: ACCESS_TOKEN_TTL_SEC,
        refresh_token: refreshToken,
        scope: codeRow.scope || DEFAULT_OAUTH_SCOPE,
      },
    };
  }

  if (grantType === "refresh_token") {
    const refreshToken = String(data.refresh_token || "").trim();
    if (!refreshToken) {
      return {
        status: 400,
        body: { error: "invalid_request", error_description: "Missing refresh_token." },
      };
    }

    const refreshHash = await sha256Hex(refreshToken);
    const oldRow = await env.DB.prepare(
      `SELECT id, client_id, user_id, scope, resource, refresh_expires_at, revoked_at
       FROM oauth_tokens
       WHERE refresh_token_hash = ?
       LIMIT 1`
    )
      .bind(refreshHash)
      .first();

    if (!oldRow || oldRow.revoked_at) {
      return {
        status: 400,
        body: { error: "invalid_grant", error_description: "Invalid or revoked refresh token." },
      };
    }
    if (oldRow.refresh_expires_at && new Date(oldRow.refresh_expires_at).getTime() <= Date.now()) {
      return {
        status: 400,
        body: { error: "invalid_grant", error_description: "Refresh token has expired." },
      };
    }
    if (reqClientId && oldRow.client_id !== reqClientId) {
      return {
        status: 400,
        body: { error: "invalid_grant", error_description: "client_id does not match refresh token." },
      };
    }

    // Atomically revoke previous token row to rotate tokens safely
    const rev = await env.DB.prepare(
      `UPDATE oauth_tokens SET revoked_at = datetime('now') WHERE id = ? AND revoked_at IS NULL`
    )
      .bind(oldRow.id)
      .run();
    if (rev?.meta?.changes !== 1) {
      return {
        status: 400,
        body: { error: "invalid_grant", error_description: "Refresh token has already been rotated or revoked." },
      };
    }

    const tokenId = generateId("oat");
    const newAccessToken = `prs_oauth_${randomSecretHex(24)}`;
    const newRefreshToken = `prs_ref_${randomSecretHex(24)}`;
    const [newTokenHash, newRefreshHash] = await Promise.all([
      sha256Hex(newAccessToken),
      sha256Hex(newRefreshToken),
    ]);
    const nowMs = Date.now();
    const expiresAt = new Date(nowMs + ACCESS_TOKEN_TTL_SEC * 1000).toISOString();
    const refreshExpiresAt = new Date(nowMs + REFRESH_TOKEN_TTL_SEC * 1000).toISOString();

    await env.DB.prepare(
      `INSERT INTO oauth_tokens
         (id, client_id, user_id, token_hash, refresh_token_hash, scope, resource, expires_at, refresh_expires_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
    )
      .bind(
        tokenId,
        oldRow.client_id,
        oldRow.user_id,
        newTokenHash,
        newRefreshHash,
        oldRow.scope || DEFAULT_OAUTH_SCOPE,
        oldRow.resource || null,
        expiresAt,
        refreshExpiresAt
      )
      .run();

    return {
      status: 200,
      body: {
        access_token: newAccessToken,
        token_type: "Bearer",
        expires_in: ACCESS_TOKEN_TTL_SEC,
        refresh_token: newRefreshToken,
        scope: oldRow.scope || DEFAULT_OAUTH_SCOPE,
      },
    };
  }

  return {
    status: 400,
    body: {
      error: "unsupported_grant_type",
      error_description: "Supported grant_type values are 'authorization_code' and 'refresh_token'.",
    },
  };
}

export async function handleOAuthRevoke(request, env) {
  const parsed = await readOAuthRequestBody(request);
  if (!parsed.ok) {
    return {
      status: parsed.status || 400,
      body: { error: parsed.error, error_description: parsed.error_description },
    };
  }

  const token = String(parsed.data?.token || "").trim();
  if (token) {
    const tokenHash = await sha256Hex(token);
    await env.DB.prepare(
      `UPDATE oauth_tokens
       SET revoked_at = datetime('now')
       WHERE (token_hash = ? OR refresh_token_hash = ?) AND revoked_at IS NULL`
    )
      .bind(tokenHash, tokenHash)
      .run();
  }

  return {
    status: 200,
    body: { ok: true, revoked: true },
  };
}

export async function listOAuthConnections(user, env) {
  const { results } = await env.DB.prepare(
    `SELECT t.id, t.client_id, COALESCE(c.client_name, t.client_id) AS client_name,
            t.scope, t.last_used_at, t.expires_at, t.created_at
     FROM oauth_tokens t
     LEFT JOIN oauth_clients c ON c.client_id = t.client_id
     WHERE t.user_id = ? AND t.revoked_at IS NULL
     ORDER BY t.created_at DESC`
  )
    .bind(user.id)
    .all();

  const nowMs = Date.now();
  const active = (results || []).filter((r) => !r.expires_at || new Date(r.expires_at).getTime() > nowMs);
  return {
    ok: true,
    connections: active.map((r) => ({
      id: r.id,
      client_id: r.client_id,
      client_name: r.client_name,
      scope: r.scope,
      last_used_at: r.last_used_at || null,
      expires_at: r.expires_at,
      created_at: r.created_at,
    })),
  };
}

export async function revokeOAuthConnection(user, tokenId, env) {
  const res = await env.DB.prepare(
    `UPDATE oauth_tokens
     SET revoked_at = datetime('now')
     WHERE id = ? AND user_id = ? AND revoked_at IS NULL`
  )
    .bind(tokenId, user.id)
    .run();

  if (!res?.meta?.changes) {
    return { ok: false, status: 404, error: "OAuth connection not found" };
  }
  return { ok: true, revoked: true, id: tokenId };
}
