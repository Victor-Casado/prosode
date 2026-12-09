/**
 * End-to-end tests for:
 *  1. Full Standard MCP Browser OAuth 2.1 + PKCE (S256) + RFC 9728 + RFC 8414 + RFC 7591
 *  2. 1 Free Gen-2 Polish Retrain Per Voice + PATCH /v1/voices/:id + additional_samples + voice_description
 *
 * Run with: node prosode-site/test_oauth_and_retrain.mjs
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { DatabaseSync } from "node:sqlite";

import worker from "./src/index.js";
import { computePkceS256 } from "./src/oauth.js";
import { DAYTONA_DEFAULT_API_URL } from "./src/daytona.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function createSqliteD1() {
  const db = new DatabaseSync(":memory:");
  db.exec("PRAGMA foreign_keys = ON;");
  for (const mig of [
    "0001_init.sql",
    "0002_voice_edits.sql",
    "0003_free_retrain_and_mcp_oauth.sql",
  ]) {
    const sql = fs.readFileSync(path.join(__dirname, "migrations", mig), "utf8");
    db.exec(sql);
  }

  function makeStmt(sql, params = []) {
    return {
      bind(...args) {
        return makeStmt(sql, args);
      },
      async first() {
        const stmt = db.prepare(sql);
        const row = stmt.get(...params);
        return row === undefined ? null : row;
      },
      async all() {
        const stmt = db.prepare(sql);
        const results = stmt.all(...params);
        return { results };
      },
      async run() {
        const stmt = db.prepare(sql);
        const res = stmt.run(...params);
        return { meta: { changes: Number(res.changes || 0) } };
      },
      _sql: sql,
      _params: params,
    };
  }

  return {
    prepare(sql) {
      return makeStmt(sql, []);
    },
    async batch(stmts) {
      const out = [];
      for (const s of stmts) {
        out.push(await s.run());
      }
      return out;
    },
    _db: db,
  };
}

function makeMemoryR2(initial = {}) {
  const store = new Map(Object.entries(initial));
  return {
    async get(k) {
      if (!store.has(k)) return null;
      const val = store.get(k);
      return { async text() { return val; } };
    },
    async put(k, v) {
      store.set(k, String(v));
    },
    async delete(k) {
      store.delete(k);
    },
    async list() {
      return { objects: [...store.keys()].map((key) => ({ key })) };
    },
    _store: store,
  };
}

function makeMemoryKv() {
  const store = new Map();
  return {
    async get(k) {
      return store.has(k) ? store.get(k) : null;
    },
    async put(k, v) {
      store.set(k, String(v));
    },
    async list() {
      return { keys: [...store.keys()].map((name) => ({ name })) };
    },
    _store: store,
  };
}

function bytesToBase64Url(bytes) {
  const arr = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  let bin = "";
  for (let i = 0; i < arr.length; i += 1) bin += String.fromCharCode(arr[i]);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

async function createTestClerkSigner() {
  const keyPair = await crypto.subtle.generateKey(
    {
      name: "RSASSA-PKCS1-v1_5",
      modulusLength: 2048,
      publicExponent: new Uint8Array([1, 0, 1]),
      hash: "SHA-256",
    },
    true,
    ["sign", "verify"]
  );
  const publicJwk = await crypto.subtle.exportKey("jwk", keyPair.publicKey);
  publicJwk.kid = "test-kid-1";
  publicJwk.alg = "RS256";
  publicJwk.use = "sig";

  async function signJwt(payload) {
    const header = { alg: "RS256", typ: "JWT", kid: "test-kid-1" };
    const enc = new TextEncoder();
    const h = bytesToBase64Url(enc.encode(JSON.stringify(header)));
    const p = bytesToBase64Url(enc.encode(JSON.stringify(payload)));
    const sig = await crypto.subtle.sign(
      "RSASSA-PKCS1-v1_5",
      keyPair.privateKey,
      enc.encode(`${h}.${p}`)
    );
    return `${h}.${p}.${bytesToBase64Url(new Uint8Array(sig))}`;
  }

  return { jwks: { keys: [publicJwk] }, signJwt };
}

const d1 = createSqliteD1();
const r2 = makeMemoryR2({
  "runtime/cleanroom.py": "# cleanroom",
  "runtime/daytona_train_job.py": "# train job",
});
const waitlistKv = makeMemoryKv();
const inferKv = makeMemoryKv();
const clerk = await createTestClerkSigner();

const CLERK_ISSUER = "https://clerk.prosode.dev";
const CLERK_JWKS_URL = `${CLERK_ISSUER}/.well-known/jwks.json`;

const uploadedJobManifests = [];
const origFetch = globalThis.fetch;

globalThis.fetch = async (url, init = {}) => {
  const u = String(url);
  if (u === CLERK_JWKS_URL) {
    return new Response(JSON.stringify(clerk.jwks), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  }
  if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && init.method === "POST") {
    const parsed = JSON.parse(init.body);
    return new Response(
      JSON.stringify({
        id: `sbx_train_${uploadedJobManifests.length + 1}`,
        state: "started",
        toolboxProxyUrl: "https://proxy.daytona.io/toolbox",
        labels: parsed.labels,
      }),
      { status: 200 }
    );
  }
  if (u.includes("/files/upload-v2?path=%2Fworkspace%2Fjob.json")) {
    // Capture uploaded job.json manifest from multipart form data
    if (init.body && typeof init.body.get === "function") {
      const f = init.body.get("file");
      if (f && typeof f.text === "function") {
        uploadedJobManifests.push(JSON.parse(await f.text()));
      }
    }
    return new Response(JSON.stringify({ ok: true }), { status: 200 });
  }
  if (u.includes("/files/upload-v2")) {
    return new Response(JSON.stringify({ ok: true }), { status: 200 });
  }
  if (u.endsWith("/process/session")) {
    return new Response(JSON.stringify({ ok: true }), { status: 201 });
  }
  if (u.endsWith("/exec")) {
    return new Response(JSON.stringify({ cmdId: "cmd_1" }), { status: 200 });
  }
  if (u.startsWith(`${DAYTONA_DEFAULT_API_URL}/sandbox/`) && init.method === "DELETE") {
    return new Response(null, { status: 204 });
  }
  throw new Error(`Unexpected fetch in test: ${init.method || "GET"} ${u}`);
};

const env = {
  DB: d1,
  ADAPTERS: r2,
  WAITLIST: waitlistKv,
  INFER_SANDBOX: inferKv,
  ASSETS: {
    async fetch(req) {
      const p = new URL(req.url).pathname;
      if (p === "/oauth-authorize.html") {
        const html = fs.readFileSync(path.join(__dirname, "public", "oauth-authorize.html"), "utf8");
        return new Response(html, {
          status: 200,
          headers: { "Content-Type": "text/html; charset=utf-8" },
        });
      }
      return new Response("Not found", { status: 404 });
    },
  },
  PUBLIC_BASE_URL: "https://prosode.dev",
  CLERK_ISSUER,
  CLERK_JWKS_URL,
  CLERK_PUBLISHABLE_KEY: "pk_test_prosode",
  PROSODE_INTERNAL_SECRET: "internal_sec_test_123",
  DAYTONA_API_KEY: "dtn_test_key",
  EXTRA_VOICE_PRICE_CENTS: "1000",
  STARTER_CREDIT_MICROS: "0",
};

const clerkJwt = await clerk.signJwt({
  sub: "user_clerk_oauth_1",
  email: "founder@prosode.dev",
  iss: CLERK_ISSUER,
  exp: Math.floor(Date.now() / 1000) + 3600,
});

try {
  // =========================================================================
  // PART 1: FULL STANDARD MCP BROWSER OAUTH 2.1 + PKCE (S256) FLOW
  // =========================================================================

  // 1. Unauthenticated POST /v1/mcp and GET /v1/mcp return 401 with RFC 9728 WWW-Authenticate
  const unauthPost = await worker.fetch(
    new Request("https://prosode.dev/v1/mcp", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize" }),
    }),
    env,
    {}
  );
  assert.equal(unauthPost.status, 401);
  const wwwAuth = unauthPost.headers.get("WWW-Authenticate") || "";
  assert.equal(
    wwwAuth,
    'Bearer realm="prosode", resource_metadata="https://prosode.dev/.well-known/oauth-protected-resource", scope="mcp:tools"'
  );
  assert.ok((unauthPost.headers.get("Access-Control-Expose-Headers") || "").includes("WWW-Authenticate"));

  const unauthGet = await worker.fetch(new Request("https://prosode.dev/v1/mcp", { method: "GET" }), env, {});
  assert.equal(unauthGet.status, 401);
  assert.equal(unauthGet.headers.get("WWW-Authenticate"), wwwAuth);

  // 2. RFC 9728 Protected Resource Metadata (both endpoints)
  for (const prmPath of [
    "/.well-known/oauth-protected-resource",
    "/.well-known/oauth-protected-resource/v1/mcp",
  ]) {
    const res = await worker.fetch(new Request(`https://prosode.dev${prmPath}`), env, {});
    assert.equal(res.status, 200);
    assert.equal(res.headers.get("Access-Control-Allow-Origin"), "*");
    const meta = await res.json();
    assert.equal(meta.resource, "https://prosode.dev/v1/mcp");
    assert.deepEqual(meta.authorization_servers, ["https://prosode.dev"]);
    assert.deepEqual(meta.bearer_methods_supported, ["header"]);
    assert.deepEqual(meta.scopes_supported, ["mcp:tools", "voices:read", "voices:write", "draft:write", "offline_access"]);
  }

  // 3. RFC 8414 Authorization Server Metadata (both endpoints)
  for (const asmPath of [
    "/.well-known/oauth-authorization-server",
    "/.well-known/openid-configuration",
  ]) {
    const res = await worker.fetch(new Request(`https://prosode.dev${asmPath}`), env, {});
    assert.equal(res.status, 200);
    assert.equal(res.headers.get("Access-Control-Allow-Origin"), "*");
    const meta = await res.json();
    assert.equal(meta.issuer, "https://prosode.dev");
    assert.equal(meta.authorization_endpoint, "https://prosode.dev/oauth/authorize");
    assert.equal(meta.client_id_metadata_document_supported, true);
    assert.equal(meta.token_endpoint, "https://prosode.dev/oauth/token");
    assert.equal(meta.registration_endpoint, "https://prosode.dev/oauth/register");
    assert.equal(meta.revocation_endpoint, "https://prosode.dev/oauth/revoke");
    assert.deepEqual(meta.response_types_supported, ["code"]);
    assert.deepEqual(meta.grant_types_supported, ["authorization_code", "refresh_token"]);
    assert.deepEqual(meta.code_challenge_methods_supported, ["S256"]);
    assert.deepEqual(meta.token_endpoint_auth_methods_supported, ["none", "client_secret_post"]);
  }

  // 4. RFC 7591 Dynamic Client Registration (reject bad URIs, accept localhost + cursor://)
  const badReg = await worker.fetch(
    new Request("https://prosode.dev/oauth/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        client_name: "Evil Client",
        redirect_uris: ["http://evil.example.com/steal"],
      }),
    }),
    env,
    {}
  );
  assert.equal(badReg.status, 400);

  const redirectUri = "http://127.0.0.1:43210/oauth/callback";
  const regRes = await worker.fetch(
    new Request("https://prosode.dev/oauth/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        client_name: "Claude Code CLI",
        redirect_uris: [redirectUri, "cursor://anysphere.cursor/oauth/callback"],
      }),
    }),
    env,
    {}
  );
  assert.equal(regRes.status, 201);
  const regData = await regRes.json();
  assert.ok(regData.client_id.startsWith("prs_cli_"));
  assert.equal(regData.client_name, "Claude Code CLI");
  assert.equal(regData.token_endpoint_auth_method, "none");
  assert.deepEqual(regData.redirect_uris, [redirectUri, "cursor://anysphere.cursor/oauth/callback"]);

  // Client metadata lookup for consent page
  const clientLookup = await worker.fetch(
    new Request(`https://prosode.dev/api/oauth/client?client_id=${encodeURIComponent(regData.client_id)}`),
    env,
    {}
  );
  assert.equal(clientLookup.status, 200);
  const clientMeta = await clientLookup.json();
  assert.equal(clientMeta.ok, true);
  assert.equal(clientMeta.client.client_name, "Claude Code CLI");

  // 5. GET /oauth/authorize validation & HTML rendering
  const codeVerifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk_prosode_pkce_verifier_2026";
  const codeChallenge = await computePkceS256(codeVerifier);
  const oauthState = "st_xyz_987654";

  // Reject plain PKCE
  const badAuthz = await worker.fetch(
    new Request(
      `https://prosode.dev/oauth/authorize?response_type=code&client_id=${encodeURIComponent(regData.client_id)}&redirect_uri=${encodeURIComponent(redirectUri)}&code_challenge=${encodeURIComponent(codeChallenge)}&code_challenge_method=plain`
    ),
    env,
    {}
  );
  assert.equal(badAuthz.status, 400);
  assert.ok((await badAuthz.text()).includes("S256"));

  // Valid GET /oauth/authorize serves oauth-authorize.html
  const okAuthz = await worker.fetch(
    new Request(
      `https://prosode.dev/oauth/authorize?response_type=code&client_id=${encodeURIComponent(regData.client_id)}&redirect_uri=${encodeURIComponent(redirectUri)}&code_challenge=${encodeURIComponent(codeChallenge)}&code_challenge_method=S256&state=${encodeURIComponent(oauthState)}`
    ),
    env,
    {}
  );
  assert.equal(okAuthz.status, 200);
  const consentHtml = await okAuthz.text();
  assert.ok(consentHtml.includes("Approve &amp; connect agent"));
  assert.ok(consentHtml.includes("clerk.prosode.dev/npm/@clerk/ui@1/dist/ui.browser.js"));
  assert.ok(consentHtml.includes("clerk.prosode.dev/npm/@clerk/clerk-js@6/dist/clerk.browser.js"));

  // 6. POST /api/oauth/approve with Clerk RS256 JWT
  const approveRes = await worker.fetch(
    new Request("https://prosode.dev/api/oauth/approve", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${clerkJwt}`,
      },
      body: JSON.stringify({
        client_id: regData.client_id,
        redirect_uri: redirectUri,
        code_challenge: codeChallenge,
        code_challenge_method: "S256",
        state: oauthState,
        scope: "mcp:tools voices:read voices:write draft:write",
        resource: "https://prosode.dev/v1/mcp",
      }),
    }),
    env,
    {}
  );
  assert.equal(approveRes.status, 200);
  const approveData = await approveRes.json();
  assert.equal(approveData.ok, true);
  const cbUrl = new URL(approveData.redirect_url);
  assert.equal(cbUrl.origin + cbUrl.pathname, redirectUri);
  assert.equal(cbUrl.searchParams.get("state"), oauthState);
  const authCode = cbUrl.searchParams.get("code");
  assert.ok(authCode && authCode.startsWith("prs_code_"));

  // 7. Wrong PKCE code_verifier MUST be rejected
  const wrongVerifierRes = await worker.fetch(
    new Request("https://prosode.dev/oauth/token", {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({
        grant_type: "authorization_code",
        code: authCode,
        client_id: regData.client_id,
        redirect_uri: redirectUri,
        code_verifier: "wrong_verifier_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      }).toString(),
    }),
    env,
    {}
  );
  assert.equal(wrongVerifierRes.status, 400);
  const wrongVerifierBody = await wrongVerifierRes.json();
  assert.equal(wrongVerifierBody.error, "invalid_grant");

  // 8. Correct PKCE code_verifier exchanges code -> prs_oauth_ + prs_ref_
  const tokenRes = await worker.fetch(
    new Request("https://prosode.dev/oauth/token", {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({
        grant_type: "authorization_code",
        code: authCode,
        client_id: regData.client_id,
        redirect_uri: redirectUri,
        code_verifier: codeVerifier,
      }).toString(),
    }),
    env,
    {}
  );
  assert.equal(tokenRes.status, 200);
  const tokenData = await tokenRes.json();
  assert.ok(tokenData.access_token.startsWith("prs_oauth_"));
  assert.ok(tokenData.refresh_token.startsWith("prs_ref_"));
  assert.equal(tokenData.token_type, "Bearer");
  assert.equal(tokenData.expires_in, 2592000);

  // Replaying same code MUST fail
  const replayRes = await worker.fetch(
    new Request("https://prosode.dev/oauth/token", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        grant_type: "authorization_code",
        code: authCode,
        client_id: regData.client_id,
        redirect_uri: redirectUri,
        code_verifier: codeVerifier,
      }),
    }),
    env,
    {}
  );
  assert.equal(replayRes.status, 400);

  // 9. Authenticated POST /v1/mcp call using prs_oauth_ token
  const mcpStatusRes = await worker.fetch(
    new Request("https://prosode.dev/v1/mcp", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${tokenData.access_token}`,
      },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 1,
        method: "tools/call",
        params: { name: "get_account_status", arguments: {} },
      }),
    }),
    env,
    {}
  );
  assert.equal(mcpStatusRes.status, 200);
  const mcpStatusBody = await mcpStatusRes.json();
  assert.equal(mcpStatusBody.result.structuredContent.ok, true);
  assert.equal(mcpStatusBody.result.structuredContent.email, "founder@prosode.dev");
  assert.equal(mcpStatusBody.result.structuredContent.pricing.first_retrain_per_voice_usd, 0);

  // GET /api/me reports auth_type: "oauth"
  const meOAuthRes = await worker.fetch(
    new Request("https://prosode.dev/api/me", {
      headers: { Authorization: `Bearer ${tokenData.access_token}` },
    }),
    env,
    {}
  );
  assert.equal(meOAuthRes.status, 200);
  assert.equal((await meOAuthRes.json()).auth_type, "oauth");

  // GET /api/oauth/connections lists the active connection
  const connsRes = await worker.fetch(
    new Request("https://prosode.dev/api/oauth/connections", {
      headers: { Authorization: `Bearer ${clerkJwt}` },
    }),
    env,
    {}
  );
  assert.equal(connsRes.status, 200);
  const connsData = await connsRes.json();
  assert.equal(connsData.connections.length, 1);
  assert.equal(connsData.connections[0].client_name, "Claude Code CLI");

  // 10. Refresh token rotation (JSON body)
  const refreshRes = await worker.fetch(
    new Request("https://prosode.dev/oauth/token", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        grant_type: "refresh_token",
        refresh_token: tokenData.refresh_token,
        client_id: regData.client_id,
      }),
    }),
    env,
    {}
  );
  assert.equal(refreshRes.status, 200);
  const refreshed = await refreshRes.json();
  assert.ok(refreshed.access_token.startsWith("prs_oauth_"));
  assert.notEqual(refreshed.access_token, tokenData.access_token);
  assert.ok(refreshed.refresh_token.startsWith("prs_ref_"));

  // Old access token is now revoked
  const oldTokAttempt = await worker.fetch(
    new Request("https://prosode.dev/v1/mcp", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${tokenData.access_token}`,
      },
      body: JSON.stringify({ jsonrpc: "2.0", id: 2, method: "ping" }),
    }),
    env,
    {}
  );
  assert.equal(oldTokAttempt.status, 401);

  // Refreshed access token works
  const newTokAttempt = await worker.fetch(
    new Request("https://prosode.dev/v1/mcp", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${refreshed.access_token}`,
      },
      body: JSON.stringify({ jsonrpc: "2.0", id: 3, method: "ping" }),
    }),
    env,
    {}
  );
  assert.equal(newTokAttempt.status, 200);

  // =========================================================================
  // PART 2: 1 FREE GEN-2 POLISH RETRAIN PER VOICE + VOICE EDITING
  // =========================================================================

  const cleanSamples = [
    "We built a small LoRA adapter per channel so cold email replies never bleed into long blog prose.",
    "Short replies win more meetings than five-paragraph pitches filled with filler adjectives.",
    "Ship the benchmark numbers in the first sentence and let readers verify the latency chart themselves.",
    "Every client gets isolated weights trained on thirty real messages they actually wrote and sent.",
    "If a sentence sounds like a press release, cut half the words and state the concrete metric instead.",
  ];

  // Create initial voice (uses the user's 1 free voice; user has $0 credits!)
  const createVoiceRes = await worker.fetch(
    new Request("https://prosode.dev/v1/voices", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${refreshed.access_token}`,
      },
      body: JSON.stringify({
        slug: "founder_cold_email",
        display_name: "Founder Cold Email",
        context_type: "cold_email",
        samples: cleanSamples,
      }),
    }),
    env,
    {}
  );
  assert.equal(createVoiceRes.status, 202);
  const created = await createVoiceRes.json();
  assert.equal(created.ok, true);
  assert.equal(created.cost_cents, 0);
  assert.equal(created.voice.free_retrains_used, 0);
  assert.equal(created.voice.free_retrain_available, true);

  // Finish Gen-1 training via internal webhook so voice becomes ready
  const gen1Webhook = await worker.fetch(
    new Request(`https://prosode.dev/internal/jobs/${created.job_id}/webhook`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${env.PROSODE_INTERNAL_SECRET}`,
      },
      body: JSON.stringify({
        status: "ready",
        progress_pct: 100,
        adapter_key: `adapters/${created.voice.id}/adapter.tar.gz`,
        final_loss: 0.91,
        train_seconds: 165,
      }),
    }),
    env,
    {}
  );
  assert.equal(gen1Webhook.status, 200);

  // Verify GET /v1/voices and GET /v1/voices/:id expose free_retrains_used & free_retrain_available
  const listRes = await worker.fetch(
    new Request("https://prosode.dev/v1/voices", {
      headers: { Authorization: `Bearer ${refreshed.access_token}` },
    }),
    env,
    {}
  );
  assert.equal(listRes.status, 200);
  const listBody = await listRes.json();
  assert.equal(listBody.voices.length, 1);
  assert.equal(listBody.voices[0].free_retrains_used, 0);
  assert.equal(listBody.voices[0].free_retrain_available, true);
  // Public voice listings must strip internal R2 keys & user_id
  assert.equal("r2_samples_key" in listBody.voices[0], false);
  assert.equal("r2_adapter_key" in listBody.voices[0], false);
  assert.equal("user_id" in listBody.voices[0], false);

  // Verify PATCH /v1/voices/:id updates display_name & voice_description
  const patchRes = await worker.fetch(
    new Request(`https://prosode.dev/v1/voices/${created.voice.id}`, {
      method: "PATCH",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${refreshed.access_token}`,
      },
      body: JSON.stringify({
        name: "Founder Outbound v1",
        voice_description: "Crisp founder cold email cadence with zero fluff.",
      }),
    }),
    env,
    {}
  );
  assert.equal(patchRes.status, 200);
  const patched = await patchRes.json();
  assert.equal(patched.voice.display_name, "Founder Outbound v1");
  assert.equal(patched.voice.voice_description, "Crisp founder cold email cadence with zero fluff.");

  // Retrain without edits, additional_samples, or voice_description MUST fail 400
  const emptyRetrain = await worker.fetch(
    new Request(`https://prosode.dev/v1/voices/${created.voice.id}/retrain`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${refreshed.access_token}`,
      },
      body: JSON.stringify({}),
    }),
    env,
    {}
  );
  assert.equal(emptyRetrain.status, 400);

  // Gen-2 Free Polish Retrain ($0!) with additional_samples + updated voice_description (zero credits!)
  const gen2Desc = "Ultra-concise founder outreach that leads with metrics and skips pleasantries.";
  const gen2Retrain = await worker.fetch(
    new Request(`https://prosode.dev/v1/voices/${created.voice.id}/retrain`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${refreshed.access_token}`,
      },
      body: JSON.stringify({
        voice_description: gen2Desc,
        additional_samples: [
          "Skip the intro paragraph and put the customer impact number right in line one.",
          { text: "Send two concrete slots for Thursday afternoon instead of pasting a generic calendar link." },
        ],
      }),
    }),
    env,
    {}
  );
  assert.equal(gen2Retrain.status, 202);
  const gen2Data = await gen2Retrain.json();
  assert.equal(gen2Data.ok, true);
  assert.equal(gen2Data.cost_cents, 0);
  assert.equal(gen2Data.paid_via, "free_retrain");
  assert.equal(gen2Data.is_free_retrain, true);
  assert.equal(gen2Data.target_generation, 2);
  assert.equal(gen2Data.zero_downtime, true);
  assert.equal(gen2Data.dataset_summary.extra_samples_kept, 2);
  assert.equal(gen2Data.voice.free_retrains_used, 1);
  assert.equal(gen2Data.voice.free_retrain_available, false);
  assert.equal(gen2Data.voice.voice_description, gen2Desc);

  // Confirm Daytona received the updated voice_description
  const latestManifest = uploadedJobManifests[uploadedJobManifests.length - 1];
  assert.equal(latestManifest.voice_description, gen2Desc);

  // Finish Gen-2 training via webhook -> generation becomes 2
  const gen2Webhook = await worker.fetch(
    new Request(`https://prosode.dev/internal/jobs/${gen2Data.job_id}/webhook`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${env.PROSODE_INTERNAL_SECRET}`,
      },
      body: JSON.stringify({
        status: "ready",
        progress_pct: 100,
        adapter_key: `adapters/${created.voice.id}/adapter_gen2.tar.gz`,
        final_loss: 0.78,
        train_seconds: 158,
      }),
    }),
    env,
    {}
  );
  assert.equal(gen2Webhook.status, 200);
  assert.equal((await gen2Webhook.json()).generation, 2);

  // Gen-3 Retrain MUST require $10 (402 because user has $0 credits and free_retrains_used === 1)
  const gen3Retrain = await worker.fetch(
    new Request(`https://prosode.dev/v1/voices/${created.voice.id}/retrain`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${refreshed.access_token}`,
      },
      body: JSON.stringify({
        voice_description: "Third iteration voice tuning.",
      }),
    }),
    env,
    {}
  );
  assert.equal(gen3Retrain.status, 402);
  const gen3Data = await gen3Retrain.json();
  assert.equal(gen3Data.required_cents, 1000);
  assert.equal(gen3Data.target_generation, 3);

  // Verify MCP tools/list exposes updated retrain_voice schema (additional_samples + voice_description + 1 free Gen-2 copy)
  const mcpToolsRes = await worker.fetch(
    new Request("https://prosode.dev/v1/mcp", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${refreshed.access_token}`,
      },
      body: JSON.stringify({ jsonrpc: "2.0", id: 4, method: "tools/list" }),
    }),
    env,
    {}
  );
  const mcpToolsBody = await mcpToolsRes.json();
  const retrainTool = mcpToolsBody.result.tools.find((t) => t.name === "retrain_voice");
  assert.ok(retrainTool.inputSchema.properties.additional_samples);
  assert.ok(retrainTool.inputSchema.properties.voice_description);
  assert.ok(retrainTool.description.includes("Generation 2+ retrain"));
  assert.ok(!retrainTool.description.includes("checkout_url"));

  // Verify Revocation (POST /oauth/revoke) invalidates active access token
  const revokeRes = await worker.fetch(
    new Request("https://prosode.dev/oauth/revoke", {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({ token: refreshed.access_token }).toString(),
    }),
    env,
    {}
  );
  assert.equal(revokeRes.status, 200);

  const afterRevoke = await worker.fetch(
    new Request("https://prosode.dev/v1/mcp", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${refreshed.access_token}`,
      },
      body: JSON.stringify({ jsonrpc: "2.0", id: 5, method: "ping" }),
    }),
    env,
    {}
  );
  assert.equal(afterRevoke.status, 401);
  assert.ok((afterRevoke.headers.get("WWW-Authenticate") || "").includes("oauth-protected-resource"));

  // Verify /llms.txt, /SKILL.md, and /.well-known/mcp/server-card.json advertise OAuth 2.1 + 1 free Gen-2 retrain
  const llmsTxt = await (await worker.fetch(new Request("https://prosode.dev/llms.txt"), env, {})).text();
  assert.ok(llmsTxt.includes("claude mcp add --transport http prosode https://prosode.dev/v1/mcp"));
  assert.ok(llmsTxt.includes("codex mcp add prosode --url https://prosode.dev/v1/mcp"));
  assert.ok(llmsTxt.includes("1 free per voice"));

  const skillMd = await (await worker.fetch(new Request("https://prosode.dev/SKILL.md"), env, {})).text();
  assert.ok(skillMd.includes("Zero-Key Browser OAuth 2.1"));
  assert.ok(skillMd.includes("1 free Generation-2 polish retrain"));

  const serverCard = await (
    await worker.fetch(new Request("https://prosode.dev/.well-known/mcp/server-card.json"), env, {})
  ).json();
  assert.equal(serverCard.authentication.type, "oauth2");
  assert.equal(serverCard.authentication.pkce, "S256");

  console.log(
    "ALL OAUTH 2.1 PKCE (RFC 9728/8414/7591 + REFRESH + REVOKE) AND 1 FREE GEN-2 RETRAIN + PATCH VOICE TESTS PASSED"
  );
} finally {
  globalThis.fetch = origFetch;
}
