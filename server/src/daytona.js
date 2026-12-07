/**
 * Prosode 100% Daytona Cold-GPU REST Orchestrator (Pure Cloudflare Workers Web APIs)
 *
 * Verified directly against Daytona SDK 2.5.0 (`daytona_api_client` + `daytona_toolbox_api_client`):
 *  - Base URL: `env.DAYTONA_API_URL || "https://app.daytona.io/api"`
 *  - Auth: `Authorization: Bearer ${env.DAYTONA_API_KEY}` (+ optional `X-Daytona-Organization-ID`)
 *  - Create sandbox: `POST /sandbox` (camelCase: `gpuType`, `autoStopInterval`, `autoDeleteInterval`, `ttlMinutes`, `buildInfo`)
 *  - Get / Start / AutoStop: `GET /sandbox/{id}`, `POST /sandbox/{id}/start`, `POST /sandbox/{id}/autostop/{interval}`
 *  - Toolbox Proxy URL: `GET /sandbox/{id}/toolbox-proxy-url` -> `{ url }`
 *  - Toolbox Upload: `POST {toolboxProxyUrl}/{id}/files/upload-v2?path=...` (`multipart/form-data`, field `file`)
 *  - Toolbox Session & Async Exec:
 *      `POST {toolboxProxyUrl}/{id}/process/session` (`{ sessionId }`)
 *      `POST {toolboxProxyUrl}/{id}/process/session/{sessionId}/exec` (`{ command, runAsync: true }`)
 *  - Port Preview URL: `GET /sandbox/{id}/ports/8000/preview-url` -> `{ url, token }`
 *    Requests to `url` authenticate with Daytona via `X-Daytona-Preview-Token: <token>`
 *    while passing `Authorization: Bearer <PROSODE_INTERNAL_SECRET>` to FastAPI.
 *
 * MULTI-AGENT SAFETY RULE:
 *  - Every Prosode sandbox is strictly labeled `{ project: "prosode-prod", role: "train"|"infer", voice_id }`.
 *  - NEVER lists/deletes sandboxes belonging to any other project.
 */

export const DAYTONA_DEFAULT_API_URL = "https://app.daytona.io/api";
export const DAYTONA_GPU_IMAGE = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime";
export const PROSODE_PROJECT_LABEL = "prosode-prod";
export const INFER_PORT = 8000;
export const INFER_KV_KEY = "prosode:infer:active";

const DEFAULT_TRAIN_GPUS = ["H200", "H100"];
const DEFAULT_INFER_GPUS = ["L40S", "H100", "H200"];

const TRAIN_PIP_PACKAGES = [
  "jinja2>=3.1.6",
  "transformers>=5.0.0",
  "peft>=0.15.0",
  "accelerate>=1.2.0",
  "datasets>=3.2.0",
  "safetensors>=0.4.5",
  "huggingface_hub>=0.27.0",
  "sentencepiece>=0.2.0",
  "protobuf>=4.25.0",
  "brotli>=1.1.0",
  "boto3>=1.35.0",
];

const INFER_PIP_PACKAGES = [
  "jinja2>=3.1.6",
  "fastapi>=0.115.0",
  "uvicorn>=0.32.0",
  "pydantic>=2.9.0",
  "boto3>=1.35.0",
  "brotli>=1.1.0",
  "transformers>=5.0.0",
  "peft>=0.15.0",
  "accelerate>=1.2.0",
  "safetensors>=0.4.5",
  "huggingface_hub>=0.27.0",
  "sentencepiece>=0.2.0",
  "protobuf>=4.25.0",
];

export function isDaytonaConfigured(env = {}) {
  return Boolean(String(env.DAYTONA_API_KEY || "").trim());
}

export function isWarmInferenceEnabled(env = {}) {
  return String(env.WARM_INFERENCE || "false").trim().toLowerCase() === "true";
}

export function getDaytonaBaseUrl(env = {}) {
  return String(env.DAYTONA_API_URL || DAYTONA_DEFAULT_API_URL).trim().replace(/\/+$/, "");
}

function getDaytonaHeaders(env = {}, extra = {}) {
  const apiKey = String(env.DAYTONA_API_KEY || "").trim();
  const headers = {
    Authorization: `Bearer ${apiKey}`,
    Accept: "application/json",
    "X-Daytona-Source": "prosode-worker",
    ...extra,
  };
  const orgId = String(env.DAYTONA_ORGANIZATION_ID || "").trim();
  if (orgId) {
    headers["X-Daytona-Organization-ID"] = orgId;
  }
  return headers;
}

function parseGpuList(raw, fallback) {
  if (!raw) return fallback;
  const list = String(raw)
    .split(",")
    .map((s) => s.trim().toUpperCase())
    .filter(Boolean);
  return list.length > 0 ? list : fallback;
}

function getKvBinding(env = {}) {
  return env.INFER_SANDBOX || env.WAITLIST || null;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function daytonaFetchJson(env, path, { method = "GET", body = undefined, headers = {} } = {}) {
  const url = `${getDaytonaBaseUrl(env)}${path}`;
  const reqHeaders = getDaytonaHeaders(
    env,
    body !== undefined ? { "Content-Type": "application/json", ...headers } : headers
  );
  const res = await fetch(url, {
    method,
    headers: reqHeaders,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { raw: text };
  }
  if (!res.ok) {
    const msg = data?.message || data?.error || data?.detail || text.slice(0, 240) || `HTTP ${res.status}`;
    const err = new Error(`Daytona ${method} ${path} failed (${res.status}): ${msg}`);
    err.status = res.status;
    err.responseData = data;
    throw err;
  }
  return data;
}

// ============================================================================
// LOW-LEVEL DAYTONA REST & TOOLBOX PRIMITIVES
// ============================================================================

export async function createSandbox(env, payload) {
  return daytonaFetchJson(env, "/sandbox", { method: "POST", body: payload });
}

export async function getSandbox(env, sandboxId) {
  return daytonaFetchJson(env, `/sandbox/${encodeURIComponent(sandboxId)}`, { method: "GET" });
}

export async function startSandbox(env, sandboxId) {
  return daytonaFetchJson(env, `/sandbox/${encodeURIComponent(sandboxId)}/start`, { method: "POST" });
}

/**
 * Delete strictly a single Prosode sandbox by ID (never lists or touches other projects).
 */
export async function deleteSandboxById(env, sandboxId) {
  if (!isDaytonaConfigured(env) || !sandboxId) return { ok: false };
  try {
    const sbx = await getSandbox(env, sandboxId);
    if (sbx?.labels?.project && sbx.labels.project !== PROSODE_PROJECT_LABEL) {
      return { ok: false, skipped: "foreign_project" };
    }
    await daytonaFetchJson(env, `/sandbox/${encodeURIComponent(sandboxId)}`, { method: "DELETE" });
    return { ok: true, deleted: sandboxId };
  } catch (err) {
    return { ok: false, error: err?.message || "delete failed" };
  }
}

export async function setAutoStopInterval(env, sandboxId, intervalMinutes) {
  const mins = Math.max(0, Math.round(Number(intervalMinutes) || 0));
  return daytonaFetchJson(
    env,
    `/sandbox/${encodeURIComponent(sandboxId)}/autostop/${mins}`,
    { method: "POST" }
  );
}

export async function getToolboxProxyUrl(env, sandboxId) {
  const data = await daytonaFetchJson(
    env,
    `/sandbox/${encodeURIComponent(sandboxId)}/toolbox-proxy-url`,
    { method: "GET" }
  );
  return String(data?.url || "").replace(/\/+$/, "");
}

export async function getPortPreviewUrl(env, sandboxId, port = INFER_PORT) {
  const data = await daytonaFetchJson(
    env,
    `/sandbox/${encodeURIComponent(sandboxId)}/ports/${port}/preview-url`,
    { method: "GET" }
  );
  return {
    url: String(data?.url || "").replace(/\/+$/, ""),
    token: String(data?.token || ""),
    sandboxId: data?.sandboxId || data?.sandbox_id || sandboxId,
  };
}

export async function getSignedPortPreviewUrl(env, sandboxId, port = INFER_PORT, expiresInSeconds = 3600) {
  const data = await daytonaFetchJson(
    env,
    `/sandbox/${encodeURIComponent(sandboxId)}/ports/${port}/signed-preview-url?expiresInSeconds=${encodeURIComponent(
      String(expiresInSeconds)
    )}`,
    { method: "GET" }
  );
  return {
    url: String(data?.url || "").replace(/\/+$/, ""),
    token: String(data?.token || ""),
    sandboxId: data?.sandboxId || data?.sandbox_id || sandboxId,
  };
}

export async function waitForSandboxStarted(env, sandboxId, { maxWaitMs = 20000, pollMs = 1500 } = {}) {
  const deadline = Date.now() + maxWaitMs;
  let last = null;
  while (Date.now() < deadline) {
    last = await getSandbox(env, sandboxId);
    const state = String(last?.state || "").toLowerCase();
    if (state === "started") {
      return { started: true, sandbox: last };
    }
    if (state === "error" || state === "build_failed" || state === "destroyed" || state === "destroying") {
      throw new Error(`Daytona sandbox ${sandboxId} entered terminal state '${state}'`);
    }
    await sleep(pollMs);
  }
  return { started: false, sandbox: last };
}

export async function toolboxUploadFile(env, sandboxId, toolboxProxyUrl, remotePath, content) {
  const base = String(toolboxProxyUrl || "").replace(/\/+$/, "");
  const url = `${base}/${encodeURIComponent(sandboxId)}/files/upload-v2?path=${encodeURIComponent(remotePath)}`;
  const form = new FormData();
  const blob = content instanceof Blob ? content : new Blob([content], { type: "application/octet-stream" });
  const filename = remotePath.split("/").pop() || "file";
  form.append("file", blob, filename);

  const res = await fetch(url, {
    method: "POST",
    headers: getDaytonaHeaders(env),
    body: form,
  });
  if (!res.ok) {
    const txt = await res.text().catch(() => "");
    throw new Error(`Daytona toolbox upload ${remotePath} failed (${res.status}): ${txt.slice(0, 200)}`);
  }
  return true;
}

export async function toolboxExec(env, sandboxId, toolboxProxyUrl, { command, cwd = "/workspace", timeout = 120 }) {
  const base = String(toolboxProxyUrl || "").replace(/\/+$/, "");
  const url = `${base}/${encodeURIComponent(sandboxId)}/process/execute`;
  const res = await fetch(url, {
    method: "POST",
    headers: getDaytonaHeaders(env, { "Content-Type": "application/json" }),
    body: JSON.stringify({ command, cwd, timeout }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(`Daytona toolbox exec failed (${res.status}): ${data?.message || JSON.stringify(data).slice(0, 200)}`);
  }
  return data;
}

export async function toolboxCreateSession(env, sandboxId, toolboxProxyUrl, sessionId) {
  const base = String(toolboxProxyUrl || "").replace(/\/+$/, "");
  const url = `${base}/${encodeURIComponent(sandboxId)}/process/session`;
  const res = await fetch(url, {
    method: "POST",
    headers: getDaytonaHeaders(env, { "Content-Type": "application/json" }),
    body: JSON.stringify({ sessionId }),
  });
  // 409 Conflict simply means session already exists
  if (!res.ok && res.status !== 409) {
    const txt = await res.text().catch(() => "");
    throw new Error(`Daytona create session '${sessionId}' failed (${res.status}): ${txt.slice(0, 200)}`);
  }
  return true;
}

export async function toolboxExecAsync(env, sandboxId, toolboxProxyUrl, sessionId, command) {
  const base = String(toolboxProxyUrl || "").replace(/\/+$/, "");
  const url = `${base}/${encodeURIComponent(sandboxId)}/process/session/${encodeURIComponent(sessionId)}/exec`;
  const res = await fetch(url, {
    method: "POST",
    headers: getDaytonaHeaders(env, { "Content-Type": "application/json" }),
    body: JSON.stringify({ command, runAsync: true }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(`Daytona async session exec failed (${res.status}): ${data?.message || JSON.stringify(data).slice(0, 200)}`);
  }
  return data;
}

// ============================================================================
// RUNTIME SCRIPT BOOTSTRAPPING (R2 `runtime/*.py` -> Sandbox `/workspace/`)
// ============================================================================

async function uploadRuntimeScriptsFromR2(env, sandboxId, toolboxProxyUrl, scriptNames) {
  const uploaded = [];
  if (!env.ADAPTERS || typeof env.ADAPTERS.get !== "function") {
    return uploaded;
  }
  for (const name of scriptNames) {
    try {
      const obj = await env.ADAPTERS.get(`runtime/${name}`);
      if (obj) {
        const text = await obj.text();
        await toolboxUploadFile(env, sandboxId, toolboxProxyUrl, `/workspace/${name}`, text);
        uploaded.push(name);
      }
    } catch {
      // Non-fatal: fallback to PROSODE_GPU_CODE_URL or pre-baked snapshot
    }
  }
  return uploaded;
}

function buildScriptFetchSnippet(env, scriptNames) {
  const codeBase = String(env.PROSODE_GPU_CODE_URL || "").trim().replace(/\/+$/, "");
  if (!codeBase) return "";
  return scriptNames
    .map(
      (name) =>
        `[ -f /workspace/${name} ] || curl -fsSL "${codeBase}/${name}" -o /workspace/${name}`
    )
    .join(" && ");
}

function buildCommonSandboxEnv(env, extra = {}) {
  const out = {
    PYTHONUNBUFFERED: "1",
    TOKENIZERS_PARALLELISM: "false",
    HF_XET_HIGH_PERFORMANCE: "1",
    PROSODE_BASE_MODEL: String(env.DEFAULT_BASE_MODEL || "Qwen/Qwen3.5-9B-Base"),
    R2_BUCKET: String(env.R2_BUCKET || "prosode-adapters"),
    ...extra,
  };
  const passthroughKeys = [
    "PROSODE_INTERNAL_SECRET",
    "PROSODE_WEBHOOK_SECRET",
    "R2_ACCOUNT_ID",
    "R2_ACCESS_KEY_ID",
    "R2_SECRET_ACCESS_KEY",
    "HF_TOKEN",
  ];
  for (const key of passthroughKeys) {
    const val = String(env[key] || "").trim();
    if (val) out[key] = val;
  }
  return out;
}

// ============================================================================
// 1. EPHEMERAL DAYTONA TRAINING SANDBOX (`POST /v1/voices`)
// ============================================================================

export function buildTrainingSandboxPayload(env, jobPayload, gpuType) {
  const jobId = String(jobPayload.job_id || "job");
  const voiceId = String(jobPayload.voice_id || "voice");
  const safeName = `prosode-tr-${jobId.replace(/[^a-zA-Z0-9-]/g, "").slice(-16)}`.toLowerCase();
  const ttlMinutes = Math.max(15, Number(env.DAYTONA_TRAIN_TTL_MINUTES || 45));
  // Daytona enforces ephemeral GPU sandboxes: autoDeleteInterval MUST be 0
  const autoDeleteInterval = 0;
  const snapshot = String(env.DAYTONA_TRAIN_SNAPSHOT || "").trim();

  const sandboxEnv = buildCommonSandboxEnv(env, {
    PROSODE_JOB_ID: jobId,
    PROSODE_VOICE_ID: voiceId,
    PROSODE_VOICE_DESCRIPTION: String(jobPayload.voice_description || ""),
    PROSODE_SAMPLES_R2_KEY: String(jobPayload.samples_r2_key || ""),
    PROSODE_BASE_MODEL: String(jobPayload.base_model || env.DEFAULT_BASE_MODEL || "Qwen/Qwen3.5-9B-Base"),
    PROSODE_ADAPTER_KEY: String(jobPayload.adapter_key || ""),
    PROSODE_CALLBACK_URL: String(jobPayload.callback_url || ""),
    PROSODE_FORMAT: String(jobPayload.format || "post"),
    PROSODE_JOB_JSON: JSON.stringify(jobPayload),
  });

  const payload = {
    name: safeName,
    env: sandboxEnv,
    labels: {
      project: PROSODE_PROJECT_LABEL,
      role: "train",
      voice_id: voiceId,
      job_id: jobId,
      "code-toolbox-language": "python",
    },
    public: false,
    spot: String(env.DAYTONA_TRAIN_SPOT || "false").toLowerCase() === "true",
    autoStopInterval: ttlMinutes,
    autoDeleteInterval,
    ttlMinutes,
  };

  if (env.DAYTONA_TARGET) {
    payload.target = String(env.DAYTONA_TARGET).trim();
  }
  if (snapshot) {
    // Daytona rejects explicit cpu/memory/disk/gpu/gpuType when creating from a snapshot
    payload.snapshot = snapshot;
  } else {
    payload.cpu = Number(env.DAYTONA_TRAIN_CPU || 16);
    payload.memory = Number(env.DAYTONA_TRAIN_MEMORY || 64);
    payload.disk = Number(env.DAYTONA_TRAIN_DISK || 120);
    payload.gpu = 1;
    payload.gpuType = [gpuType];
    payload.buildInfo = {
      dockerfileContent: `FROM ${env.DAYTONA_GPU_IMAGE || DAYTONA_GPU_IMAGE}\n`,
    };
  }
  return payload;
}

async function bootstrapAndLaunchTraining(env, sandbox, jobPayload) {
  const sandboxId = sandbox.id;
  let current = sandbox;
  if (String(current.state || "").toLowerCase() !== "started") {
    const waited = await waitForSandboxStarted(env, sandboxId, { maxWaitMs: 60000, pollMs: 2000 });
    if (!waited.started) {
      throw new Error(`Daytona training sandbox ${sandboxId} did not reach started state in time`);
    }
    current = waited.sandbox;
  }

  const toolboxUrl =
    String(current.toolboxProxyUrl || current.toolbox_proxy_url || "").replace(/\/+$/, "") ||
    (await getToolboxProxyUrl(env, sandboxId));

  const scripts = ["cleanroom.py", "daytona_train_job.py"];
  await uploadRuntimeScriptsFromR2(env, sandboxId, toolboxUrl, scripts);

  const manifestWithSandbox = { ...jobPayload, sandbox_id: sandboxId };
  await toolboxUploadFile(
    env,
    sandboxId,
    toolboxUrl,
    "/workspace/job.json",
    JSON.stringify(manifestWithSandbox, null, 2)
  );

  const sessionId = `prosode-tr-${String(jobPayload.job_id || "run").slice(-10)}`;
  await toolboxCreateSession(env, sandboxId, toolboxUrl, sessionId);

  const fetchSnippet = buildScriptFetchSnippet(env, scripts);
  const pipArgs = TRAIN_PIP_PACKAGES.map((p) => `'${p}'`).join(" ");
  const innerCmd = [
    "mkdir -p /workspace",
    "cd /workspace",
    fetchSnippet || null,
    `export DAYTONA_SANDBOX_ID='${sandboxId}'`,
    `(python3 -c "import transformers, peft, datasets, boto3, jinja2; assert tuple(int(x) for x in jinja2.__version__.split('.')[:3]) >= (3,1,6)" 2>/dev/null || pip install -q -U ${pipArgs}) >> /tmp/prosode_train.log 2>&1`,
    "python3 /workspace/daytona_train_job.py --job-file /workspace/job.json >> /tmp/prosode_train.log 2>&1",
  ]
    .filter(Boolean)
    .join(" && ");

  // Idempotent lock so duplicate bootstrap calls never launch two concurrent trainings
  const guardedCmd = `[ -f /tmp/prosode_train.started ] || (touch /tmp/prosode_train.started && (${innerCmd}))`;

  await toolboxExecAsync(env, sandboxId, toolboxUrl, sessionId, guardedCmd);
  return { launched: true, sandboxId, sessionId };
}

/**
 * Provision an ephemeral 1x H200/H100 Daytona GPU sandbox for a voice fine-tune.
 * If the sandbox reaches `started` within ~12s, launches `daytona_train_job.py` immediately;
 * otherwise returns `launched: false` so `pollAndBootstrapTrainingSandbox` (called on
 * status polls) launches training the moment Daytona finishes booting the GPU node.
 */
export async function spawnTrainingSandbox(env, jobPayload, { ctx = null } = {}) {
  if (!isDaytonaConfigured(env)) {
    return {
      ok: false,
      configured: false,
      dispatched: false,
      launched: false,
      provider: "daytona",
      error: "Daytona API key (DAYTONA_API_KEY) not configured yet",
    };
  }

  // Persist tiny job manifest in R2 so lazy poll bootstrap can launch after >30s cold GPU boot
  if (env.ADAPTERS && typeof env.ADAPTERS.put === "function" && jobPayload?.job_id) {
    await env.ADAPTERS.put(
      `jobs/${jobPayload.job_id}/manifest.json`,
      JSON.stringify(jobPayload),
      { httpMetadata: { contentType: "application/json" } }
    ).catch(() => {});
  }

  const gpuOrder = parseGpuList(env.DAYTONA_TRAIN_GPUS, DEFAULT_TRAIN_GPUS);
  let sandbox = null;
  let chosenGpu = gpuOrder[0];
  let lastErr = null;

  for (const gpu of gpuOrder) {
    try {
      const payload = buildTrainingSandboxPayload(env, jobPayload, gpu);
      sandbox = await createSandbox(env, payload);
      chosenGpu = gpu;
      break;
    } catch (err) {
      lastErr = err;
    }
  }

  if (!sandbox?.id) {
    return {
      ok: false,
      configured: true,
      dispatched: false,
      launched: false,
      provider: "daytona",
      error: lastErr?.message || "Failed to provision Daytona training sandbox",
    };
  }

  let current = sandbox;
  if (String(current.state || "").toLowerCase() !== "started") {
    const waited = await waitForSandboxStarted(env, sandbox.id, { maxWaitMs: 12000, pollMs: 2000 }).catch(() => ({
      started: false,
      sandbox: current,
    }));
    if (waited.started) {
      current = waited.sandbox;
    }
  }

  let launched = false;
  if (String(current.state || "").toLowerCase() === "started") {
    try {
      await bootstrapAndLaunchTraining(env, current, jobPayload);
      launched = true;
    } catch (err) {
      return {
        ok: false,
        configured: true,
        dispatched: false,
        launched: false,
        provider: "daytona",
        providerJobId: sandbox.id,
        gpu: chosenGpu,
        error: err?.message || "Daytona training bootstrap failed",
      };
    }
  }

  return {
    ok: true,
    configured: true,
    dispatched: true,
    launched,
    provider: "daytona",
    providerJobId: sandbox.id,
    sandboxId: sandbox.id,
    gpu: chosenGpu,
    state: current.state || "creating",
  };
}

/**
 * Idempotent poll-driven bootstrap for queued Daytona training sandboxes.
 * Called on `GET /v1/voices/:id` / MCP `get_voice_status` when a job is still `queued`.
 */
export async function pollAndBootstrapTrainingSandbox(env, sandboxId, fallbackManifest = null) {
  if (!isDaytonaConfigured(env) || !sandboxId) {
    return { ok: false, launched: false, failed: false, state: "unknown" };
  }
  try {
    const sbx = await getSandbox(env, sandboxId);
    const state = String(sbx?.state || "").toLowerCase();
    if (state === "error" || state === "build_failed" || state === "destroyed" || state === "destroying") {
      return {
        ok: false,
        launched: false,
        failed: true,
        state,
        error: `Daytona training sandbox entered state '${state}' before launch.`,
      };
    }
    if (state !== "started") {
      return { ok: true, launched: false, failed: false, state };
    }

    let manifest = fallbackManifest;
    const jobId = fallbackManifest?.job_id;
    if (jobId && env.ADAPTERS && typeof env.ADAPTERS.get === "function") {
      try {
        const obj = await env.ADAPTERS.get(`jobs/${jobId}/manifest.json`);
        if (obj) {
          manifest = JSON.parse(await obj.text());
        }
      } catch {
        // Fallback to reconstructed manifest
      }
    }
    if (!manifest) {
      return { ok: false, launched: false, failed: true, state, error: "Missing training job manifest." };
    }

    await bootstrapAndLaunchTraining(env, sbx, manifest);
    return { ok: true, launched: true, failed: false, state: "started" };
  } catch (err) {
    return {
      ok: false,
      launched: false,
      failed: false,
      state: "error",
      error: err?.message || "Transient error checking Daytona training sandbox",
    };
  }
}

// ============================================================================
// 2. COLD-ON-DEMAND DAYTONA MULTI-LORA INFERENCE (`POST /v1/draft`)
// ============================================================================

export function buildInferenceSandboxPayload(env, gpuType) {
  const warm = isWarmInferenceEnabled(env);
  const autoStopInterval = warm ? 0 : Math.max(1, Number(env.DAYTONA_INFER_AUTO_STOP_MIN || 10));
  // Daytona enforces ephemeral GPU sandboxes: autoDeleteInterval MUST be 0
  const autoDeleteInterval = 0;
  const snapshot = String(env.DAYTONA_INFER_SNAPSHOT || "").trim();

  const sandboxEnv = buildCommonSandboxEnv(env, {
    WARM_INFERENCE: warm ? "true" : "false",
    DAYTONA_AUTO_STOP_INTERVAL: String(autoStopInterval),
    PORT: String(INFER_PORT),
    PROSODE_EAGER_LOAD: "true",
  });

  const payload = {
    name: `prosode-infer-${Date.now().toString(36).slice(-6)}`,
    env: sandboxEnv,
    labels: {
      project: PROSODE_PROJECT_LABEL,
      role: "infer",
      voice_id: "multi-lora",
      "code-toolbox-language": "python",
    },
    public: false,
    spot: String(env.DAYTONA_INFER_SPOT || "false").toLowerCase() === "true",
    autoStopInterval,
    autoDeleteInterval,
  };

  if (env.DAYTONA_TARGET) {
    payload.target = String(env.DAYTONA_TARGET).trim();
  }
  if (snapshot) {
    // Daytona rejects explicit cpu/memory/disk/gpu/gpuType when creating from a snapshot
    payload.snapshot = snapshot;
  } else {
    payload.cpu = Number(env.DAYTONA_INFER_CPU || 12);
    payload.memory = Number(env.DAYTONA_INFER_MEMORY || 48);
    payload.disk = Number(env.DAYTONA_INFER_DISK || 120);
    payload.gpu = 1;
    payload.gpuType = [gpuType];
    payload.buildInfo = {
      dockerfileContent: `FROM ${env.DAYTONA_GPU_IMAGE || DAYTONA_GPU_IMAGE}\n`,
    };
  }
  return payload;
}

function buildInferAuthHeaders(env, previewToken = "") {
  const headers = { "Content-Type": "application/json" };
  if (previewToken) {
    headers["X-Daytona-Preview-Token"] = previewToken;
  }
  const secret = String(env.PROSODE_INTERNAL_SECRET || "").trim();
  if (secret) {
    headers.Authorization = `Bearer ${secret}`;
    headers["X-Prosode-Secret"] = secret;
  }
  return headers;
}

async function checkInferServerHealth(env, previewUrl, previewToken) {
  if (!previewUrl) return { healthy: false };
  try {
    const fetchOpts = {
      method: "GET",
      headers: buildInferAuthHeaders(env, previewToken),
    };
    if (typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function") {
      fetchOpts.signal = AbortSignal.timeout(5000);
    }
    const res = await fetch(`${previewUrl.replace(/\/+$/, "")}/health`, fetchOpts);
    if (!res.ok) return { healthy: false, status: res.status };
    const data = await res.json().catch(() => ({}));
    return { healthy: Boolean(data?.ok), ready: Boolean(data?.ready), data };
  } catch {
    return { healthy: false };
  }
}

async function launchInferServerInSandbox(env, sandbox) {
  const sandboxId = sandbox.id;
  const warm = isWarmInferenceEnabled(env);
  const autoStopInterval = warm ? 0 : Math.max(1, Number(env.DAYTONA_INFER_AUTO_STOP_MIN || 10));
  const toolboxUrl =
    String(sandbox.toolboxProxyUrl || sandbox.toolbox_proxy_url || "").replace(/\/+$/, "") ||
    (await getToolboxProxyUrl(env, sandboxId));

  const scripts = ["cleanroom.py", "daytona_infer_server.py"];
  await uploadRuntimeScriptsFromR2(env, sandboxId, toolboxUrl, scripts);

  const sessionId = "prosode-infer-srv";
  await toolboxCreateSession(env, sandboxId, toolboxUrl, sessionId);

  const fetchSnippet = buildScriptFetchSnippet(env, scripts);
  const pipArgs = INFER_PIP_PACKAGES.map((p) => `'${p}'`).join(" ");
  const inferBackend = String(env.PROSODE_INFER_BACKEND || "auto").trim() || "auto";
  const enableNli = String(env.PROSODE_ENABLE_NLI_GUARD || "true").trim() || "true";
  const vllmGpuMemUtil = String(env.VLLM_GPU_MEM_UTIL || "0.84").trim() || "0.84";
  // Fast <50ms spec check avoids double-importing torch/transformers before uvicorn when using a pre-baked snapshot
  const depCheckCmd =
    `(python3 -c "import importlib.util as u, jinja2; assert all(u.find_spec(m) for m in ('fastapi','uvicorn','transformers','peft','accelerate','boto3')) and tuple(int(x) for x in jinja2.__version__.split('.')[:3]) >= (3,1,6)" 2>/dev/null || ` +
    `pip install -q -U ${pipArgs} || pip install -q --break-system-packages -U ${pipArgs})`;
  // Ensure vLLM 0.21 (cu13 wheel) finds libcudart.so.13 on cu128 base snapshots (~1s one-time install)
  const cu13Dir = "/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib";
  const vllmCu13Cmd =
    `([ -f ${cu13Dir}/libcudart.so.13 ] || ! python3 -c "import importlib.util as u; assert u.find_spec('vllm')" 2>/dev/null || ` +
    `(pip install -q --no-cache-dir --break-system-packages nvidia-cuda-runtime || true)) && ` +
    `([ -d ${cu13Dir} ] && echo ${cu13Dir} > /etc/ld.so.conf.d/nvidia-cu13.conf && ldconfig || true)`;
  const parts = [
    "mkdir -p /workspace",
    "cd /workspace",
    fetchSnippet || null,
    `export DAYTONA_SANDBOX_ID='${sandboxId}' WARM_INFERENCE='${warm ? "true" : "false"}' DAYTONA_AUTO_STOP_INTERVAL='${autoStopInterval}' PORT='${INFER_PORT}' PROSODE_EAGER_LOAD='true' PROSODE_INFER_BACKEND='${inferBackend}' PROSODE_ENABLE_NLI_GUARD='${enableNli}' VLLM_GPU_MEM_UTIL='${vllmGpuMemUtil}' VLLM_USE_FLASHINFER_SAMPLER='0' VLLM_USE_DEEP_GEMM='0' VLLM_WORKER_MULTIPROC_METHOD='spawn' HF_XET_HIGH_PERFORMANCE='1' LD_LIBRARY_PATH="${cu13Dir}:\${LD_LIBRARY_PATH:-}"`,
    // Guard against duplicate concurrent bootstrap commands while cold pip/uvicorn is already running
    `( [ -f /tmp/prosode_infer.booting ] && kill -0 $(cat /tmp/prosode_infer.booting 2>/dev/null) 2>/dev/null ) || ( echo $$ > /tmp/prosode_infer.booting; ${depCheckCmd} >> /tmp/prosode_infer.log 2>&1 && ${vllmCu13Cmd} >> /tmp/prosode_infer.log 2>&1 && (pgrep -f "daytona_infer_server:app" >/dev/null 2>&1 || uvicorn daytona_infer_server:app --host 0.0.0.0 --port ${INFER_PORT} >> /tmp/prosode_infer.log 2>&1) )`,
  ].filter(Boolean);

  await toolboxExecAsync(env, sandboxId, toolboxUrl, sessionId, parts.join(" && "));
}

async function readCachedInferSandbox(env) {
  const kv = getKvBinding(env);
  if (!kv) return null;
  try {
    const raw = await kv.get(INFER_KV_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

async function writeCachedInferSandbox(env, record) {
  const kv = getKvBinding(env);
  if (!kv) return;
  try {
    await kv.put(INFER_KV_KEY, JSON.stringify({ ...record, updated_at: new Date().toISOString() }));
  } catch {
    // Non-fatal
  }
}

async function clearCachedInferSandbox(env) {
  const kv = getKvBinding(env);
  if (!kv) return;
  try {
    if (typeof kv.delete === "function") {
      await kv.delete(INFER_KV_KEY);
    } else {
      await kv.put(INFER_KV_KEY, "");
    }
  } catch {
    // Non-fatal
  }
}

const DEAD_SANDBOX_STATES = new Set([
  "",
  "unknown",
  "error",
  "build_failed",
  "destroyed",
  "destroying",
  "stopping",
  "archiving",
]);
const STALE_UNHEALTHY_BOOT_MS = 5 * 60 * 1000;

const WARMING_USER_MESSAGE =
  "Prosode's inference engine is starting up from cold start (typically 60-150s when cold; ~2-5s once warm). Poll/retry every 15 seconds.";

/**
 * Ensure an active, healthy `prosode-prod` (`role: infer`) Daytona GPU sandbox is running
 * and return its port-8000 preview URL + preview token.
 * Cold by default (`WARM_INFERENCE=false` -> `autoStopInterval=10`), or warm (`0`) with 1 flag.
 */
export async function ensureInferenceSandbox(env) {
  const warm = isWarmInferenceEnabled(env);
  const desiredAutoStop = warm ? 0 : Math.max(1, Number(env.DAYTONA_INFER_AUTO_STOP_MIN || 10));
  const cached = await readCachedInferSandbox(env);

  let sandbox = null;
  let cachedPreview = null;
  let reusedExisting = false;
  let needsLaunch = false;

  if (cached?.sandbox_id) {
    try {
      const existing = await getSandbox(env, cached.sandbox_id);
      const state = String(existing?.state || "").toLowerCase();
      // Safety check: only manage sandboxes explicitly tagged project=prosode-prod
      const isProsode =
        !existing?.labels?.project || existing.labels.project === PROSODE_PROJECT_LABEL;

      if (!isProsode || DEAD_SANDBOX_STATES.has(state)) {
        // Dead, errored, destroyed, or foreign sandbox: clear KV cleanly and provision a fresh one
        await clearCachedInferSandbox(env);
        sandbox = null;
      } else if (state === "started") {
        // Fast path: check cached preview URL health first
        if (cached.preview_url) {
          const h = await checkInferServerHealth(env, cached.preview_url, cached.preview_token);
          if (h.healthy) {
            if (!h.ready) {
              return {
                ok: false,
                warming: true,
                status: 503,
                sandboxId: existing.id,
                error: WARMING_USER_MESSAGE,
              };
            }
            if (cached.warm_inference !== warm) {
              await setAutoStopInterval(env, existing.id, desiredAutoStop).catch(() => {});
              await writeCachedInferSandbox(env, { ...cached, warm_inference: warm });
            }
            return {
              ok: true,
              sandboxId: existing.id,
              previewUrl: cached.preview_url,
              previewToken: cached.preview_token || "",
              coldStart: false,
            };
          }
        }

        // Cached preview URL failed (e.g. 404/502 or rotated preview token): refresh preview URL and re-check /health once
        const refreshed = await getPortPreviewUrl(env, existing.id, INFER_PORT);
        if (refreshed?.url) {
          const h2 = await checkInferServerHealth(env, refreshed.url, refreshed.token);
          if (h2.healthy) {
            await writeCachedInferSandbox(env, {
              sandbox_id: existing.id,
              preview_url: refreshed.url,
              preview_token: refreshed.token,
              warm_inference: warm,
              boot_started_at: cached.boot_started_at || new Date().toISOString(),
            });
            if (!h2.ready) {
              return {
                ok: false,
                warming: true,
                status: 503,
                sandboxId: existing.id,
                error: WARMING_USER_MESSAGE,
              };
            }
            return {
              ok: true,
              sandboxId: existing.id,
              previewUrl: refreshed.url,
              previewToken: refreshed.token || "",
              coldStart: false,
            };
          }
        }

        // If the same cached sandbox has been unhealthy (404/502) for >5 minutes, replace it cleanly
        const bootTs = cached.boot_started_at ? Date.parse(cached.boot_started_at) : NaN;
        if (Number.isFinite(bootTs) && Date.now() - bootTs > STALE_UNHEALTHY_BOOT_MS) {
          await clearCachedInferSandbox(env);
          sandbox = null;
        } else {
          sandbox = existing;
          cachedPreview = refreshed;
          reusedExisting = true;
          needsLaunch = true;
        }
      } else if (state === "stopped" || state === "paused" || state === "archived") {
        await startSandbox(env, existing.id);
        await writeCachedInferSandbox(env, {
          ...cached,
          sandbox_id: existing.id,
          boot_started_at: new Date().toISOString(),
          warm_inference: warm,
        });
        const waited = await waitForSandboxStarted(env, existing.id, { maxWaitMs: 25000, pollMs: 1500 });
        if (!waited.started) {
          return {
            ok: false,
            warming: true,
            status: 503,
            sandboxId: existing.id,
            error: WARMING_USER_MESSAGE,
          };
        }
        sandbox = waited.sandbox;
        await setAutoStopInterval(env, sandbox.id, desiredAutoStop).catch(() => {});
        reusedExisting = true;
        needsLaunch = true;
      } else if (
        state === "creating" ||
        state === "starting" ||
        state === "restoring" ||
        state === "resuming" ||
        state === "pulling_snapshot" ||
        state === "pending_build" ||
        state === "building_snapshot"
      ) {
        const waited = await waitForSandboxStarted(env, existing.id, { maxWaitMs: 20000, pollMs: 1500 });
        if (!waited.started) {
          return {
            ok: false,
            warming: true,
            status: 503,
            sandboxId: existing.id,
            error: WARMING_USER_MESSAGE,
          };
        }
        sandbox = waited.sandbox;
        reusedExisting = true;
        needsLaunch = true;
      } else {
        // Unknown unrecognized state: clear KV and provision fresh
        await clearCachedInferSandbox(env);
        sandbox = null;
      }
    } catch {
      // Cached sandbox deleted, errored on wake, or unreachable: clear KV and provision a fresh one below
      await clearCachedInferSandbox(env);
      sandbox = null;
      cachedPreview = null;
      reusedExisting = false;
      needsLaunch = false;
    }
  }

  // If reusing an existing cached sandbox that needs launch, verify preview + launch succeed;
  // if the cached sandbox's toolbox/port is dead (404/502/500), clear KV and fall through to provision fresh.
  if (sandbox && reusedExisting && needsLaunch) {
    try {
      const preview = cachedPreview?.url ? cachedPreview : await getPortPreviewUrl(env, sandbox.id, INFER_PORT);
      await writeCachedInferSandbox(env, {
        sandbox_id: sandbox.id,
        preview_url: preview.url,
        preview_token: preview.token,
        warm_inference: warm,
        boot_started_at: cached?.boot_started_at || new Date().toISOString(),
      });
      await launchInferServerInSandbox(env, sandbox);
      const healthDeadline = Date.now() + 12000;
      while (Date.now() < healthDeadline) {
        const h = await checkInferServerHealth(env, preview.url, preview.token);
        if (h.healthy && h.ready) {
          return {
            ok: true,
            sandboxId: sandbox.id,
            previewUrl: preview.url,
            previewToken: preview.token,
            coldStart: true,
          };
        }
        await sleep(1500);
      }
      return {
        ok: false,
        warming: true,
        status: 503,
        sandboxId: sandbox.id,
        error: WARMING_USER_MESSAGE,
      };
    } catch {
      await clearCachedInferSandbox(env);
      sandbox = null;
      cachedPreview = null;
      reusedExisting = false;
      needsLaunch = false;
    }
  }

  // Provision a fresh cold-on-demand inference sandbox if none active/recoverable
  if (!sandbox) {
    const snapshot = String(env.DAYTONA_INFER_SNAPSHOT || "").trim();
    const gpuOrder = parseGpuList(env.DAYTONA_INFER_GPUS, DEFAULT_INFER_GPUS);
    let lastErr = null;
    if (snapshot) {
      try {
        sandbox = await createSandbox(env, buildInferenceSandboxPayload(env, gpuOrder[0]));
      } catch (err) {
        lastErr = err;
      }
    }
    if (!sandbox?.id) {
      const fallbackEnv = snapshot ? { ...env, DAYTONA_INFER_SNAPSHOT: "" } : env;
      for (const gpu of gpuOrder) {
        try {
          sandbox = await createSandbox(fallbackEnv, buildInferenceSandboxPayload(fallbackEnv, gpu));
          break;
        } catch (err) {
          lastErr = err;
        }
      }
    }
    if (!sandbox?.id) {
      return {
        ok: false,
        status: 502,
        error: lastErr?.message || "Failed to provision inference engine capacity. Please retry.",
      };
    }
    const bootStartedAt = new Date().toISOString();
    await writeCachedInferSandbox(env, {
      sandbox_id: sandbox.id,
      preview_url: "",
      preview_token: "",
      warm_inference: warm,
      boot_started_at: bootStartedAt,
    });

    if (String(sandbox.state || "").toLowerCase() !== "started") {
      let waited;
      try {
        waited = await waitForSandboxStarted(env, sandbox.id, { maxWaitMs: 22000, pollMs: 1500 });
      } catch {
        await clearCachedInferSandbox(env);
        return {
          ok: false,
          status: 502,
          error: "Inference engine failed while starting. Please retry.",
        };
      }
      if (!waited.started) {
        return {
          ok: false,
          warming: true,
          status: 503,
          sandboxId: sandbox.id,
          error: WARMING_USER_MESSAGE,
        };
      }
      sandbox = waited.sandbox;
    }
    needsLaunch = true;
  }

  let preview;
  try {
    preview = await getPortPreviewUrl(env, sandbox.id, INFER_PORT);
    await writeCachedInferSandbox(env, {
      sandbox_id: sandbox.id,
      preview_url: preview.url,
      preview_token: preview.token,
      warm_inference: warm,
      boot_started_at: new Date().toISOString(),
    });
  } catch {
    await clearCachedInferSandbox(env);
    return {
      ok: false,
      status: 502,
      error: "Could not obtain inference endpoint URL. Please retry.",
    };
  }

  if (needsLaunch) {
    try {
      await launchInferServerInSandbox(env, sandbox);
    } catch {
      await clearCachedInferSandbox(env);
      return {
        ok: false,
        status: 502,
        error: "Could not launch inference server. Please retry.",
      };
    }
    // Poll /health briefly (up to 12s) in case the server starts quickly from a warm snapshot
    const healthDeadline = Date.now() + 12000;
    while (Date.now() < healthDeadline) {
      const h = await checkInferServerHealth(env, preview.url, preview.token);
      if (h.healthy && h.ready) {
        return {
          ok: true,
          sandboxId: sandbox.id,
          previewUrl: preview.url,
          previewToken: preview.token,
          coldStart: true,
        };
      }
      await sleep(1500);
    }
    return {
      ok: false,
      warming: true,
      status: 503,
      sandboxId: sandbox.id,
      error: WARMING_USER_MESSAGE,
    };
  }

  return {
    ok: true,
    sandboxId: sandbox.id,
    previewUrl: preview.url,
    previewToken: preview.token,
    coldStart: false,
  };
}

async function invokeDaytonaEndpoint(env, path, payload) {
  if (!isDaytonaConfigured(env)) {
    return {
      ok: false,
      configured: false,
      status: 503,
      error: "Inference backend is not configured yet.",
    };
  }

  const startedAt = Date.now();
  const ensured = await ensureInferenceSandbox(env);
  if (!ensured.ok) {
    return {
      ok: false,
      configured: true,
      warming: Boolean(ensured.warming),
      sandboxId: ensured.sandboxId || null,
      status: ensured.status || 503,
      error: ensured.error || "Inference engine temporarily unavailable. Please retry.",
    };
  }

  const url = `${ensured.previewUrl.replace(/\/+$/, "")}${path}`;
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: buildInferAuthHeaders(env, ensured.previewToken),
      body: JSON.stringify(payload),
    });
    const elapsedMs = Date.now() - startedAt;
    const data = await res.json().catch(() => ({}));

    if (!res.ok) {
      const isWarming = res.status === 524 || res.status === 503 || Boolean(data?.warming);
      if (isWarming) {
        // Keep healthy warming sandbox in KV so retries reuse it instead of cold-provisioning a duplicate
        return {
          ok: false,
          configured: true,
          warming: true,
          status: 503,
          sandboxId: ensured.sandboxId,
          error: WARMING_USER_MESSAGE,
        };
      }
      const isDeadProxy = res.status === 502 || (res.status === 404 && !data?.detail);
      if (isDeadProxy) {
        // Clear cached dead sandbox/preview so the retry cleanly recovers or replaces it
        await clearCachedInferSandbox(env);
        return {
          ok: false,
          configured: true,
          warming: true,
          sandboxId: ensured.sandboxId,
          status: 503,
          error: WARMING_USER_MESSAGE,
        };
      }
      return {
        ok: false,
        configured: true,
        sandboxId: ensured.sandboxId,
        status: res.status >= 400 && res.status < 600 ? res.status : 502,
        error: data?.error || data?.detail || `Inference ${path} returned ${res.status}`,
      };
    }

    return {
      ok: true,
      configured: true,
      sandboxId: data.sandbox_id || ensured.sandboxId,
      coldStart: Boolean(ensured.coldStart || data.cold_start),
      latencyMs: Number(data.latency_ms ?? elapsedMs),
      data,
    };
  } catch {
    await clearCachedInferSandbox(env);
    return {
      ok: false,
      configured: true,
      warming: true,
      sandboxId: ensured.sandboxId,
      status: 503,
      error: WARMING_USER_MESSAGE,
    };
  }
}

/**
 * Proxy `POST /infer` to the active (or freshly woken) Daytona GPU inference sandbox.
 */
export async function invokeDaytonaInference(env, payload) {
  return invokeDaytonaEndpoint(env, "/infer", payload);
}

/**
 * Proxy `POST /revise` to the active (or freshly woken) Daytona GPU inference sandbox.
 */
export async function invokeDaytonaRevise(env, payload) {
  return invokeDaytonaEndpoint(env, "/revise", payload);
}
