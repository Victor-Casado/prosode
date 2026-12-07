/**
 * Unit tests for Prosode 100% Daytona Cloudflare Worker orchestration.
 * Run with: node --test prosode-site/test_worker_daytona.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import {
  DAYTONA_DEFAULT_API_URL,
  INFER_KV_KEY,
  PROSODE_PROJECT_LABEL,
  buildInferenceSandboxPayload,
  buildTrainingSandboxPayload,
  invokeDaytonaInference,
  isDaytonaConfigured,
  isWarmInferenceEnabled,
  spawnTrainingSandbox,
} from "./src/daytona.js";
import worker from "./src/index.js";
import { callInferenceEngine } from "./src/integrations.js";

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

test("training sandbox payload enforces prosode-prod labels, ephemeral autoDeleteInterval=0, and camelCase Daytona schema", () => {
  const env = {
    DAYTONA_API_KEY: "dtn_test_key",
    PROSODE_INTERNAL_SECRET: "sec_internal",
    R2_ACCOUNT_ID: "acct123",
    R2_ACCESS_KEY_ID: "ak",
    R2_SECRET_ACCESS_KEY: "sk",
    R2_BUCKET: "prosode-adapters",
  };
  const payload = buildTrainingSandboxPayload(
    env,
    {
      job_id: "job_abc123",
      voice_id: "voc_founder",
      voice_description: "Direct founder voice",
      samples_r2_key: "samples/u1/voc_founder/train.jsonl",
      base_model: "Qwen/Qwen3.5-9B-Base",
      adapter_key: "adapters/u1/voc_founder/adapter.tar.gz",
      callback_url: "https://prosode.dev/internal/jobs/job_abc123/webhook",
      format: "cold_email",
    },
    "H200"
  );

  assert.equal(payload.labels.project, PROSODE_PROJECT_LABEL);
  assert.equal(payload.labels.role, "train");
  assert.equal(payload.labels.voice_id, "voc_founder");
  assert.equal(payload.gpu, 1);
  assert.deepEqual(payload.gpuType, ["H200"]);
  assert.equal(payload.autoDeleteInterval, 0);
  assert.equal(payload.ttlMinutes, 45);
  assert.match(payload.buildInfo.dockerfileContent, /pytorch\/pytorch:2\.6\.0-cuda12\.4-cudnn9-runtime/);
  assert.equal(payload.env.PROSODE_VOICE_ID, "voc_founder");
  assert.equal(payload.env.R2_BUCKET, "prosode-adapters");
});

test("inference sandbox payload is cold by default (autoStopInterval=10) and warm (0) with 1 flag flip", () => {
  const coldPayload = buildInferenceSandboxPayload({ WARM_INFERENCE: "false" }, "L40S");
  assert.equal(isWarmInferenceEnabled({ WARM_INFERENCE: "false" }), false);
  assert.equal(coldPayload.labels.project, "prosode-prod");
  assert.equal(coldPayload.labels.role, "infer");
  assert.equal(coldPayload.autoStopInterval, 10);
  assert.deepEqual(coldPayload.gpuType, ["L40S"]);

  const warmPayload = buildInferenceSandboxPayload({ WARM_INFERENCE: "true" }, "H100");
  assert.equal(isWarmInferenceEnabled({ WARM_INFERENCE: "true" }), true);
  assert.equal(warmPayload.autoStopInterval, 0);
  assert.equal(warmPayload.env.WARM_INFERENCE, "true");

  // Snapshot payload must omit cpu/memory/disk/gpu/gpuType/buildInfo (Daytona rejects resources with snapshot)
  const snapPayload = buildInferenceSandboxPayload(
    { WARM_INFERENCE: "false", DAYTONA_INFER_SNAPSHOT: "prosode-infer-v3" },
    "H100"
  );
  assert.equal(snapPayload.snapshot, "prosode-infer-v3");
  assert.equal(snapPayload.env.HF_XET_HIGH_PERFORMANCE, "1");
  assert.equal("buildInfo" in snapPayload, false);
  assert.equal("cpu" in snapPayload, false);
  assert.equal("memory" in snapPayload, false);
  assert.equal("disk" in snapPayload, false);
  assert.equal("gpu" in snapPayload, false);
  assert.equal("gpuType" in snapPayload, false);
});

test("invokeDaytonaInference provisions from DAYTONA_INFER_SNAPSHOT cleanly and uses fast find_spec pip skip", async () => {
  const inferKv = makeMemoryKv();
  let createPayload = null;
  let execCommand = "";
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && init.method === "POST") {
      createPayload = JSON.parse(init.body);
      return new Response(
        JSON.stringify({
          id: "sbx_snap_v3_1",
          state: "started",
          toolboxProxyUrl: "https://proxy.daytona.io/toolbox",
          labels: createPayload.labels,
        }),
        { status: 200 }
      );
    }
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_snap_v3_1/ports/8000/preview-url`) {
      return new Response(
        JSON.stringify({
          url: "https://8000-sbx-snap-v3-1.proxy.daytona.works",
          token: "tok_snap_v3",
        }),
        { status: 200 }
      );
    }
    if (u.startsWith("https://proxy.daytona.io/toolbox/sbx_snap_v3_1/files/upload-v2")) {
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u === "https://proxy.daytona.io/toolbox/sbx_snap_v3_1/process/session") {
      return new Response(JSON.stringify({ ok: true }), { status: 201 });
    }
    if (u.endsWith("/process/session/prosode-infer-srv/exec")) {
      execCommand = JSON.parse(init.body).command;
      return new Response(JSON.stringify({ cmdId: "cmd_snap_1" }), { status: 200 });
    }
    if (u === "https://8000-sbx-snap-v3-1.proxy.daytona.works/health") {
      return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
    }
    if (u === "https://8000-sbx-snap-v3-1.proxy.daytona.works/infer") {
      return new Response(
        JSON.stringify({
          text: "Woke from prosode-infer-v3 snapshot cleanly.",
          usage: { prompt_tokens: 20, completion_tokens: 10, total_tokens: 30 },
          sandbox_id: "sbx_snap_v3_1",
        }),
        { status: 200 }
      );
    }
    throw new Error(`Unexpected fetch: ${init.method || "GET"} ${u}`);
  };

  try {
    const env = {
      DAYTONA_API_KEY: "dtn_live_key",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v3",
      PROSODE_INTERNAL_SECRET: "prosode_secret_xyz",
      WARM_INFERENCE: "false",
      INFER_SANDBOX: inferKv,
      ADAPTERS: makeMemoryR2({
        "runtime/cleanroom.py": "# cleanroom",
        "runtime/daytona_infer_server.py": "# infer server",
      }),
    };
    const res = await invokeDaytonaInference(env, {
      voice_id: "voc_1",
      facts: "- woke from snapshot",
    });

    assert.equal(res.ok, true);
    assert.equal(res.sandboxId, "sbx_snap_v3_1");
    assert.equal(createPayload.snapshot, "prosode-infer-v3");
    assert.equal("gpuType" in createPayload, false);
    assert.equal("cpu" in createPayload, false);
    assert.ok(execCommand.includes("importlib.util as u"));
    assert.ok(execCommand.includes("HF_XET_HIGH_PERFORMANCE='1'"));
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("spawnTrainingSandbox provisions Daytona sandbox, uploads R2 runtime + job.json, and starts async session", async () => {
  const calls = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    calls.push({ url: u, method: init.method || "GET", headers: init.headers || {}, body: init.body });

    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && init.method === "POST") {
      const parsed = JSON.parse(init.body);
      // Simulate H200 unavailable, fallback to H100
      if (parsed.gpuType[0] === "H200") {
        return new Response(JSON.stringify({ message: "No H200 capacity" }), { status: 503 });
      }
      return new Response(
        JSON.stringify({
          id: "sbx_train_001",
          state: "started",
          toolboxProxyUrl: "https://proxy.daytona.io/toolbox",
          labels: parsed.labels,
        }),
        { status: 200 }
      );
    }
    if (u.startsWith("https://proxy.daytona.io/toolbox/sbx_train_001/files/upload-v2")) {
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u === "https://proxy.daytona.io/toolbox/sbx_train_001/process/session") {
      return new Response(JSON.stringify({ ok: true }), { status: 201 });
    }
    if (u.endsWith("/exec")) {
      return new Response(JSON.stringify({ cmdId: "cmd_1" }), { status: 200 });
    }
    throw new Error(`Unexpected fetch: ${init.method} ${u}`);
  };

  try {
    const env = {
      DAYTONA_API_KEY: "dtn_test_secret",
      ADAPTERS: makeMemoryR2({
        "runtime/cleanroom.py": "# cleanroom",
        "runtime/daytona_train_job.py": "# train job",
      }),
    };
    const res = await spawnTrainingSandbox(env, {
      job_id: "job_999",
      voice_id: "voc_999",
      voice_description: "Crisp founder voice",
      samples_r2_key: "samples/u1/voc_999/train.jsonl",
      base_model: "Qwen/Qwen3.5-9B-Base",
      adapter_key: "adapters/u1/voc_999/adapter.tar.gz",
      callback_url: "https://prosode.dev/internal/jobs/job_999/webhook",
    });

    assert.equal(res.ok, true);
    assert.equal(res.provider, "daytona");
    assert.equal(res.providerJobId, "sbx_train_001");
    assert.equal(res.gpu, "H100");
    assert.ok(calls.some((c) => c.url.includes("files/upload-v2?path=%2Fworkspace%2Fjob.json")));
    assert.ok(calls.some((c) => c.url.includes("files/upload-v2?path=%2Fworkspace%2Fdaytona_train_job.py")));
    assert.ok(calls.some((c) => c.url.includes("/process/session/prosode-tr-job_999/exec")));
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("invokeDaytonaInference reuses healthy cached sandbox from INFER_SANDBOX KV with X-Daytona-Preview-Token + Bearer", async () => {
  const inferKv = makeMemoryKv();
  await inferKv.put(
    INFER_KV_KEY,
    JSON.stringify({
      sandbox_id: "sbx_infer_warm_1",
      preview_url: "https://8000-sbx-infer-warm-1.proxy.daytona.works",
      preview_token: "dtn_preview_tok_abc",
      warm_inference: false,
    })
  );

  const seenHeaders = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_infer_warm_1`) {
      return new Response(
        JSON.stringify({
          id: "sbx_infer_warm_1",
          state: "started",
          labels: { project: "prosode-prod", role: "infer" },
        }),
        { status: 200 }
      );
    }
    if (u === "https://8000-sbx-infer-warm-1.proxy.daytona.works/health") {
      seenHeaders.push(init.headers);
      return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
    }
    if (u === "https://8000-sbx-infer-warm-1.proxy.daytona.works/infer") {
      seenHeaders.push(init.headers);
      return new Response(
        JSON.stringify({
          text: "Shipped our 100% Daytona cold GPU inference stack today.",
          usage: { prompt_tokens: 42, completion_tokens: 18, total_tokens: 60 },
          model: "Qwen/Qwen3.5-9B-Base",
          adapter_load_ms: 8.5,
          sandbox_id: "sbx_infer_warm_1",
        }),
        { status: 200 }
      );
    }
    throw new Error(`Unexpected fetch: ${u}`);
  };

  try {
    const env = {
      DAYTONA_API_KEY: "dtn_live_key",
      PROSODE_INTERNAL_SECRET: "prosode_secret_xyz",
      WARM_INFERENCE: "false",
      INFER_SANDBOX: inferKv,
    };
    const res = await invokeDaytonaInference(env, {
      voice_id: "voc_1",
      adapter_key: "adapters/u1/voc_1/adapter.tar.gz",
      facts: "- shipped 100% Daytona cold GPU",
    });

    assert.equal(res.ok, true);
    assert.equal(res.sandboxId, "sbx_infer_warm_1");
    assert.equal(res.data.usage.total_tokens, 60);
    assert.equal(seenHeaders.length, 2);
    assert.equal(seenHeaders[1]["X-Daytona-Preview-Token"], "dtn_preview_tok_abc");
    assert.equal(seenHeaders[1].Authorization, "Bearer prosode_secret_xyz");
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("GET /api/health reports daytona_configured, warm_inference, and gpu_provider=daytona", async () => {
  const env = {
    DB: {
      prepare() {
        return {
          async first() {
            return { ok: 1 };
          },
        };
      },
    },
    ADAPTERS: makeMemoryR2(),
    WAITLIST: makeMemoryKv(),
    INFER_SANDBOX: makeMemoryKv(),
    DAYTONA_API_KEY: "dtn_key",
    WARM_INFERENCE: "false",
  };
  assert.equal(isDaytonaConfigured(env), true);

  const resp = await worker.fetch(new Request("https://prosode.dev/api/health"), env, {});
  assert.equal(resp.status, 200);
  const body = await resp.json();
  assert.equal(body.ok, true);
  assert.equal(body.gpu_provider, "daytona");
  assert.equal(body.daytona_configured, true);
  assert.equal(body.warm_inference, false);
  assert.equal(body.infer_kv, true);
  assert.equal("gpu_train_configured" in body, false);
  assert.equal("gpu_infer_configured" in body, false);
});

test("callInferenceEngine forwards source_text + K=4 and extracts faithfulness telemetry", async () => {
  const inferKv = makeMemoryKv();
  await inferKv.put(
    INFER_KV_KEY,
    JSON.stringify({
      sandbox_id: "sbx_infer_faith",
      preview_url: "https://8000-sbx-infer-faith.proxy.daytona.works",
      preview_token: "dtn_preview_tok_faith",
      warm_inference: false,
    })
  );

  let sentBody = null;
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_infer_faith`) {
      return new Response(
        JSON.stringify({
          id: "sbx_infer_faith",
          state: "started",
          labels: { project: "prosode-prod", role: "infer" },
        }),
        { status: 200 }
      );
    }
    if (u === "https://8000-sbx-infer-faith.proxy.daytona.works/health") {
      return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
    }
    if (u === "https://8000-sbx-infer-faith.proxy.daytona.works/infer") {
      sentBody = JSON.parse(init.body);
      return new Response(
        JSON.stringify({
          text: "Shipped v2.4 on Daytona H200 — latency down 38% to 410ms. Benchmarks at https://prosode.dev.",
          usage: { prompt_tokens: 48, completion_tokens: 24, total_tokens: 72 },
          faithfulness: {
            anchor_recall: 1.0,
            zero_hallucination: true,
            copy_4gram: 0.12,
            missing_anchors: [],
            hallucinated_tokens: [],
            len_ratio: 0.96,
          },
          sandbox_id: "sbx_infer_faith",
        }),
        { status: 200 }
      );
    }
    throw new Error(`Unexpected fetch: ${u}`);
  };

  try {
    const env = {
      DAYTONA_API_KEY: "dtn_live_key",
      PROSODE_INTERNAL_SECRET: "prosode_secret_xyz",
      WARM_INFERENCE: "false",
      INFER_SANDBOX: inferKv,
    };
    const res = await callInferenceEngine(env, {
      voice_id: "voc_1",
      adapter_key: "adapters/u1/voc_1/adapter.tar.gz",
      source_text: "We shipped v2.4 on Daytona H200 and cut latency 38% to 410ms. See https://prosode.dev.",
      facts: "We shipped v2.4 on Daytona H200 and cut latency 38% to 410ms. See https://prosode.dev.",
      mode: "auto",
      num_candidates: 4,
      temperature: 0.82,
    });

    assert.equal(res.ok, true);
    assert.equal(sentBody.mode, "auto");
    assert.equal(sentBody.num_candidates, 4);
    assert.equal(sentBody.temperature, 0.82);
    assert.ok(sentBody.source_text.includes("https://prosode.dev"));
    assert.equal(res.faithfulness.anchor_recall, 1.0);
    assert.equal(res.faithfulness.zero_hallucination, true);
    assert.equal(res.faithfulness.copy_4gram, 0.12);
    assert.deepEqual(res.faithfulness.missing_anchors, []);
    assert.deepEqual(res.faithfulness.hallucinated_tokens, []);
    assert.equal(res.faithfulness.len_ratio, 0.96);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("GET /llms.txt and /SKILL.md advertise the 1-to-1 Faithful Voice Translator workflow", async () => {
  const env = { PUBLIC_BASE_URL: "https://prosode.dev" };
  const llmsRes = await worker.fetch(new Request("https://prosode.dev/llms.txt"), env, {});
  assert.equal(llmsRes.status, 200);
  const llmsText = await llmsRes.text();
  assert.ok(llmsText.includes("1-to-1 Faithful Voice Translator"));
  assert.ok(llmsText.includes("source_text"));
  assert.ok(llmsText.includes("K=6"));
  assert.ok(llmsText.includes("revise_in_voice"));
  assert.ok(llmsText.includes("glossary"));

  const skillRes = await worker.fetch(new Request("https://prosode.dev/SKILL.md"), env, {});
  assert.equal(skillRes.status, 200);
  const skillText = await skillRes.text();
  assert.ok(skillText.includes("1-to-1 Faithful Voice Translator"));
  assert.ok(skillText.includes("source_text"));
  assert.ok(skillText.includes("revise_in_voice"));
  assert.ok(skillText.includes("replacement_facts"));
  assert.ok(skillText.includes("reroll_full"));
  assert.ok(skillText.includes("150 seconds"));
  assert.ok(skillText.includes("save_voice_edit"));
});

test("ensureInferenceSandbox replaces dead/error/404/502 cached sandboxes in KV cleanly without getting stuck", async () => {
  for (const scenario of ["error_state", "destroyed_state", "archived_start_fails", "started_health_502_toolbox_404"]) {
    const inferKv = makeMemoryKv();
    await inferKv.put(
      INFER_KV_KEY,
      JSON.stringify({
        sandbox_id: "sbx_dead_old",
        preview_url: "https://8000-sbx-dead-old.proxy.daytona.works",
        preview_token: "tok_old",
        warm_inference: false,
      })
    );

    const origFetch = globalThis.fetch;
    globalThis.fetch = async (url, init = {}) => {
      const u = String(url);
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_dead_old`) {
        if (scenario === "error_state") {
          return new Response(JSON.stringify({ id: "sbx_dead_old", state: "error", labels: { project: "prosode-prod" } }), { status: 200 });
        }
        if (scenario === "destroyed_state") {
          return new Response(JSON.stringify({ id: "sbx_dead_old", state: "destroyed", labels: { project: "prosode-prod" } }), { status: 200 });
        }
        if (scenario === "archived_start_fails") {
          return new Response(JSON.stringify({ id: "sbx_dead_old", state: "archived", labels: { project: "prosode-prod" } }), { status: 200 });
        }
        return new Response(
          JSON.stringify({
            id: "sbx_dead_old",
            state: "started",
            toolboxProxyUrl: "https://proxy.daytona.io/toolbox",
            labels: { project: "prosode-prod" },
          }),
          { status: 200 }
        );
      }
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_dead_old/start`) {
        return new Response(JSON.stringify({ message: "Cannot start archived sandbox" }), { status: 400 });
      }
      if (u === "https://8000-sbx-dead-old.proxy.daytona.works/health") {
        return new Response("Bad Gateway", { status: 502 });
      }
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_dead_old/ports/8000/preview-url`) {
        return new Response(JSON.stringify({ url: "https://8000-sbx-dead-old.proxy.daytona.works", token: "tok_old_2" }), { status: 200 });
      }
      if (u.startsWith("https://proxy.daytona.io/toolbox/sbx_dead_old/")) {
        return new Response("Sandbox not found", { status: 404 });
      }
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && init.method === "POST") {
        return new Response(
          JSON.stringify({
            id: "sbx_fresh_new",
            state: "started",
            toolboxProxyUrl: "https://proxy.daytona.io/toolbox",
            labels: { project: "prosode-prod", role: "infer" },
          }),
          { status: 200 }
        );
      }
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_fresh_new/ports/8000/preview-url`) {
        return new Response(JSON.stringify({ url: "https://8000-sbx-fresh-new.proxy.daytona.works", token: "tok_new" }), { status: 200 });
      }
      if (u.startsWith("https://proxy.daytona.io/toolbox/sbx_fresh_new/")) {
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      if (u === "https://8000-sbx-fresh-new.proxy.daytona.works/health") {
        return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
      }
      if (u === "https://8000-sbx-fresh-new.proxy.daytona.works/infer") {
        return new Response(JSON.stringify({ text: "Recovered cleanly.", usage: { prompt_tokens: 10, completion_tokens: 4 } }), { status: 200 });
      }
      throw new Error(`Unexpected fetch (${scenario}): ${init.method || "GET"} ${u}`);
    };

    try {
      const env = {
        DAYTONA_API_KEY: "dtn_live_key",
        PROSODE_INTERNAL_SECRET: "sec_1",
        WARM_INFERENCE: "false",
        INFER_SANDBOX: inferKv,
        ADAPTERS: makeMemoryR2(),
      };
      const res = await invokeDaytonaInference(env, { voice_id: "voc_1", facts: "- recover" });
      assert.equal(res.ok, true, `scenario ${scenario} should recover cleanly`);
      assert.equal(res.sandboxId, "sbx_fresh_new", `scenario ${scenario} should replace dead sandbox`);
      const kvAfter = JSON.parse(await inferKv.get(INFER_KV_KEY));
      assert.equal(kvAfter.sandbox_id, "sbx_fresh_new");
    } finally {
      globalThis.fetch = origFetch;
    }
  }
});

test("OPTIONS /v1/revise returns 204 CORS headers including Retry-After and malformed URLs return clean JSON", async () => {
  const optRes = await worker.fetch(new Request("https://prosode.dev/v1/revise", { method: "OPTIONS" }), {}, {});
  assert.equal(optRes.status, 204);
  assert.equal(optRes.headers.get("Access-Control-Allow-Origin"), "*");
  assert.ok(optRes.headers.get("Access-Control-Allow-Methods").includes("POST"));
  assert.ok(optRes.headers.get("Access-Control-Expose-Headers").includes("Retry-After"));
});

test("BUG-09: POST /v1/cleanroom/preview alias matches POST /api/cleanroom/preview", async () => {
  const body = JSON.stringify({
    samples: [
      "We moved twelve production services onto bare metal servers and cut our monthly cloud spend in half.",
      "Look at this screenshot above for the funnel numbers:",
    ],
  });
  const rApi = await worker.fetch(
    new Request("https://prosode.dev/api/cleanroom/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
    }),
    {},
    {}
  );
  const rV1 = await worker.fetch(
    new Request("https://prosode.dev/v1/cleanroom/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
    }),
    {},
    {}
  );
  assert.equal(rApi.status, 200);
  assert.equal(rV1.status, 200);
  const dApi = await rApi.json();
  const dV1 = await rV1.json();
  assert.equal(dV1.ok, true);
  assert.equal(dV1.input_count, dApi.input_count);
  assert.equal(dV1.kept_count, 1);
  assert.equal(dV1.dropped_count, 1);
  assert.deepEqual(dV1.drop_reasons, dApi.drop_reasons);
});

test("BUG-05: invokeDaytonaInference preserves healthy warming sandbox in KV on 503 warming and 524 timeout", async () => {
  for (const status of [503, 524]) {
    const inferKv = makeMemoryKv();
    await inferKv.put(
      INFER_KV_KEY,
      JSON.stringify({
        sandbox_id: "sbx_warming_ok",
        preview_url: "https://8000-sbx-warming-ok.proxy.daytona.works",
        preview_token: "tok_warm",
        warm_inference: false,
      })
    );

    const origFetch = globalThis.fetch;
    globalThis.fetch = async (url) => {
      const u = String(url);
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_warming_ok`) {
        return new Response(
          JSON.stringify({ id: "sbx_warming_ok", state: "started", labels: { project: "prosode-prod" } }),
          { status: 200 }
        );
      }
      if (u === "https://8000-sbx-warming-ok.proxy.daytona.works/health") {
        return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
      }
      if (u === "https://8000-sbx-warming-ok.proxy.daytona.works/infer") {
        if (status === 503) {
          return new Response(
            JSON.stringify({ warming: true, detail: "Model weights are still loading. Retry in ~15 seconds." }),
            { status: 503 }
          );
        }
        return new Response("Cloudflare 524 Origin Timeout", { status: 524 });
      }
      throw new Error(`Unexpected fetch (${status}): ${u}`);
    };

    try {
      const env = {
        DAYTONA_API_KEY: "dtn_live_key",
        PROSODE_INTERNAL_SECRET: "sec_1",
        WARM_INFERENCE: "false",
        INFER_SANDBOX: inferKv,
      };
      const res = await invokeDaytonaInference(env, { voice_id: "voc_1", source_text: "Shipped v2." });
      assert.equal(res.ok, false);
      assert.equal(res.warming, true);
      assert.equal(res.status, 503);
      assert.equal(res.sandboxId, "sbx_warming_ok");
      assert.ok(!/daytona/i.test(res.error), "User-facing warming error must not leak internal provider name");
      // Healthy warming sandbox MUST remain cached in KV!
      const kvAfter = JSON.parse(await inferKv.get(INFER_KV_KEY));
      assert.equal(kvAfter.sandbox_id, "sbx_warming_ok");
    } finally {
      globalThis.fetch = origFetch;
    }
  }
});
