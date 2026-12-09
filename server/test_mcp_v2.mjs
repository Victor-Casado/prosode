import assert from "node:assert/strict";
import { handleMcpPayload, LATEST_MCP_VERSION } from "./src/mcp.js";
import { cleanSingleSample } from "./src/cleanroom.js";

const mockAuth = { user: { id: "usr_test", email: "founder@prosode.dev" }, apiKey: { id: "key_1" } };

const mockServices = {
  async getAccountStatus() {
    return { ok: true, free_voice_available: true, credit_balance_usd: 20, voices_total: 1, voices_ready: 1 };
  },
  async listVoices() {
    return { ok: true, voices: [{ id: "voc_1", slug: "prosode_founder_x", status: "ready", sample_count: 42 }] };
  },
  previewCleanroom(samples) {
    return { ok: true, input_count: samples.length, kept_count: samples.length, dropped_count: 0, ready_for_training: samples.length >= 5 };
  },
  async createVoice(_u, args) {
    if (args.slug === "paid_voice") {
      return { ok: false, status: 402, voice_id: "voc_paid_1", checkout_url: "https://checkout.stripe.com/c/pay/cs_live_123" };
    }
    return { ok: true, voice: { id: "voc_2", slug: args.slug, status: "queued" }, job: { id: "job_1", status: "queued" } };
  },
  async getVoice(_u, slug) {
    return { ok: true, voice: { id: "voc_1", slug, status: "ready" } };
  },
  async draftInVoice(_a, args) {
    if (args.model === "cold_model") {
      return { ok: false, status: 503, warming: true, retry_after_sec: 20, sandbox_id: "sbx_123", error: "Warming" };
    }
    if (args.model === "broke_model") {
      return { ok: false, status: 402, credit_balance_micros: 0, checkout_url: "https://checkout.stripe.com/c/pay/cs_topup_20", error: "Zero balance" };
    }
    const isTranslate = Boolean(args.source_text);
    return {
      ok: true,
      id: "usg_123",
      model: args.model,
      generation: 1,
      draft: isTranslate
        ? "Shipped v2.4 on Daytona H200 — latency dropped 38% to 410ms. Details at https://prosode.dev, hat tip @alexchen."
        : "Real human-sounding output.",
      ...(isTranslate
        ? {
            faithfulness: {
              anchor_recall: 1.0,
              zero_hallucination: true,
              copy_4gram: 0.14,
              missing_anchors: [],
              hallucinated_tokens: [],
              len_ratio: 0.94,
            },
          }
        : {}),
      ...(args.format ? { inferred_format: args.format } : {}),
      usage: { input_tokens: 40, output_tokens: 22, cost_usd: "0.0001" },
    };
  },
  async reviseInVoice(_a, args) {
    if (args.replacements && !args.feedback && !args.target_span && args.paragraph_index === undefined) {
      let out = args.draft;
      for (const r of args.replacements) {
        out = out.replace(r.find, r.replace);
      }
      return {
        ok: true,
        id: "rev_1",
        model: args.model,
        generation: 1,
        revise_mode: "atomic",
        draft: out,
        applied_replacements: args.replacements.map((r) => ({ ...r, count: 1, match: "exact" })),
        unmatched_replacements: [],
        usage: { input_tokens: 0, output_tokens: 0, total_tokens: 0, cost_usd: "$0.0000" },
      };
    }
    return {
      ok: true,
      id: "rev_2",
      model: args.model,
      generation: 1,
      revise_mode: "reroll_span",
      draft: "Untouched paragraph.\n\nRevised paragraph with Pangram 4.1 detector intact.",
      original_span: args.target_span || "bad span",
      revised_span: "Revised paragraph with Pangram 4.1 detector intact.",
      faithfulness: { anchor_recall: 1.0, zero_hallucination: true, copy_4gram: 0.04, missing_anchors: [], hallucinated_tokens: [], len_ratio: 1.0 },
      usage: { input_tokens: 30, output_tokens: 16, total_tokens: 46, cost_usd: "$0.0001" },
    };
  },
  async saveVoiceEdit(_u, idOrSlug, payload) {
    return {
      ok: true,
      status: 201,
      edit: {
        id: "edt_1",
        voice_id: "voc_1",
        generation: 1,
        verdict: payload.verdict || "edited",
        original_draft: payload.original_draft,
        edited_text: payload.edited_text || payload.original_draft,
        edit_note: payload.edit_note || null,
        source: payload.source || "mcp",
        consumed_in_generation: null,
      },
      voice_slug: idOrSlug,
      generation: 1,
      pending_edits_count: 3,
      recommended_retrain_threshold: 5,
    };
  },
  async listVoiceEdits(_u, idOrSlug, opts) {
    return {
      ok: true,
      voice_id: "voc_1",
      voice_slug: idOrSlug,
      generation: 1,
      pending_count: 3,
      total_count: 3,
      pending_only: Boolean(opts?.pendingOnly),
      edits: [
        {
          id: "edt_1",
          generation: 1,
          verdict: "edited",
          original_draft: "Too wordy opener.",
          edited_text: "Tight opener.",
          edit_note: "shorter opener",
          source: "mcp",
          consumed_in_generation: null,
        },
      ],
    };
  },
  async retrainVoice(_u, idOrSlug, opts) {
    if (idOrSlug === "paid_retrain_voice") {
      return {
        ok: false,
        status: 402,
        voice_id: "voc_retrain_paid",
        voice_slug: idOrSlug,
        target_generation: 2,
        checkout_url: "https://checkout.stripe.com/c/pay/cs_retrain_gen2",
        error: "Credits below $10",
      };
    }
    return {
      ok: true,
      status: 202,
      voice: { id: "voc_1", slug: idOrSlug, status: "ready", generation: 1, pending_edits_count: 3 },
      job_id: "job_gen2",
      generation: 1,
      target_generation: 2,
      zero_downtime: true,
      paid_via: "credits",
      cost_cents: 1000,
      extra_samples_received: Array.isArray(opts?.extra_samples) ? opts.extra_samples.length : 0,
    };
  },
  async deleteVoice(_u, id) {
    return { ok: true, deleted: id };
  },
};

// 1. Initialize negotiates 2025-11-25 and includes data collection + style cloning instructions
const initRes = await handleMcpPayload(
  { jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: "2025-11-25" } },
  mockAuth,
  mockServices
);
assert.equal(initRes.status, 200);
assert.equal(initRes.protocolVersion, "2025-11-25");
assert.equal(initRes.payload.result.protocolVersion, LATEST_MCP_VERSION);
assert.ok(initRes.payload.result.instructions.includes("prosode://collection-playbook"));
assert.ok(initRes.payload.result.instructions.includes("prosode://guide"));
assert.ok(initRes.payload.result.instructions.includes("save_voice_edit"));
assert.ok(initRes.payload.result.instructions.includes("retrain_voice"));
assert.ok(initRes.payload.result.instructions.includes("revise_in_voice"));
assert.ok(initRes.payload.result.instructions.includes("source_text"));
assert.ok(!initRes.payload.result.instructions.includes("NEVER pass a polished AI-written paragraph"));
assert.ok(!initRes.payload.result.instructions.includes("checkout_url"));

// 2. Notification returns 202 with null payload
const notifRes = await handleMcpPayload({ jsonrpc: "2.0", method: "notifications/initialized" }, mockAuth, mockServices);
assert.equal(notifRes.status, 202);
assert.equal(notifRes.payload, null);

// 3. tools/list returns all 11 tools with annotations
const toolsRes = await handleMcpPayload({ jsonrpc: "2.0", id: 2, method: "tools/list" }, mockAuth, mockServices);
const tools = toolsRes.payload.result.tools;
assert.equal(tools.length, 11);
const byName = Object.fromEntries(tools.map((t) => [t.name, t]));
assert.equal(byName.get_account_status.annotations.readOnlyHint, true);
assert.equal(byName.save_voice_edit.annotations.destructiveHint, false);
assert.equal(byName.save_voice_edit.annotations.idempotentHint, false);
assert.equal(byName.list_voice_edits.annotations.readOnlyHint, true);
assert.equal(byName.retrain_voice.annotations.destructiveHint, false);
assert.equal(byName.delete_voice.annotations.destructiveHint, true);
assert.ok(byName.draft_in_voice.inputSchema.properties.source_text);
assert.ok(byName.draft_in_voice.inputSchema.properties.notes);
assert.ok(byName.draft_in_voice.inputSchema.properties.glossary);
assert.ok(byName.draft_in_voice.inputSchema.properties.format);
assert.ok(byName.draft_in_voice.inputSchema.properties.max_chars);
assert.ok(byName.revise_in_voice.inputSchema.properties.mode);
assert.deepEqual(byName.revise_in_voice.inputSchema.properties.mode.enum, ["atomic", "reroll_span", "reroll_full"]);
assert.ok(byName.revise_in_voice.inputSchema.properties.replacement_facts);
assert.ok(byName.revise_in_voice.inputSchema.properties.fix_facts);
assert.ok(byName.revise_in_voice.inputSchema.properties.target_words);
assert.ok(byName.revise_in_voice.inputSchema.properties.max_chars);
assert.ok(byName.revise_in_voice.inputSchema.properties.replacements);
assert.ok(byName.revise_in_voice.inputSchema.properties.target_span);
assert.ok(byName.revise_in_voice.inputSchema.properties.paragraph_index);
assert.ok(byName.revise_in_voice.inputSchema.properties.glossary);
assert.ok(byName.revise_in_voice.description.includes("mode='atomic'"));
assert.ok(byName.revise_in_voice.description.includes("mode='reroll_span'"));
assert.ok(byName.revise_in_voice.description.includes("replacement_facts"));
assert.ok(!byName.revise_in_voice.description.includes("ALWAYS"));
assert.ok(!byName.revise_in_voice.description.includes("NEVER"));
assert.deepEqual(byName.draft_in_voice.inputSchema.required, ["model"]);
assert.deepEqual(byName.revise_in_voice.inputSchema.required, ["model", "draft"]);

// 4. prompts/list (all 5) & prompts/get for browser collection + website style cloning
const promptsRes = await handleMcpPayload({ jsonrpc: "2.0", id: 3, method: "prompts/list" }, mockAuth, mockServices);
assert.equal(promptsRes.payload.result.prompts.length, 5);
const browserPrompt = await handleMcpPayload(
  { jsonrpc: "2.0", id: 4, method: "prompts/get", params: { name: "collect_samples_from_browser", arguments: { source: "linkedin_messages", slug: "prosode_li" } } },
  mockAuth,
  mockServices
);
assert.ok(browserPrompt.payload.result.messages[0].content.text.includes("linkedin_messages"));
const clonePrompt = await handleMcpPayload(
  { jsonrpc: "2.0", id: 5, method: "prompts/get", params: { name: "clone_website_style", arguments: { website_url: "https://stripe.com/blog", slug: "prosode_stripe_blog" } } },
  mockAuth,
  mockServices
);
assert.ok(clonePrompt.payload.result.messages[0].content.text.includes("https://stripe.com/blog"));

// 5. resources/list (all 3) & resources/read prosode://collection-playbook
const resList = await handleMcpPayload({ jsonrpc: "2.0", id: 6, method: "resources/list" }, mockAuth, mockServices);
assert.equal(resList.payload.result.resources.length, 3);
const playbook = await handleMcpPayload(
  { jsonrpc: "2.0", id: 7, method: "resources/read", params: { uri: "prosode://collection-playbook" } },
  mockAuth,
  mockServices
);
assert.ok(playbook.payload.result.contents[0].text.includes("LinkedIn"));
assert.ok(playbook.payload.result.contents[0].text.includes("Clone an Editorial Style"));

// 6. train_voice returns actionable checkout_url + voice_id on 402
const paidTrain = await handleMcpPayload(
  { jsonrpc: "2.0", id: 8, method: "tools/call", params: { name: "train_voice", arguments: { slug: "paid_voice", samples: ["a", "b", "c", "d", "e"] } } },
  mockAuth,
  mockServices
);
assert.equal(paidTrain.payload.result.isError, undefined);
assert.equal(paidTrain.payload.result.structuredContent.payment_required, true);
assert.equal(paidTrain.payload.result.structuredContent.voice_id, "voc_paid_1");
assert.ok(paidTrain.payload.result.structuredContent.checkout_url.startsWith("https://checkout.stripe.com/"));

// 7. draft_in_voice handles cold GPU warming gracefully (no Daytona/sandbox_id leak, honest 60-150s polling)
const warmRes = await handleMcpPayload(
  { jsonrpc: "2.0", id: 9, method: "tools/call", params: { name: "draft_in_voice", arguments: { model: "cold_model", notes: ["test"] } } },
  mockAuth,
  mockServices
);
assert.equal(warmRes.payload.result.isError, undefined);
assert.equal(warmRes.payload.result.structuredContent.warming, true);
assert.equal(warmRes.payload.result.structuredContent.retry_after_sec, 20);
assert.equal("sandbox_id" in warmRes.payload.result.structuredContent, false);
assert.ok(!/daytona/i.test(warmRes.payload.result.structuredContent.message));
assert.ok(warmRes.payload.result.structuredContent.message.includes("150"));

// 8. cleanroom strips quoted Gmail reply chain & mobile signature cleanly
const emailCleaned = cleanSingleSample(
  "Marcus, no mega-prompts. Each client gets their own small model so voices never mix across accounts.\n\nSent from my iPhone\n\nOn Tue, Dec 2, 2026 at 10:14 AM Marcus wrote:\n> Hey do we need one prompt for all 14 clients?"
);
assert.equal(emailCleaned.ok, true);
assert.ok(!emailCleaned.text.includes("Sent from my iPhone"));
assert.ok(!emailCleaned.text.includes("Marcus wrote"));

// 9. draft_in_voice returns actionable $20 checkout_url on 402 zero credit balance
const brokeRes = await handleMcpPayload(
  { jsonrpc: "2.0", id: 10, method: "tools/call", params: { name: "draft_in_voice", arguments: { model: "broke_model", notes: ["test"] } } },
  mockAuth,
  mockServices
);
assert.equal(brokeRes.payload.result.isError, undefined);
assert.equal(brokeRes.payload.result.structuredContent.payment_required, true);
assert.equal(brokeRes.payload.result.structuredContent.amount_usd, 20);
assert.ok(brokeRes.payload.result.structuredContent.checkout_url.startsWith("https://checkout.stripe.com/"));

// 10. save_voice_edit saves edit to cloud with source='mcp' and returns pending count
const saveEditRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 11,
    method: "tools/call",
    params: {
      name: "save_voice_edit",
      arguments: {
        model: "prosode_founder_x",
        original_draft: "Too wordy opener.",
        edited_text: "Tight opener.",
        edit_note: "shorter opener",
        verdict: "edited",
        request_id: "usg_123",
      },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(saveEditRes.payload.result.isError, undefined);
assert.equal(saveEditRes.payload.result.structuredContent.ok, true);
assert.equal(saveEditRes.payload.result.structuredContent.edit.source, "mcp");
assert.equal(saveEditRes.payload.result.structuredContent.pending_edits_count, 3);

// 11. list_voice_edits lists saved edits and pending_count
const listEditsRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 12,
    method: "tools/call",
    params: {
      name: "list_voice_edits",
      arguments: { model: "prosode_founder_x", pending_only: true },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(listEditsRes.payload.result.isError, undefined);
assert.equal(listEditsRes.payload.result.structuredContent.pending_count, 3);
assert.equal(listEditsRes.payload.result.structuredContent.edits.length, 1);

// 12. retrain_voice starts Gen-2 retrain when credits available
const retrainOkRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 13,
    method: "tools/call",
    params: {
      name: "retrain_voice",
      arguments: { model: "prosode_founder_x", extra_samples: ["Extra clean sample line for gen two."] },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(retrainOkRes.payload.result.isError, undefined);
assert.equal(retrainOkRes.payload.result.structuredContent.ok, true);
assert.equal(retrainOkRes.payload.result.structuredContent.target_generation, 2);
assert.equal(retrainOkRes.payload.result.structuredContent.zero_downtime, true);

// 13. retrain_voice handles 402 checkout_url gracefully as non-fatal structuredContent
const retrainPaidRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 14,
    method: "tools/call",
    params: {
      name: "retrain_voice",
      arguments: { model: "paid_retrain_voice" },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(retrainPaidRes.payload.result.isError, undefined);
assert.equal(retrainPaidRes.payload.result.structuredContent.payment_required, true);
assert.equal(retrainPaidRes.payload.result.structuredContent.amount_usd, 10);
assert.equal(retrainPaidRes.payload.result.structuredContent.target_generation, 2);
assert.ok(retrainPaidRes.payload.result.structuredContent.checkout_url.startsWith("https://checkout.stripe.com/"));

// 14. draft_in_voice translates 1-to-1 source_text and returns faithfulness telemetry
const translateRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 15,
    method: "tools/call",
    params: {
      name: "draft_in_voice",
      arguments: {
        model: "prosode_founder_x",
        source_text:
          "We just shipped v2.4 on Daytona H200 GPUs. Median latency dropped 38% to 410ms. Full benchmarks at https://prosode.dev and credit to @alexchen.",
      },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(translateRes.payload.result.isError, undefined);
assert.ok(translateRes.payload.result.structuredContent.draft.includes("https://prosode.dev"));
assert.ok(translateRes.payload.result.structuredContent.draft.includes("@alexchen"));
assert.equal(translateRes.payload.result.structuredContent.faithfulness.anchor_recall, 1.0);
assert.equal(translateRes.payload.result.structuredContent.faithfulness.zero_hallucination, true);
assert.deepEqual(translateRes.payload.result.structuredContent.faithfulness.missing_anchors, []);
assert.deepEqual(translateRes.payload.result.structuredContent.faithfulness.hallucinated_tokens, []);

// 15. draft_in_voice keeps 100% backward compatibility with notes, and guide + prompt reflect 1-to-1 contract
const notesDraftRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 16,
    method: "tools/call",
    params: {
      name: "draft_in_voice",
      arguments: {
        model: "prosode_founder_x",
        notes: ["shipped v2.4", "first voice free"],
      },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(notesDraftRes.payload.result.isError, undefined);
assert.equal(notesDraftRes.payload.result.structuredContent.draft, "Real human-sounding output.");

const guideRes = await handleMcpPayload(
  { jsonrpc: "2.0", id: 17, method: "resources/read", params: { uri: "prosode://guide" } },
  mockAuth,
  mockServices
);
assert.ok(guideRes.payload.result.contents[0].text.includes("Pure Voice Renderer"));
assert.ok(guideRes.payload.result.contents[0].text.includes("Pre-Delivery Editorial QA"));
assert.ok(guideRes.payload.result.contents[0].text.includes("source_text"));

const draftPromptRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 18,
    method: "prompts/get",
    params: { name: "draft_from_notes", arguments: { model: "prosode_founder_x", goal: "Announce v2.4 launch" } },
  },
  mockAuth,
  mockServices
);
assert.ok(draftPromptRes.payload.result.messages[0].content.text.includes("source_text"));
assert.ok(draftPromptRes.payload.result.messages[0].content.text.includes("Pure Voice Prose Renderer"));
assert.ok(draftPromptRes.payload.result.messages[0].content.text.includes("revise_in_voice(mode='atomic')"));

// 16. revise_in_voice handles both instant atomic replacements and targeted span voice-LoRA rerolls
const atomicRevRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 19,
    method: "tools/call",
    params: {
      name: "revise_in_voice",
      arguments: {
        model: "prosode_founder_x",
        draft: "Essay called Pangram 4.1 scored 100% human.",
        replacements: [{ find: "called Pangram 4.1", replace: "scanned on Pangram 4.1" }],
      },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(atomicRevRes.payload.result.isError, undefined);
assert.equal(atomicRevRes.payload.result.structuredContent.revise_mode, "atomic");
assert.equal(atomicRevRes.payload.result.structuredContent.draft, "Essay scanned on Pangram 4.1 scored 100% human.");

const spanRevRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 20,
    method: "tools/call",
    params: {
      name: "revise_in_voice",
      arguments: {
        model: "prosode_founder_x",
        draft: "Untouched paragraph.\n\nBad paragraph.",
        paragraph_index: 1,
        feedback: "Pangram 4.1 is an AI detector.",
        glossary: { "Pangram 4.1": "an AI text detector" },
      },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(spanRevRes.payload.result.isError, undefined);
assert.equal(spanRevRes.payload.result.structuredContent.revise_mode, "reroll_span");
assert.ok(spanRevRes.payload.result.structuredContent.draft.includes("Pangram 4.1 detector intact"));

// 17. OpenAI client detection suppresses checkout_url / commerce fields per OpenAI plugin guidelines
const openAiAuth = {
  ...mockAuth,
  oauth: { id: "tok_oai", client_id: "prs_cli_oai", client_name: "ChatGPT", scope: "mcp:tools offline_access" },
  clientMeta: { userAgent: "openai-mcp/1.0" },
};
const oaiPaidTrain = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 21,
    method: "tools/call",
    params: { name: "train_voice", arguments: { slug: "paid_voice", samples: ["s1", "s2", "s3", "s4", "s5"] } },
  },
  openAiAuth,
  mockServices
);
assert.equal(oaiPaidTrain.payload.result.structuredContent.insufficient_credits, true);
assert.equal(oaiPaidTrain.payload.result.structuredContent.checkout_url, undefined);
assert.equal(oaiPaidTrain.payload.result.structuredContent.info_url, "https://prosode.dev");

const oaiBrokeDraft = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 22,
    method: "tools/call",
    params: { name: "draft_in_voice", arguments: { model: "broke_model", notes: ["test"] } },
  },
  openAiAuth,
  mockServices
);
assert.equal(oaiBrokeDraft.payload.result.structuredContent.insufficient_credits, true);
assert.equal(oaiBrokeDraft.payload.result.structuredContent.checkout_url, undefined);
assert.equal(oaiBrokeDraft.payload.result.structuredContent.info_url, "https://prosode.dev");

console.log("ALL 17 LATE-2026 MCP + 1-TO-1 TRANSLATOR + REVISE_IN_VOICE + OPENAI COMMERCE TESTS PASSED");
