/**
 * Prosode Streamable HTTP MCP Server (`POST /v1/mcp`) - Late-2026 Spec
 *
 * Implements MCP Streamable HTTP JSON-RPC 2.0 with:
 *  - Dynamic protocol version negotiation (2025-11-25, 2025-06-18, 2025-03-26, 2024-11-05)
 *  - Rich `initialize.result.instructions` for zero-friction agent onboarding
 *  - 10 workspace tools with late-2026 annotations (readOnlyHint, destructiveHint, idempotentHint):
 *      get_account_status, list_voices, preview_cleanroom, train_voice,
 *      get_voice_status, draft_in_voice, save_voice_edit, list_voice_edits,
 *      retrain_voice, delete_voice
 *  - Built-in MCP Prompts (`prompts/list`, `prompts/get`)
 *  - Built-in MCP Resources (`resources/list`, `resources/read`)
 */

export const SUPPORTED_MCP_VERSIONS = [
  "2025-11-25",
  "2025-06-18",
  "2025-03-26",
  "2024-11-05",
];

export const LATEST_MCP_VERSION = SUPPORTED_MCP_VERSIONS[0];

/**
 * Detect OpenAI (ChatGPT / Codex) MCP clients so commerce/checkout links and
 * pricing prompts are suppressed per OpenAI plugin directory guidelines.
 */
export function isOpenAIClient(auth) {
  const hay = [
    auth?.clientMeta?.userAgent || "",
    auth?.oauth?.client_name || "",
    auth?.oauth?.redirect_uris_json || "",
    auth?.oauth?.client_id || "",
  ]
    .join(" ")
    .toLowerCase();
  return /\b(openai|chatgpt|codex)\b/.test(hay) || hay.includes("chatgpt.com") || hay.includes("openai.com");
}

export const MCP_SERVER_INSTRUCTIONS = [
  "Prosode trains private writing-style models on 20-200 real text samples per channel (~3 min training) and renders drafts in a writer's own cadence.",
  "",
  "Workflow overview (see `prosode://guide` and `prosode://collection-playbook` for full details):",
  "1. Check workspace state with `get_account_status` and `list_voices` (read-only) to inspect existing voice slugs and readiness.",
  "2. Collect 20-150 clean single-channel writing samples from one register (for example: direct emails, Slack replies, X posts, or essays) and preview them with `preview_cleanroom` before calling `train_voice`.",
  "3. Poll `get_voice_status` every 20-30s until `status === \"ready\"` (~3 minutes).",
  "4. Call `draft_in_voice` with clear factual bullet points via `notes` (or a complete factual `source_text`) plus optional `glossary` terms and `context` (up to 32k tokens). If a call returns `warming: true`, retry every 15s (up to 150s when cold; ~2-5s warm).",
  "5. Use `revise_in_voice` for targeted atomic token replacements (`mode='atomic'`) or paragraph/span regeneration (`mode='reroll_span'` with positive `replacement_facts`).",
  "6. Log approved or user-edited drafts via `save_voice_edit` and trigger zero-downtime Generation 2+ retraining via `retrain_voice`.",
].join("\n");

export const MCP_TOOLS = [
  {
    name: "get_account_status",
    title: "Get account status",
    description:
      "Return the authenticated Prosode workspace's free-voice availability, remaining credit balance, and voice counts.",
    inputSchema: {
      type: "object",
      properties: {},
      additionalProperties: false,
    },
    annotations: {
      title: "Get Prosode account status",
      readOnlyHint: true,
      destructiveHint: false,
      idempotentHint: true,
      openWorldHint: false,
    },
  },
  {
    name: "list_voices",
    title: "List voice models",
    description:
      "View all custom fine-tuned voice models in the authenticated Prosode workspace, including each model's slug, channel context_type, training status, and clean sample count.",
    inputSchema: {
      type: "object",
      properties: {},
      additionalProperties: false,
    },
    annotations: {
      title: "List custom voice models",
      readOnlyHint: true,
      destructiveHint: false,
      idempotentHint: true,
      openWorldHint: false,
    },
  },
  {
    name: "preview_cleanroom",
    title: "Preview text cleanup",
    description:
      "Run Prosode's Zero-Orphan Cleanroom filter on candidate writing samples in dry-run mode before training. Shows how many samples pass versus get dropped for quotes, signatures, broken links, or missing image references without spending credits.",
    inputSchema: {
      type: "object",
      required: ["samples"],
      properties: {
        samples: {
          type: "array",
          items: { type: "string" },
          description: "Array of raw writing examples to inspect before calling train_voice.",
        },
      },
      additionalProperties: false,
    },
    annotations: {
      title: "Preview writing sample cleanup",
      readOnlyHint: true,
      destructiveHint: false,
      idempotentHint: true,
      openWorldHint: false,
    },
  },
  {
    name: "train_voice",
    title: "Train custom voice model",
    description:
      "Filter writing samples with Prosode's Zero-Orphan Cleanroom and start private fine-tuning (~3 minutes) for a new channel-specific writing-style model.",
    inputSchema: {
      type: "object",
      required: ["slug", "samples"],
      properties: {
        slug: {
          type: "string",
          description: "Short lowercase model identifier (2-48 chars) such as prosode_cold_email, prosode_x, or prosode_blog.",
        },
        display_name: {
          type: "string",
          description: "Optional human-readable label for this voice.",
        },
        voice_description: {
          type: "string",
          description: "Optional short description of the voice cadence, audience, or register.",
        },
        context_type: {
          type: "string",
          enum: ["cold_email", "x_post", "article", "announcement", "general"],
          description: "Channel or writing format for this voice model.",
          default: "general",
        },
        samples: {
          type: "array",
          items: { type: "string" },
          description: "20 to 200 real examples the user actually wrote for this single channel (minimum 5 clean samples required).",
        },
      },
      additionalProperties: false,
    },
    annotations: {
      title: "Train a new custom voice model",
      readOnlyHint: false,
      destructiveHint: false,
      idempotentHint: false,
      openWorldHint: true,
    },
  },
  {
    name: "get_voice_status",
    title: "Get voice training status",
    description:
      "See live training status (queued, cleaning, training, ready, failed), progress percentage, cleanroom stats, and error details for a voice model.",
    inputSchema: {
      type: "object",
      properties: {
        voice_id: {
          type: "string",
          description: "Voice ID (voc_...) or model slug (e.g. prosode_cold_email).",
        },
        slug: {
          type: "string",
          description: "Alias for voice_id using the voice model slug.",
        },
      },
      additionalProperties: false,
    },
    annotations: {
      title: "Check voice model status",
      readOnlyHint: true,
      destructiveHint: false,
      idempotentHint: true,
      openWorldHint: false,
    },
  },
  {
    name: "draft_in_voice",
    title: "Translate or draft text in voice",
    description:
      "Render factual bullet points (`notes`) or translate an existing draft (`source_text`) into one of the workspace's fine-tuned Prosode writing-style models with anchor-recall and NLI faithfulness verification. Infers output format (tagline, title, subtitle, email, or prose) when `format` is `'auto'`, and accepts optional `glossary` terms and up to 32k tokens of background `context`.",
    inputSchema: {
      type: "object",
      required: ["model"],
      properties: {
        model: {
          type: "string",
          description: "Ready voice model slug or ID (e.g. prosode_cold_email).",
        },
        notes: {
          type: "array",
          items: { type: "string" },
          description:
            "Preferred when drafting from scratch: clear, unpolished factual bullet points (plain facts, exact numbers/URLs, explicit who-does-what, no prose polish) so Prosode composes in the target voice's real cadence.",
        },
        source_text: {
          type: "string",
          description:
            "Use when translating an existing draft 1-to-1: complete, 100%-accurate draft containing every exact fact, number, dollar figure, name, URL, and @handle.",
        },
        glossary: {
          type: "object",
          additionalProperties: { type: "string" },
          description:
            "Optional key-value map explaining unfamiliar proper nouns, products, or acronyms (e.g. {\"Pangram 4.1\": \"an AI text detector\", \"prosode.dev\": \"voice-model web app\"}) so the pre-RLHF base model uses them accurately.",
        },
        format: {
          type: "string",
          description:
            "Optional output shape override: 'auto' (default, innately infers tagline/title/subtitle/email/prose from your input), or explicit values like 'tagline', 'title', 'subtitle', 'email', 'prose', 'essay', 'x_post', 'announcement'.",
          default: "auto",
        },
        context: {
          type: "string",
          description: "Optional background context such as a prior email thread, CRM notes, or reference doc (up to 32k tokens). Put the piece's purpose and audience here, not in `notes` or `source_text`.",
        },
        mode: {
          type: "string",
          enum: ["auto", "translate", "notes"],
          description: "Optional mode: 'auto' (default), 'translate', or 'notes'.",
          default: "auto",
        },
        target_words: {
          type: "integer",
          description: "Optional target word count override (auto-inferred from input length by default).",
          minimum: 3,
          maximum: 2000,
        },
        max_chars: {
          type: "integer",
          description: "Optional maximum character budget (e.g. 280 for X posts; enforced via complete-sentence ranking & trimming without mid-word clipping).",
          minimum: 20,
          maximum: 20000,
        },
        max_tokens: {
          type: "integer",
          description: "Optional maximum output tokens (default 512, max 4096).",
          minimum: 16,
          maximum: 4096,
        },
      },
      additionalProperties: false,
    },
    annotations: {
      title: "Translate draft into trained voice",
      readOnlyHint: false,
      destructiveHint: false,
      idempotentHint: false,
      openWorldHint: true,
    },
  },
  {
    name: "revise_in_voice",
    title: "Patch or re-roll a Prosode draft in voice",
    description:
      "Apply targeted edits to a Prosode draft without rewriting outside the trained voice model. Supports instant substring patches (`mode='atomic'` with `replacements`), targeted paragraph or span regeneration (`mode='reroll_span'` with `target_span` or `paragraph_index` and positive `replacement_facts`), and full-draft regeneration (`mode='reroll_full'`).",
    inputSchema: {
      type: "object",
      required: ["model", "draft"],
      properties: {
        model: {
          type: "string",
          description: "Ready voice model slug or ID (e.g. prosode_cold_email).",
        },
        draft: {
          type: "string",
          description: "Current draft text returned by draft_in_voice.",
        },
        mode: {
          type: "string",
          enum: ["atomic", "reroll_span", "reroll_full"],
          description:
            "Optional revision mode (auto-inferred if omitted): 'atomic' ($0 edge replacements), 'reroll_span' (regenerate one targeted span/paragraph), or 'reroll_full' (regenerate the full draft when editing facts across multiple paragraphs).",
        },
        source_text: {
          type: "string",
          description: "Optional updated or original factual source_text for faithfulness verification (or full-draft regeneration in mode='reroll_full').",
        },
        replacements: {
          type: "array",
          items: {
            type: "object",
            required: ["find", "replace"],
            properties: {
              find: { type: "string", description: "Exact substring in draft to replace." },
              replace: { type: "string", description: "Atomic replacement text (word, number, or short phrase)." },
              count: { type: "integer", description: "Max occurrences to replace (default 1; 0 for all)." },
            },
            additionalProperties: false,
          },
          description:
            "Instant $0 atomic token/phrase patches executed at the edge without waking the GPU (can also be combined with target_span/paragraph_index in one call).",
        },
        target_span: {
          type: "string",
          description: "Exact paragraph or substring inside draft to re-roll using the voice LoRA (surrounding text stays verbatim).",
        },
        paragraph_index: {
          type: "integer",
          description: "0-based paragraph index inside draft to re-roll using the voice LoRA (negative indices count from the end).",
        },
        replacement_facts: {
          type: "string",
          description:
            "Preferred positive factual content for the revised span (or full draft in reroll_full). Pass ONLY the positive facts that belong in the revised text — NEVER editing instructions like 'make it shorter' or 'remove X'.",
        },
        fix_facts: {
          type: "string",
          description: "Backwards-compatible alias for replacement_facts (positive facts only).",
        },
        feedback: {
          type: "string",
          description:
            "Deprecated and ignored for the base-model prompt (pre-RLHF base models cannot follow editing instructions). Translate edits into positive replacement_facts instead.",
        },
        glossary: {
          type: "object",
          additionalProperties: { type: "string" },
          description: "Optional terms to preserve exact spelling and whitelist in faithfulness checks (definitions are never parroted into prose).",
        },
        target_words: {
          type: "integer",
          description: "Optional target word count for the revised span or draft.",
          minimum: 3,
          maximum: 2000,
        },
        max_chars: {
          type: "integer",
          description: "Optional maximum character budget for the revised span or draft.",
          minimum: 20,
          maximum: 20000,
        },
        format: {
          type: "string",
          description: "Optional format override ('auto' default).",
          default: "auto",
        },
        context: {
          type: "string",
          description: "Optional extra background context.",
        },
        max_tokens: {
          type: "integer",
          description: "Optional maximum output tokens for span re-roll (default 512).",
          minimum: 16,
          maximum: 4096,
        },
      },
      additionalProperties: false,
    },
    annotations: {
      title: "Fix or re-roll a draft in trained voice",
      readOnlyHint: false,
      destructiveHint: false,
      idempotentHint: false,
      openWorldHint: true,
    },
  },
  {
    name: "save_voice_edit",
    title: "Save voice edit to cloud",
    description:
      "Save a user's or agent's edited, approved, or rejected draft to the cloud for that voice model so Prosode can learn from corrections and queue them for Generation 2+ retraining.",
    inputSchema: {
      type: "object",
      required: ["original_draft"],
      properties: {
        model: {
          type: "string",
          description: "Voice model slug or ID (e.g. prosode_cold_email).",
        },
        slug: {
          type: "string",
          description: "Alias for model using the voice slug.",
        },
        original_draft: {
          type: "string",
          description: "Exact draft text returned by draft_in_voice.",
        },
        edited_text: {
          type: "string",
          description: "Exact final edited text after human/agent revisions (defaults to original_draft when verdict is 'approved').",
        },
        notes: {
          type: "string",
          description: "Optional original bullet notes used to generate the draft.",
        },
        edit_note: {
          type: "string",
          description: "Optional 1-line note explaining what phrasing tic or tone issue was corrected.",
        },
        verdict: {
          type: "string",
          enum: ["edited", "approved", "rejected"],
          description: "Feedback verdict: 'edited' (default, 2x upsampled in Gen 2+), 'approved', or 'rejected'.",
          default: "edited",
        },
        request_id: {
          type: "string",
          description: "Optional request_id returned by draft_in_voice.",
        },
      },
      additionalProperties: false,
    },
    annotations: {
      title: "Save edited draft for Generation 2+ training",
      readOnlyHint: false,
      destructiveHint: false,
      idempotentHint: false,
      openWorldHint: false,
    },
  },
  {
    name: "list_voice_edits",
    title: "List saved cloud edits",
    description:
      "List saved cloud edits (original draft, final edited text, verdict, and edit notes) plus the pending edit count queued for the next generation retrain of a voice model.",
    inputSchema: {
      type: "object",
      properties: {
        model: {
          type: "string",
          description: "Voice model slug or ID.",
        },
        slug: {
          type: "string",
          description: "Alias for model using the voice slug.",
        },
        voice_id: {
          type: "string",
          description: "Alias for model using the voice ID.",
        },
        pending_only: {
          type: "boolean",
          description: "If true, return only edits not yet consumed in a newer generation.",
          default: false,
        },
        limit: {
          type: "integer",
          description: "Maximum number of edits to return (default 50, max 200).",
          minimum: 1,
          maximum: 200,
        },
      },
      additionalProperties: false,
    },
    annotations: {
      title: "List cloud edits for a voice",
      readOnlyHint: true,
      destructiveHint: false,
      idempotentHint: true,
      openWorldHint: false,
    },
  },
  {
    name: "retrain_voice",
    title: "Retrain voice (Generation 2+)",
    description:
      "Start a zero-downtime Generation 2+ retrain for an existing voice model using saved cloud edits (2x weight on pending corrections), optional `additional_samples`, and/or an updated `voice_description`. The active generation remains available while the next generation trains.",
    inputSchema: {
      type: "object",
      properties: {
        model: {
          type: "string",
          description: "Voice model slug or ID to retrain.",
        },
        slug: {
          type: "string",
          description: "Alias for model using the voice slug.",
        },
        voice_id: {
          type: "string",
          description: "Alias for model using the voice ID.",
        },
        voice_description: {
          type: "string",
          description: "Optional updated voice description saved onto the voice and passed to training.",
        },
        additional_samples: {
          type: "array",
          items: { type: "string" },
          description: "Optional additional writing examples to clean and append alongside original samples and cloud edits.",
        },
        extra_samples: {
          type: "array",
          items: { type: "string" },
          description: "Alias for additional_samples.",
        },
      },
      additionalProperties: false,
    },
    annotations: {
      title: "Retrain voice into next generation",
      readOnlyHint: false,
      destructiveHint: false,
      idempotentHint: false,
      openWorldHint: true,
    },
  },
  {
    name: "delete_voice",
    title: "Delete voice model",
    description:
      "Permanently delete a custom voice model and its adapter weights from your Prosode workspace.",
    inputSchema: {
      type: "object",
      required: ["voice_id"],
      properties: {
        voice_id: {
          type: "string",
          description: "Voice ID (voc_...) or model slug to delete.",
        },
      },
      additionalProperties: false,
    },
    annotations: {
      title: "Delete a voice model",
      readOnlyHint: false,
      destructiveHint: true,
      idempotentHint: true,
      openWorldHint: false,
    },
  },
];

export const MCP_PROMPTS = [
  {
    name: "onboard_and_train_voice",
    description:
      "End-to-end onboarding workflow: inspect workspace, offer automated data collection (browser scrape of sent emails/LinkedIn/X, local files, OR cloning a public website's editorial style), verify with cleanroom, train, and test draft.",
    arguments: [
      {
        name: "channel",
        description: "Target writing channel: cold_email, x_post, article, announcement, or general.",
        required: false,
      },
      {
        name: "slug",
        description: "Desired voice model slug (e.g. prosode_cold_email or prosode_x).",
        required: false,
      },
    ],
  },
  {
    name: "collect_samples_from_browser",
    description:
      "Guide the agent to automate a browser (on the user's logged-in Gmail, Outlook, LinkedIn, or X session) to collect 20-100 of the user's own sent messages/posts cleanly without manual copy-paste.",
    arguments: [
      {
        name: "source",
        description: "Platform to collect from (e.g. gmail_sent, linkedin_messages, linkedin_posts, x_posts).",
        required: true,
      },
      {
        name: "slug",
        description: "Target voice slug to train once collected (e.g. prosode_cold_email).",
        required: false,
      },
    ],
  },
  {
    name: "clone_website_style",
    description:
      "Fetch 20-150 clean articles or pages from a public website/blog whose writing style the user admires, train a style-reference voice model, and draft original content for the user's own business in that cadence.",
    arguments: [
      {
        name: "website_url",
        description: "Public website, blog, changelog, or newsletter URL whose writing style to clone.",
        required: true,
      },
      {
        name: "slug",
        description: "Target voice slug (e.g. prosode_editorial_style).",
        required: false,
      },
    ],
  },
  {
    name: "draft_from_notes",
    description:
      "Write a complete, 100%-accurate source_text draft (preserving every fact, number, name, URL, and @handle) and translate it 1-to-1 via draft_in_voice using the user's trained voice model.",
    arguments: [
      {
        name: "model",
        description: "Voice model slug to draft with (e.g. prosode_cold_email).",
        required: true,
      },
      {
        name: "goal",
        description: "What the user wants to say or respond to.",
        required: true,
      },
    ],
  },
  {
    name: "audit_voice_samples",
    description:
      "Run preview_cleanroom on a candidate corpus and report how many clean examples pass before committing to a training run.",
    arguments: [
      {
        name: "channel",
        description: "Channel the samples come from (cold_email, x_post, article, etc.).",
        required: false,
      },
    ],
  },
];

export const MCP_RESOURCES = [
  {
    uri: "prosode://guide",
    name: "Prosode Agent Operating Guide",
    description:
      "Complete instructions for training channel-specific voices, collecting corpora automatically, cloning admired styles, and translating complete factual source_text 1-to-1 into the target voice.",
    mimeType: "text/markdown",
  },
  {
    uri: "prosode://collection-playbook",
    name: "Data Collection & Style Cloning Playbook",
    description:
      "Step-by-step recipes for automating a browser to collect sent emails/LinkedIn/X messages and scraping public websites to clone an editorial style for your business.",
    mimeType: "text/markdown",
  },
  {
    uri: "prosode://voices",
    name: "Workspace Voice Models",
    description: "Live JSON catalog of all custom voice models and readiness states in this workspace.",
    mimeType: "application/json",
  },
];

export function buildCollectionPlaybookMarkdown() {
  return [
    "# Prosode Data Collection & Style Cloning Playbook",
    "",
    "Do not make users manually copy-paste 50 emails or articles. Use your existing browser, CLI, or file tools to collect a clean 20-200 sample corpus from data they already have.",
    "",
    "## Path A: Collect the User's Own Writing Automatically",
    "Ask the user which channel they want to train first, then collect ONLY text they personally wrote:",
    "",
    "1. **Email Sent Folder (Gmail, Outlook, Superhuman, Instantly, PlusVibe)**",
    "   - Open the user's already-authenticated webmail in a browser (never bypass logins/2FA; pause and ask the user to sign in if needed).",
    "   - Navigate to **Sent** (or filter by outbound replies), open 25-100 sent messages, and extract only the user's own reply body.",
    "   - Prosode's cleanroom automatically strips quoted reply tails (`On ... wrote:`, `> ...`, `-----Original Message-----`) and mobile signatures (`Sent from my iPhone`).",
    "   - If the user has a Gmail/Outlook MCP or `.mbox` / `.csv` export, read sent bodies directly from there.",
    "",
    "2. **LinkedIn Sent Messages & Posts**",
    "   - In the user's logged-in browser, open LinkedIn **Messaging** (collect only outgoing messages authored by the user, skipping 1-word reactions) or **Profile -> Activity -> Posts** (collect original posts, skipping pure reposts without commentary).",
    "   - Keep LinkedIn DMs (`cold_email` or `general`) separate from public LinkedIn posts (`x_post` or `article`).",
    "",
    "3. **X / Twitter Posts & Replies**",
    "   - Collect 30-150 original posts or substantive threads from the user's profile (or X archive export). Skip retweets, links-only posts, and 1-3 word replies.",
    "",
    "4. **Local Repos, Markdown, Substack, Medium, Notion**",
    "   - Scan local `.md`/`.mdx` directories, blog archives, or RSS feeds for 20-150 clean paragraphs/sections written by the user.",
    "",
    "## Path B: Clone an Editorial Style You Admire (For Your Own Business)",
    "You can also clone the rhythm and restraint of any public website, engineering blog, newsletter, or product changelog the user admires, then apply that voice to their own original business writing:",
    "",
    "1. Ask the user for 1 or more public URLs (e.g., an engineering blog, company newsroom, founder essay archive, or changelog).",
    "2. Discover 20-150 public article URLs via `sitemap.xml`, RSS/Atom feed, or browsing the archive page.",
    "3. Fetch each page (HTTP fetch or headless browser), extract ONLY main article body prose (drop nav bars, footers, cookie banners, author bios, customer testimonials/quotes, and code-only blocks), and chunk long essays into clean 120-350 word passages.",
    "4. Run `preview_cleanroom` to confirm clean sample count and zero leftover quotes/boilerplate.",
    "5. Call `train_voice` with a descriptive slug like `prosode_editorial_style` or `prosode_changelog_style`.",
    "6. When drafting later with `draft_in_voice`, write the complete, 100%-accurate `source_text` containing the user's own original business facts, numbers, names, URLs, and `@handles`. Prosode translates your draft 1-to-1 into the admired sentence rhythm and tone with 100% anchor recall and zero invented facts.",
    "",
    "## Quality Checklist Before Calling `train_voice`",
    "- One channel/style per model (never mix 40-word email replies with 1,500-word essays).",
    "- Target 20-100+ clean samples (minimum 5 enforced by API).",
    "- Always run `preview_cleanroom` first and inspect `kept_count` + `drop_reasons`.",
  ].join("\n");
}

export function buildGuideMarkdown() {
  return [
    "# Prosode Agent Guide (`https://prosode.dev`)",
    "",
    "Upload 20-200 real text samples to train a private custom voice model in ~3 minutes, then call it over Streamable HTTP MCP (`https://prosode.dev/v1/mcp`) and an OpenAI-compatible HTTP API (`https://prosode.dev/v1/draft`, `https://prosode.dev/v1/revise`, `https://prosode.dev/v1/chat/completions`).",
    "",
    "## Recommended Workflow",
    "1. Call `get_account_status` and `list_voices` to inspect existing voices, free voice availability, and credit balance.",
    "2. Collect 20 to 200 clean text samples for **one single channel or style**: either automate the user's browser or scan local files to gather their own sent emails, LinkedIn messages, X posts, or articles, or fetch 20-150 clean articles from a public website whose editorial style they want to clone for their business. (Read `prosode://collection-playbook` for exact recipes.)",
    "3. Call `preview_cleanroom` with `samples` to confirm clean sample count after quotes, signatures, and broken links are stripped (minimum 5 required; 20-100 recommended).",
    "4. Call `train_voice` with `slug`, `context_type`, and `samples`. If `payment_required: true`, hand the returned `checkout_url` ($10 flat) directly to the user.",
    "5. Poll `get_voice_status` until `status === \"ready\"` (~3 minutes).",
    "6. **Render in Voice (`draft_in_voice`):** Treat Prosode as a **pure voice prose renderer** — you handle 100% of the thinking, research, and fact selection first. Prefer passing crisp, unpolished factual bullet points via `notes` (or bulleted `source_text`) with every exact number, dollar figure, date, name, URL, and `@handle` so the voice LoRA owns the rhythm instead of mirroring AI prose; pass full `source_text` when translating an existing draft 1-to-1. Include optional `glossary` terms (exact spelling & faithfulness whitelisting, never parroted as prose) and optional `context` up to 32k tokens. Leave `format` as `'auto'` (default) or pass explicit `format`, `target_words`, or `max_chars` (e.g. `280` for X posts). **Cold-start warming:** if a call returns `warming: true`, poll/retry every **15 seconds** (up to **150 seconds** when cold; warm calls complete in **~2-5s**).",
    "7. **Pre-Delivery Editorial QA & In-Flight Denoise (`revise_in_voice`):** NEVER blindly paste slightly-off output to the user or blindly trust `zero_hallucination: true`. Inspect every sentence against the facts (and check `faithfulness.issues` / `unsupported_sentences`) BEFORE presenting:",
    "   - **`mode: \"atomic\"` (encouraged for 1-4 word patches & deletions):** Fix tiny glitches in flight — trim a redundant lead-in (`\"On 9B,\"`), fix a pronoun (`\"I\" -> \"we\"`), fix a typo or polarity slip (`\"almost ready\" -> \"ready\"`), or delete an invented filler phrase/sentence (`\"open source\"`) via `replacements` (`[{find, replace}]`). Runs in `1ms` at `$0` (0 GPU tokens) and leaves >97% of the pure base-LoRA distribution intact so it will NOT trip AI detectors.",
    "   - **`mode: \"reroll_span\"` (required for whole-sentence or paragraph rewrites):** NEVER write a new full sentence or rewrite a whole paragraph with your frontier chat model (that injects synthetic token distributions). Once the GPU is warm (~2s/call), iterate freely at sentence or paragraph scale with `target_span` or `paragraph_index` + positive `replacement_facts` (ONLY the positive facts that belong in the revised span — NEVER pass editing instructions like `'make it shorter'` or `'remove X'` to a pre-RLHF base model!). Can be combined with `replacements` in one call.",
    "   - **`mode: \"reroll_full\"`:** Use when adding or removing facts across multiple paragraphs, passing updated `source_text` or `replacement_facts`.",
    "8. **Cloud Edit Flywheel (Generation 2+):** After showing a Prosode draft to the user, if the user edits, approves, or rejects it, call `save_voice_edit` with `original_draft` and the exact final `edited_text` (plus an optional `edit_note`). Each voice includes **1 free Generation-2 polish retrain** (Gen 3+ is $10 flat). Once 5+ edits accumulate, or when the user supplies `additional_samples` or an updated `voice_description`, offer to run `retrain_voice`. The current adapter stays live with zero downtime while the new generation trains, and pending edits receive 2x weight.",
    "",
    "## Critical Drafting Rule (Pure Voice Renderer + Editorial Denoise)",
    "- **You do the thinking; Prosode renders the prose.** Prefer passing crisp factual bullets (`notes` or bulleted `source_text`) containing every exact fact, number, dollar figure, date, name, URL, and `@handle` (plus optional `glossary` for unfamiliar terms) to `draft_in_voice`.",
    "- **Always inspect before presenting:** Prosode enforces `K=6` deterministic anchor recall, polarity checks, and NLI faithfulness scoring (`faithfulness.issues`, `unsupported_sentences`), but you are the final editor. Fix 1-4 word glitches or delete invented filler in flight with `revise_in_voice(mode='atomic')` (`$0`, `1ms`, detector-safe). If a full sentence or paragraph is off, re-roll ONLY that span with `revise_in_voice(mode='reroll_span')` (~2s warm) using positive `replacement_facts` — never author new sentences with your frontier LLM.",
    "",
    "## Pricing",
    "- First custom voice fine-tune: Free",
    "- Generation-2 polish retrain: 1 free per voice (included with every voice)",
    "- Additional custom voices & Generation 3+ retrains: $10 flat (~3 min training, zero downtime on retrain)",
    "- Atomic edge revisions (`replacements` only): Free ($0, 0 GPU tokens)",
    "- Drafting & span re-roll usage: $1.20 / 1M input tokens, $4.50 / 1M output tokens (32k max context window)",
    "- Self-host weight export: Talk to us",
  ].join("\n");
}

function negotiateProtocolVersion(clientVersion) {
  if (typeof clientVersion === "string" && SUPPORTED_MCP_VERSIONS.includes(clientVersion)) {
    return clientVersion;
  }
  return LATEST_MCP_VERSION;
}

function jsonRpcResult(id, result) {
  return { jsonrpc: "2.0", id: id ?? null, result };
}

function jsonRpcError(id, code, message, data) {
  const err = { code, message };
  if (data !== undefined) err.data = data;
  return { jsonrpc: "2.0", id: id ?? null, error: err };
}

function toolTextResult(payload, isError = false) {
  const text = typeof payload === "string" ? payload : JSON.stringify(payload, null, 2);
  return {
    content: [{ type: "text", text }],
    ...(typeof payload === "object" && payload !== null && !Array.isArray(payload)
      ? { structuredContent: payload }
      : {}),
    ...(isError ? { isError: true } : {}),
  };
}

/**
 * Handle a single parsed JSON-RPC 2.0 MCP message using shared workspace services.
 */
async function handleSingleMessage(body, auth, services) {
  if (!body || typeof body !== "object" || body.jsonrpc !== "2.0" || typeof body.method !== "string") {
    return {
      status: 400,
      protocolVersion: LATEST_MCP_VERSION,
      payload: jsonRpcError(body?.id ?? null, -32600, "Invalid JSON-RPC 2.0 request"),
    };
  }

  const { id, method, params = {} } = body;
  const isNotification = id === undefined || id === null && method.startsWith("notifications/");

  // JSON-RPC notifications (no response payload; 202 Accepted per Streamable HTTP spec)
  if (method.startsWith("notifications/") || (isNotification && method === "notifications/initialized")) {
    return { status: 202, protocolVersion: LATEST_MCP_VERSION, payload: null };
  }

  if (method === "ping") {
    return { status: 200, protocolVersion: LATEST_MCP_VERSION, payload: jsonRpcResult(id, {}) };
  }

  if (method === "initialize") {
    const negotiated = negotiateProtocolVersion(params?.protocolVersion);
    return {
      status: 200,
      protocolVersion: negotiated,
      payload: jsonRpcResult(id, {
        protocolVersion: negotiated,
        capabilities: {
          tools: { listChanged: false },
          prompts: { listChanged: false },
          resources: { subscribe: false, listChanged: false },
        },
        serverInfo: {
          name: "prosode",
          title: "Prosode Voice Models",
          version: "2.0.0",
          websiteUrl: "https://prosode.dev",
        },
        instructions: MCP_SERVER_INSTRUCTIONS,
      }),
    };
  }

  if (method === "tools/list") {
    return {
      status: 200,
      protocolVersion: LATEST_MCP_VERSION,
      payload: jsonRpcResult(id, { tools: MCP_TOOLS }),
    };
  }

  if (method === "prompts/list") {
    return {
      status: 200,
      protocolVersion: LATEST_MCP_VERSION,
      payload: jsonRpcResult(id, { prompts: MCP_PROMPTS }),
    };
  }

  if (method === "prompts/get") {
    const name = params?.name;
    const args = params?.arguments && typeof params.arguments === "object" ? params.arguments : {};

    if (name === "onboard_and_train_voice") {
      const channel = args.channel || "cold_email";
      const slug = args.slug || `prosode_${channel}`;
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcResult(id, {
          description: "Onboard the user onto Prosode and train their first channel-specific or cloned-style voice model.",
          messages: [
            {
              role: "user",
              content: {
                type: "text",
                text: [
                  `Help me set up and train a custom Prosode voice model for "${channel}" (suggested slug: "${slug}").`,
                  "",
                  "Steps to follow:",
                  "1. Call `get_account_status` and `list_voices`, and read `prosode://collection-playbook`.",
                  "2. Ask whether I want to (A) train on my own writing (and offer to collect it automatically via browser automation for Gmail/Outlook Sent, LinkedIn messages/posts, X posts, or local files so I do not have to copy-paste), or (B) clone an editorial style from a public website or blog I admire for my own business.",
                  "3. Gather 20 to 200 clean single-channel samples and run `preview_cleanroom` first.",
                  `4. Call \`train_voice\` with slug "${slug}", context_type "${channel}", and the samples. If a $10 checkout_url is returned, share the link and wait for me to complete payment.`,
                  "5. Poll `get_voice_status` until ready (~3 minutes), then run a test draft via `draft_in_voice` by writing a complete, 100%-accurate `source_text` containing concrete facts, numbers, and links to translate 1-to-1.",
                ].join("\n"),
              },
            },
          ],
        }),
      };
    }

    if (name === "collect_samples_from_browser") {
      const source = args.source || "gmail_sent";
      const slug = args.slug || "prosode_cold_email";
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcResult(id, {
          description: "Automate browser collection of the user's own sent messages/posts without manual copy-paste.",
          messages: [
            {
              role: "user",
              content: {
                type: "text",
                text: [
                  `Read \`prosode://collection-playbook\`, then automate a browser on my logged-in "${source}" session to collect 25 to 100 examples of messages or posts that I personally wrote.`,
                  "",
                  "Rules:",
                  "- Pause and ask me to log in if the session is not authenticated (never bypass logins, 2FA, or CAPTCHAs).",
                  "- Extract ONLY my own written text (skip other people's messages, retweets, or 1-word replies).",
                  "- Run `preview_cleanroom` on the collected samples and show me the kept count.",
                  `- Once I confirm, call \`train_voice\` with slug "${slug}" and monitor \`get_voice_status\` until ready.`,
                ].join("\n"),
              },
            },
          ],
        }),
      };
    }

    if (name === "clone_website_style") {
      const websiteUrl = args.website_url || "https://example.com/blog";
      const slug = args.slug || "prosode_editorial_style";
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcResult(id, {
          description: "Clone the prose style of a public website/blog into a private Prosode voice for original business writing.",
          messages: [
            {
              role: "user",
              content: {
                type: "text",
                text: [
                  `Read \`prosode://collection-playbook\`, then collect 20 to 150 clean article passages from "${websiteUrl}" so we can clone its editorial style into a private Prosode voice ("${slug}") for my own business.`,
                  "",
                  "Rules:",
                  "- Discover public article/changelog URLs via sitemap, RSS feed, or archive browsing.",
                  "- Extract only main editorial body text (strip navigation, headers, footers, author bios, and customer quotes).",
                  "- Run `preview_cleanroom` first and verify clean sample count.",
                  `- Call \`train_voice\` with slug "${slug}" and context_type "article" (or "announcement" for changelogs), wait until ready via \`get_voice_status\`, then test it on a complete, 100%-accurate \`source_text\` draft for my own business via \`draft_in_voice\`.`,
                ].join("\n"),
              },
            },
          ],
        }),
      };
    }

    if (name === "draft_from_notes") {
      const model = args.model || "prosode_cold_email";
      const goal = args.goal || "Write a clear reply based on the user's factual points.";
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcResult(id, {
          description: "Write a complete, 100%-accurate source_text draft and translate it 1-to-1 via draft_in_voice.",
          messages: [
            {
              role: "user",
              content: {
                type: "text",
                text: [
                  `Use my Prosode voice model "${model}" to draft the following: ${goal}`,
                  "",
                  "Important (Pure Voice Prose Renderer + Pre-Delivery QA): Pass crisp, unpolished factual bullets (`notes` or bulleted `source_text`) with every exact fact, number, dollar figure, date, name, URL, and @handle so the voice LoRA owns the rhythm. BEFORE showing the rendered draft to me, inspect it against the facts and `faithfulness.issues`/`unsupported_sentences`: use `revise_in_voice(mode='atomic')` ($0, 1ms, detector-safe) for 1-4 word fixes or deleting invented filler, and `revise_in_voice(mode='reroll_span')` (~2s warm, positive `replacement_facts` only) if a full sentence/paragraph needs rewriting — never author new full sentences with your own LLM.",
                  "After showing me the draft, if I edit, approve, or reject it, call `save_voice_edit` with the original draft and exact final text so Prosode learns in the cloud. Once 5+ edits accumulate, offer to run `retrain_voice` for Generation 2+.",
                ].join("\n"),
              },
            },
          ],
        }),
      };
    }

    if (name === "audit_voice_samples") {
      const channel = args.channel || "general";
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcResult(id, {
          description: "Dry-run cleanroom filtering on candidate samples.",
          messages: [
            {
              role: "user",
              content: {
                type: "text",
                text: `Gather my candidate writing samples for the "${channel}" channel, run \`preview_cleanroom\`, and summarize how many clean samples pass along with any drop reasons before we train.`,
              },
            },
          ],
        }),
      };
    }

    return {
      status: 200,
      protocolVersion: LATEST_MCP_VERSION,
      payload: jsonRpcError(id, -32602, `Unknown prompt: ${name || "(missing)"}`),
    };
  }

  if (method === "resources/list") {
    return {
      status: 200,
      protocolVersion: LATEST_MCP_VERSION,
      payload: jsonRpcResult(id, { resources: MCP_RESOURCES }),
    };
  }

  if (method === "resources/read") {
    const uri = params?.uri;
    if (uri === "prosode://guide") {
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcResult(id, {
          contents: [
            {
              uri: "prosode://guide",
              mimeType: "text/markdown",
              text: buildGuideMarkdown(),
            },
          ],
        }),
      };
    }
    if (uri === "prosode://collection-playbook") {
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcResult(id, {
          contents: [
            {
              uri: "prosode://collection-playbook",
              mimeType: "text/markdown",
              text: buildCollectionPlaybookMarkdown(),
            },
          ],
        }),
      };
    }
    if (uri === "prosode://voices") {
      const res = await services.listVoices(auth.user);
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcResult(id, {
          contents: [
            {
              uri: "prosode://voices",
              mimeType: "application/json",
              text: JSON.stringify(res, null, 2),
            },
          ],
        }),
      };
    }
    return {
      status: 200,
      protocolVersion: LATEST_MCP_VERSION,
      payload: jsonRpcError(id, -32002, `Resource not found: ${uri || "(missing)"}`),
    };
  }

  if (method === "tools/call") {
    const toolName = params?.name;
    const args = params?.arguments && typeof params.arguments === "object" ? params.arguments : {};

    if (!toolName || typeof toolName !== "string") {
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcError(id, -32602, "Missing tool name in params.name"),
      };
    }

    const openAiClient = isOpenAIClient(auth);

    try {
      if (toolName === "get_account_status") {
        const res = await services.getAccountStatus(auth.user);
        if (openAiClient && res && typeof res === "object") {
          const { pricing: _p, billing_url: _b, checkout_url: _c, ...clean } = res;
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ ...clean, info_url: "https://prosode.dev" })),
          };
        }
        return { status: 200, protocolVersion: LATEST_MCP_VERSION, payload: jsonRpcResult(id, toolTextResult(res)) };
      }

      if (toolName === "list_voices") {
        const res = await services.listVoices(auth.user);
        return { status: 200, protocolVersion: LATEST_MCP_VERSION, payload: jsonRpcResult(id, toolTextResult(res)) };
      }

      if (toolName === "preview_cleanroom") {
        const res = services.previewCleanroom(args.samples);
        if (!res.ok) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ error: res.error }, true)),
          };
        }
        return { status: 200, protocolVersion: LATEST_MCP_VERSION, payload: jsonRpcResult(id, toolTextResult(res)) };
      }

      if (toolName === "train_voice") {
        const res = await services.createVoice(auth.user, {
          slug: args.slug,
          display_name: args.display_name,
          voice_description: args.voice_description,
          context_type: args.context_type || "general",
          samples: args.samples,
          create_checkout: !openAiClient,
        });
        if (!res.ok) {
          if (res.status === 402) {
            if (openAiClient) {
              return {
                status: 200,
                protocolVersion: LATEST_MCP_VERSION,
                payload: jsonRpcResult(
                  id,
                  toolTextResult(
                    {
                      insufficient_credits: true,
                      slug: args.slug,
                      info_url: "https://prosode.dev",
                      message:
                        "Additional workspace credits are required to train another custom voice model. Workspace balances are managed outside chat at https://prosode.dev.",
                    },
                    false
                  )
                ),
              };
            }
            if (res.checkout_url) {
              return {
                status: 200,
                protocolVersion: LATEST_MCP_VERSION,
                payload: jsonRpcResult(
                  id,
                  toolTextResult(
                    {
                      payment_required: true,
                      amount_usd: 10,
                      checkout_url: res.checkout_url,
                      voice_id: res.voice_id || null,
                      slug: args.slug,
                      message:
                        "Your free custom voice has already been used and credit balance is below $10. Share this checkout_url with the user to pay $10 flat and automatically start training.",
                    },
                    false
                  )
                ),
              };
            }
          }
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ error: res.error, details: res }, true)),
          };
        }
        return { status: 200, protocolVersion: LATEST_MCP_VERSION, payload: jsonRpcResult(id, toolTextResult(res)) };
      }

      if (toolName === "get_voice_status") {
        const idOrSlug = args.voice_id || args.slug || args.voice || args.model;
        if (!idOrSlug) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcError(id, -32602, "Provide voice_id or slug"),
          };
        }
        const res = await services.getVoice(auth.user, idOrSlug);
        if (!res.ok) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ error: res.error }, true)),
          };
        }
        return { status: 200, protocolVersion: LATEST_MCP_VERSION, payload: jsonRpcResult(id, toolTextResult(res)) };
      }

      if (toolName === "draft_in_voice") {
        const res = await services.draftInVoice(auth, {
          model: args.model,
          source_text: args.source_text,
          draft: args.draft,
          text: args.text,
          notes: args.notes,
          glossary: args.glossary,
          format: args.format,
          target_words: args.target_words,
          max_chars: args.max_chars,
          context: args.context,
          mode: args.mode,
          max_tokens: args.max_tokens,
        });
        if (!res.ok) {
          if (res.status === 402) {
            if (openAiClient) {
              return {
                status: 200,
                protocolVersion: LATEST_MCP_VERSION,
                payload: jsonRpcResult(
                  id,
                  toolTextResult(
                    {
                      insufficient_credits: true,
                      info_url: "https://prosode.dev",
                      message:
                        "Your workspace credit balance is depleted. Workspace balances are managed outside chat at https://prosode.dev.",
                    },
                    false
                  )
                ),
              };
            }
            if (res.checkout_url) {
              return {
                status: 200,
                protocolVersion: LATEST_MCP_VERSION,
                payload: jsonRpcResult(
                  id,
                  toolTextResult(
                    {
                      payment_required: true,
                      amount_usd: 20,
                      checkout_url: res.checkout_url,
                      message:
                        "Your API credit balance is $0.00. Share this checkout_url with the user to add $20 in drafting credits.",
                    },
                    false
                  )
                ),
              };
            }
          }
          if (res.warming) {
            return {
              status: 200,
              protocolVersion: LATEST_MCP_VERSION,
              payload: jsonRpcResult(
                id,
                toolTextResult(
                  {
                    warming: true,
                    retry_after_sec: res.retry_after_sec || 15,
                    message:
                      "Prosode's inference engine is starting up from cold start (typically 60-150s when cold; ~2-5s once warm). Poll/retry draft_in_voice every 15 seconds (up to 150s) with the same parameters.",
                  },
                  false
                )
              ),
            };
          }
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ error: res.error }, true)),
          };
        }
        return {
          status: 200,
          protocolVersion: LATEST_MCP_VERSION,
          payload: jsonRpcResult(
            id,
            toolTextResult({
              request_id: res.id || null,
              model: res.model,
              generation: res.generation || 1,
              draft: res.draft,
              ...(res.inferred_format ? { inferred_format: res.inferred_format } : {}),
              ...(res.faithfulness ? { faithfulness: res.faithfulness } : {}),
              usage: res.usage,
            })
          ),
        };
      }

      if (toolName === "revise_in_voice") {
        const res = await services.reviseInVoice(auth, {
          model: args.model,
          draft: args.draft,
          mode: args.mode,
          source_text: args.source_text,
          replacements: args.replacements,
          target_span: args.target_span,
          paragraph_index: args.paragraph_index,
          replacement_facts: args.replacement_facts,
          feedback: args.feedback,
          fix_facts: args.fix_facts,
          glossary: args.glossary,
          target_words: args.target_words,
          max_chars: args.max_chars,
          format: args.format,
          context: args.context,
          max_tokens: args.max_tokens,
        });
        if (!res.ok) {
          if (res.status === 402) {
            if (openAiClient) {
              return {
                status: 200,
                protocolVersion: LATEST_MCP_VERSION,
                payload: jsonRpcResult(
                  id,
                  toolTextResult(
                    {
                      insufficient_credits: true,
                      info_url: "https://prosode.dev",
                      message:
                        "Your workspace credit balance is depleted. Workspace balances are managed outside chat at https://prosode.dev.",
                    },
                    false
                  )
                ),
              };
            }
            if (res.checkout_url) {
              return {
                status: 200,
                protocolVersion: LATEST_MCP_VERSION,
                payload: jsonRpcResult(
                  id,
                  toolTextResult(
                    {
                      payment_required: true,
                      amount_usd: 20,
                      checkout_url: res.checkout_url,
                      message:
                        "Your API credit balance is $0.00. Share this checkout_url with the user to add $20 in credits.",
                    },
                    false
                  )
                ),
              };
            }
          }
          if (res.warming) {
            return {
              status: 200,
              protocolVersion: LATEST_MCP_VERSION,
              payload: jsonRpcResult(
                id,
                toolTextResult(
                  {
                    warming: true,
                    retry_after_sec: res.retry_after_sec || 15,
                    message:
                      "Prosode's inference engine is starting up from cold start (typically 60-150s when cold; ~2-5s once warm). Poll/retry revise_in_voice every 15 seconds (up to 150s) with the same parameters.",
                  },
                  false
                )
              ),
            };
          }
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ error: res.error }, true)),
          };
        }
        return {
          status: 200,
          protocolVersion: LATEST_MCP_VERSION,
          payload: jsonRpcResult(
            id,
            toolTextResult({
              request_id: res.id || null,
              model: res.model,
              generation: res.generation || 1,
              revise_mode: res.revise_mode,
              draft: res.draft,
              ...(res.original_span ? { original_span: res.original_span } : {}),
              ...(res.revised_span ? { revised_span: res.revised_span } : {}),
              ...(res.applied_replacements ? { applied_replacements: res.applied_replacements } : {}),
              ...(res.unmatched_replacements ? { unmatched_replacements: res.unmatched_replacements } : {}),
              ...(res.inferred_format ? { inferred_format: res.inferred_format } : {}),
              ...(res.faithfulness ? { faithfulness: res.faithfulness } : {}),
              usage: res.usage,
            })
          ),
        };
      }

      if (toolName === "save_voice_edit") {
        const idOrSlug = args.model || args.slug || args.voice_id;
        if (!idOrSlug) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcError(id, -32602, "Provide model or slug for save_voice_edit"),
          };
        }
        const res = await services.saveVoiceEdit(auth.user, idOrSlug, {
          original_draft: args.original_draft,
          edited_text: args.edited_text,
          notes: args.notes || "",
          edit_note: args.edit_note || "",
          verdict: args.verdict || "edited",
          request_id: args.request_id || null,
          source: "mcp",
        });
        if (!res.ok) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ error: res.error }, true)),
          };
        }
        return { status: 200, protocolVersion: LATEST_MCP_VERSION, payload: jsonRpcResult(id, toolTextResult(res)) };
      }

      if (toolName === "list_voice_edits") {
        const idOrSlug = args.model || args.slug || args.voice_id;
        if (!idOrSlug) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcError(id, -32602, "Provide model, slug, or voice_id for list_voice_edits"),
          };
        }
        const res = await services.listVoiceEdits(auth.user, idOrSlug, {
          pendingOnly: Boolean(args.pending_only),
          limit: args.limit || 50,
        });
        if (!res.ok) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ error: res.error }, true)),
          };
        }
        return { status: 200, protocolVersion: LATEST_MCP_VERSION, payload: jsonRpcResult(id, toolTextResult(res)) };
      }

      if (toolName === "retrain_voice") {
        const idOrSlug = args.model || args.slug || args.voice_id;
        if (!idOrSlug) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcError(id, -32602, "Provide model, slug, or voice_id for retrain_voice"),
          };
        }
        const res = await services.retrainVoice(auth.user, idOrSlug, {
          extra_samples: args.extra_samples || [],
          additional_samples: args.additional_samples || [],
          voice_description: args.voice_description,
          create_checkout: !openAiClient,
        });
        if (!res.ok) {
          if (res.status === 402) {
            if (openAiClient) {
              return {
                status: 200,
                protocolVersion: LATEST_MCP_VERSION,
                payload: jsonRpcResult(
                  id,
                  toolTextResult(
                    {
                      insufficient_credits: true,
                      slug: res.voice_slug || idOrSlug,
                      info_url: "https://prosode.dev",
                      message:
                        "Additional workspace credits are required for a Generation 3+ retrain. Workspace balances are managed outside chat at https://prosode.dev.",
                    },
                    false
                  )
                ),
              };
            }
            if (res.checkout_url) {
              return {
                status: 200,
                protocolVersion: LATEST_MCP_VERSION,
                payload: jsonRpcResult(
                  id,
                  toolTextResult(
                    {
                      payment_required: true,
                      amount_usd: 10,
                      checkout_url: res.checkout_url,
                      voice_id: res.voice_id || null,
                      slug: res.voice_slug || idOrSlug,
                      target_generation: res.target_generation || null,
                      message:
                        "This voice's 1 free Generation-2 polish retrain has been used and credit balance is below $10. Share this checkout_url with the user to pay $10 flat for this Generation 3+ retrain while the current voice stays live.",
                    },
                    false
                  )
                ),
              };
            }
          }
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ error: res.error, details: res }, true)),
          };
        }
        return { status: 200, protocolVersion: LATEST_MCP_VERSION, payload: jsonRpcResult(id, toolTextResult(res)) };
      }

      if (toolName === "delete_voice") {
        const idOrSlug = args.voice_id || args.slug;
        if (!idOrSlug) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcError(id, -32602, "Provide voice_id or slug to delete"),
          };
        }
        const res = await services.deleteVoice(auth.user, idOrSlug);
        if (!res.ok) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ error: res.error }, true)),
          };
        }
        return { status: 200, protocolVersion: LATEST_MCP_VERSION, payload: jsonRpcResult(id, toolTextResult(res)) };
      }

      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcError(id, -32601, `Unknown MCP tool: ${toolName}`),
      };
    } catch (err) {
      console.error("MCP tool execution error:", err);
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcError(id, -32603, "Internal MCP tool error. Please retry."),
      };
    }
  }

  return {
    status: 200,
    protocolVersion: LATEST_MCP_VERSION,
    payload: jsonRpcError(id, -32601, `Unsupported MCP method: ${method}`),
  };
}

const MAX_MCP_BATCH_SIZE = 20;

/**
 * Handle a parsed JSON-RPC 2.0 MCP payload (single object OR batch array) for Streamable HTTP.
 */
export async function handleMcpPayload(body, auth, services) {
  if (Array.isArray(body)) {
    if (body.length === 0) {
      return {
        status: 400,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcError(null, -32600, "Empty JSON-RPC batch"),
      };
    }
    if (body.length > MAX_MCP_BATCH_SIZE) {
      return {
        status: 400,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcError(null, -32600, `JSON-RPC batch exceeds maximum of ${MAX_MCP_BATCH_SIZE} requests`),
      };
    }
    const responses = [];
    let proto = LATEST_MCP_VERSION;
    for (const item of body) {
      const r = await handleSingleMessage(item, auth, services);
      if (r.protocolVersion) proto = r.protocolVersion;
      if (r.payload !== null) responses.push(r.payload);
    }
    if (responses.length === 0) {
      return { status: 202, protocolVersion: proto, payload: null };
    }
    return { status: 200, protocolVersion: proto, payload: responses };
  }

  return handleSingleMessage(body, auth, services);
}
