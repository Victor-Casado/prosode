# Self-Hosting the Cloudflare Worker Control Plane

If you only want local GPU training and inference, skip this file and use `engine/prosode_cli.py` + `mcp/local_mcp_server.py`.

If you want to deploy the full multi-tenant Cloudflare Worker + D1 + R2 + Daytona Cold-GPU control plane + Streamable HTTP MCP server (`server/`):

## 1. Create Cloudflare Resources

```bash
cd server
cp wrangler.example.jsonc wrangler.jsonc

npx wrangler d1 create prosode-db
npx wrangler r2 bucket create prosode-adapters
npx wrangler kv namespace create WAITLIST
npx wrangler kv namespace create INFER_SANDBOX
```

Paste the generated IDs and your `account_id` into `server/wrangler.jsonc`, then apply migrations:

```bash
npx wrangler d1 migrations apply prosode-db --remote
```

## 2. Upload Python Runtime Scripts to R2

Cold Daytona GPU sandboxes bootstrap directly from `prosode-adapters/runtime/`:

```bash
npx wrangler r2 object put prosode-adapters/runtime/cleanroom.py --file ../engine/cleanroom.py --remote
npx wrangler r2 object put prosode-adapters/runtime/daytona_train_job.py --file ../engine/daytona_train_job.py --remote
npx wrangler r2 object put prosode-adapters/runtime/daytona_infer_server.py --file ../engine/daytona_infer_server.py --remote
```

## 3. Set Worker Secrets

```bash
# Daytona Cold-GPU orchestration ($0/hr idle by default)
npx wrangler secret put DAYTONA_API_KEY

# Internal Worker <-> GPU Sandbox auth (use 32-byte random hex)
npx wrangler secret put PROSODE_INTERNAL_SECRET
npx wrangler secret put PROSODE_WEBHOOK_SECRET

# Cloudflare R2 S3 credentials for GPU sandboxes
npx wrangler secret put R2_ACCOUNT_ID
npx wrangler secret put R2_ACCESS_KEY_ID
npx wrangler secret put R2_SECRET_ACCESS_KEY

# Auth (Clerk), optional Billing (Stripe), optional Email (Resend)
npx wrangler secret put CLERK_PUBLISHABLE_KEY
npx wrangler secret put CLERK_ISSUER
npx wrangler secret put CLERK_JWKS_URL
npx wrangler secret put CLERK_SECRET_KEY
```

## 4. Deploy and Verify

```bash
npx wrangler deploy
curl https://your-prosode-domain.example.com/api/health
```

Expected health output includes `gpu_provider: "daytona"`, `daytona_configured: true`, `infer_kv: true`.
