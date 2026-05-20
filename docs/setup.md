# Setup — get the system running against your account

Goal: from zero to `ai-ads decide` showing real recommendations on your Meta account, in ~30 minutes.

---

## 1. Install dependencies

```bash
cd /Users/luistolentino/Downloads/ai-ads-os
~/.local/bin/uv sync
```

This creates `.venv/` and installs everything from `pyproject.toml`.

To make `uv` available without the full path, add to your shell rc:

```bash
echo 'source $HOME/.local/bin/env' >> ~/.zshrc && source ~/.zshrc
```

Then `uv` works directly. The rest of this doc uses bare `uv`.

---

## 2. Get an Anthropic API key

1. Go to <https://console.anthropic.com/>
2. Settings → API keys → Create key
3. Copy the `sk-ant-...` value

---

## 3. Get a Meta long-lived access token

The cleanest, most stable path is a **System User token** from your Business Manager. Short-lived tokens from the Graph API Explorer expire in 1-2 hours and will frustrate you.

### 3.1 You need a Meta App (one-time)

If you don't already have one:

1. <https://developers.facebook.com/apps/> → **Create App**
2. Use case: "Other" → **Business**
3. App name: e.g. `ai-ads-os-dev`
4. In the app dashboard, copy:
   - **App ID** → goes in `.env` as `META_APP_ID`
   - **App secret** (Settings → Basic) → `META_APP_SECRET`
5. Add the **Marketing API** product (Add Products → Marketing API → Set Up)

### 3.2 Create a System User in Business Manager

1. <https://business.facebook.com/settings/system-users>
2. **Add** → name it `ai-ads-os` → role **Admin**
3. Click the new system user → **Add Assets**
   - Add your **Ad Account** with **Manage** permission
   - Add your Meta App
4. Click **Generate New Token**
   - Select your app
   - Permissions: `ads_management`, `ads_read`, `business_management`
   - Token expiration: **Never**
   - Copy the token immediately — Meta won't show it again. Goes in `.env` as `META_ACCESS_TOKEN`.

### 3.3 Get your Ad Account ID

1. <https://business.facebook.com/settings/ad-accounts>
2. Click the ad account you want to use
3. The ID at the top is a number, e.g. `1234567890`
4. In `.env`, set `META_AD_ACCOUNT_ID=act_1234567890` — **the `act_` prefix is required**.

---

## 4. Fill in `.env`

```bash
cp .env.example .env
$EDITOR .env  # or use VS Code, nano, vim, etc.
```

Minimum required:

```
ANTHROPIC_API_KEY=sk-ant-...
META_ACCESS_TOKEN=EAAB...
META_AD_ACCOUNT_ID=act_1234567890
```

---

## 5. Verify

```bash
uv run ai-ads doctor
```

Expected output:

```
✓ env loaded
✓ Meta reachable — account: <your account name>
✓ Anthropic reachable
All green. You can run `ai-ads decide`.
```

If Meta fails with `(#10) Application does not have permission`, the system user is missing the ad account or the token is missing scopes. Regenerate.

If Anthropic fails with `401`, your API key is wrong or has no credit.

---

## 6. First scan

Start small to avoid pulling 500 campaigns on the first try:

```bash
uv run ai-ads scan --max-campaigns 5
```

You should see a panel with account name, 7d spend, ROAS, and health score.

---

## 7. First decision

```bash
uv run ai-ads decide --max-campaigns 5
```

This pulls a fresh snapshot, sends it to Claude Opus 4.7, and renders ranked decision cards.

Cost note: a typical 5-campaign snapshot is ~3-8k input tokens and ~2-4k output tokens with Opus 4.7. Roughly $0.10-0.30 per `decide` run. Use `AI_ADS_DEFAULT_MODEL=claude-sonnet-4-6` in `.env` for ~5× cheaper while iterating.

---

## 8. View history

```bash
uv run ai-ads log --limit 10
```

Everything is in `./data/ai_ads.db` (SQLite). You can also inspect with:

```bash
sqlite3 data/ai_ads.db
.tables
SELECT * FROM decisions ORDER BY created_at DESC LIMIT 5;
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ValueError: META_AD_ACCOUNT_ID must start with 'act_'` | Add the prefix in `.env` |
| Meta returns `(#100) param ...` | Your token is short-lived. Use a system user token (step 3.2). |
| Strategist returns empty `decisions: []` | Your account has no spend in last 7d, so the agent correctly emits "investigate" / "no_action". Try a different account. |
| `claude-opus-4-7 not found` | Anthropic key has no Opus access — set `AI_ADS_DEFAULT_MODEL=claude-sonnet-4-6` in `.env` |
