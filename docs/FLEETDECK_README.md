# FleetDeck: the FineTuneFleet experiment dashboard (Product 6B)

> **Status: deployed (2026-12-07).** No URL, number or result on this page is invented. Cloud evidence is recorded in `docs/DEPLOYMENT.md`. Rows marked `not recorded` are observations Emma has not reported.

Product 6B is Emma Rogoveanu's **individual** assignment. It is built on the Product 6 back end (FastAPI on Render and Supabase), which Emma also built; there were no other team members.

## Deployment links

| Item | Value |
|---|---|
| 1. My GitHub branch | https://github.com/emmabellerogo/finetunefleet/tree/emma-fleetdeck (repository: https://github.com/emmabellerogo/finetunefleet) |
| 2. My deployed Streamlit app | https://finetunefleet-eddusrjp6wwepjh79cpuus.streamlit.app/ |
| 3. Render API (Product 6) | https://finetunefleet-api-rg8c.onrender.com (the app's `API_URL` secret) |
| 4. Supabase project reference | `wjlzufgdhojpxxlgafyx` (the subdomain of `SUPABASE_URL`; not a key) |

## What the dashboard does

| Tab | What it shows | Where the data comes from |
|---|---|---|
| **Try It** | One message classified by the fine-tuned model and the zero-shot baseline side by side, with spam probability, server-measured latency and the round trip. Also the log id and hash prefix of each prediction | `POST /predict` and `POST /predict_zero_shot` on the FastAPI service, which logs each prediction (a keyed hash, never the text) and refuses to answer if it cannot log |
| **Leaderboard** | All experiments sorted by validation spam F1 (other metrics selectable), each with its 95% bootstrap CI. Final test results shown separately. Paired-bootstrap comparisons between runs | Read directly from Supabase with the **anon key**: `experiments` joined to `evaluation_results` on `experiment_id`, plus `model_comparisons` |
| **Cost & Latency** | (1) A fixed batch of 20 synthetic messages sent to both models, with server-measured latency. (2) Aggregates of logged predictions. (3) A monthly cost estimate with every frontier-LLM assumption shown beside it | (1) `POST /predict_batch`. (2) `GET /metrics`, computed by the API from its prediction log over the newest N rows, all sources. (3) `ui/content/cost_assumptions.py`: gpt-6.2-sol, Standard pricing, $2 / $10 per 1M input / output tokens, checked 2026-12-07 at https://developers.openai.com/api/docs/pricing; hosting $0/month on the current free plans; development and training labor excluded |
| **Concepts** | The MLM, CLM, span-corruption and contrastive (InfoNCE) objectives in LaTeX, a task-suitability matrix, and when zero-shot beats fine-tuning | Static content (`ui/content/concepts.py`) |
| **Model Card** | Intended use, data, limitations, misuse, privacy, and live published test metrics for the deployed model | `ui/content/model_card.md` plus Supabase (anon) |
| **About & Privacy** | What is and is not stored | Static |

### Rules the dashboard follows
- **Secrets:** it reads exactly three, `API_URL`, `SUPABASE_URL` and `SUPABASE_ANON_KEY`, from Streamlit secrets. It never uses a service-role key; a test fails if one appears under `ui/`.
- **What the dashboard contains:** no model weights, no ML libraries, no database writes and no SQL. A test checks all four.
- **Failures:**
  - Cold starts, timeouts and outages each get a plain-language message and a retry button.
  - A failed call clears the previous result, so stale output is never shown as current.
  - Mock data is used only when configuration says so. It is never a fallback for a configured service that is failing.
- **Mock mode:** used when secrets are missing or `FTF_UI_MOCK=1` is set. Every screen then shows a red MOCK banner, and every mock value is labelled `MOCK`.

## Configure (Streamlit Community Cloud → App settings → Secrets)

```toml
API_URL = "https://<service>.onrender.com"
SUPABASE_URL = "https://<project-ref>.supabase.co"
SUPABASE_ANON_KEY = "<anon public key>"
```

To run locally, copy `ui/.streamlit/secrets.toml.example` to `ui/.streamlit/secrets.toml`; that file is git-ignored. The entry point is `ui/app.py` and the dependencies are in `ui/requirements.txt`.

## Tier boundary (Product 6B "Verify the boundary")
The deployed dashboard loads **no model weights** and issues **no SQL writes**.
- **Predictions cross the network:** every prediction goes over HTTPS to the team's FastAPI
  service on Render.
- **Writes are server-side:** every write to Supabase (the `predictions` log) happens on the
  server.
- **Reads are anon and read-only:** the dashboard reads only the summary tables, with the anon
  key.
- **The code backs this up:**
  - `ui/requirements.txt` has no torch or transformers.
  - `tests/test_ui_forbidden.py` fails if `ui/` imports an ML library, contains SQL or a write
    call, or holds a service-role key.
  - Those tests run in CI, which is green:
    https://github.com/emmabellerogo/finetunefleet/actions/runs/48001250708

## Verification record
| Check | Result | Date |
|---|---|---|
| Unit tests `tests/test_ui_*.py` | Passed in CI (green run above) | 2026-12-07 |
| Deployed app against the deployed Render API: fixed 20-message batch, both models | Mean server time per message: 1,758.1 ms fine-tuned (int8) vs 439.9 ms zero-shot; round trip for the whole batch 44,133 ms | 2026-12-07 |
| `/metrics` process memory on Render | RSS 758.4 MB against the 512 MB advertised: **unresolved** (`docs/DEPLOYMENT.md`) | 2026-12-07 |
| Deployed app loads without the MOCK banner (live mode) | **Verified** (reported by Emma) | 2026-12-07 |
| Try It returns both models side by side, each logged server-side | **Verified** (reported by Emma): logged predictions 47 and 48 | 2026-12-07 |
| Leaderboard shows real rows with CIs | not recorded | |
| Cold-start message seen after the API had been idle, then recovery without a reload | **Pending**: not yet observed | |

## Deployment reflection

**The customer's question.** The fine-tuned model is good enough for reviewed triage and costs
nothing in hosting fees, but it was slower than the baseline in the batch I measured.
- **Good enough:** the Experiment Leaderboard shows test spam F1 **0.9368** [0.8980, 0.9706]
  for the original DistilBERT run against **0.5119** for zero-shot, a paired gain of
  **+0.4249** [0.3559, 0.4974]. Separately, the served compressed variant matched the
  original's labels on all 774 validation messages.
- **Cheaper:** Cost & Latency shows **$0/month** in hosting fees against about **$0.45/month**
  for a frontier LLM at 2,000 messages. The frontier model's quality and speed were not
  measured.
- **Not faster here:** the same tab's fixed 20-message batch measured **1,758.1 ms** per message
  for the fine-tuned model and **439.9 ms** for zero-shot.

**Presentation choice.** The leaderboard prints the 95% bootstrap interval beside every
score.
- **What it costs:** a bare column of point estimates would look cleaner and more decisive.
- **What it shows:** the two best DistilBERT configurations tied exactly on validation
  (difference 0.0000 [−0.0164, +0.0159]), so validation cannot separate them, while the
  gain over zero-shot is far larger than its interval.
- **Why it's the right choice:** a manager can repeat the claim without overstating it.

**Worldview.** I was tempted to leave off the 1,758.1 ms latency, because it
contradicts "faster" and sits beside a $0 cost that looks like a clean win. It stayed, together
with the unresolved 758.4 MB memory reading, because the team would otherwise expect speed
the measured batch did not show. "For which of you, desiring to build a tower, does not first sit
down and count the cost, whether he has enough to complete it?" (Luke 14:28, ESV). Counting the
cost honestly includes the numbers that weaken my case.

## Notes on the published data
- **Published runs:** the leaderboard reads the published runs, including the served
  `ft_distilbert_lr5e-5_bs32_ep3_s42__int8` (experiment 10) and the zero-shot baseline
  (experiment 5).
- **The test results shown** belong to the original float32 DistilBERT run (experiment 7).
  The int8 variant was checked on validation only.
- **The "deployed model" box** on the Model Card depends on `is_deployed`. Publishing never
  sets that flag. Emma set it on experiments 5 and 10 after checking `/version` and `/healthz`.
  Experiment 10 (the int8 variant) has no test row, so the box shows no test results for it.
  The test results quoted elsewhere belong to experiment 7.
