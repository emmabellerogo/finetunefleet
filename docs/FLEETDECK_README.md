# FleetDeck: the FineTuneFleet experiment dashboard (Product 6B)

> **Status: deployed (2026-12-07).** Fields still marked `TODO` must be filled in by Emma with real values. No URL, number or result on this page is invented. Cloud evidence is recorded in `docs/DEPLOYMENT.md`.

Product 6B is Emma Rogoveanu's **individual** assignment. It is built on the team's Product 6 back end (FastAPI on Render and Supabase).

## Deployment links

| Item | Value |
|---|---|
| 1. My GitHub branch / fork | `TODO: https://github.com/<user>/<repo>/tree/<branch>` |
| 2. My deployed Streamlit app | https://finetunefleet-eddusrjp6wwepjh79cpuus.streamlit.app/ |
| 3. Team Render API | https://finetunefleet-api-rg8c.onrender.com (the app's `API_URL` secret) |
| 4. Supabase project reference | `TODO: <project-ref>` (the subdomain of `SUPABASE_URL`; this is not a key) |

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

## Verification record (fill in with real observations)

| Check | Result | Date |
|---|---|---|
| Unit tests `tests/test_ui_*.py` | `TODO` (77 passed before the `/metrics` addition; the new `tests/test_ui_metrics.py` has not been run yet) | `TODO` |
| Deployed app loads without the MOCK banner | `TODO` | `TODO` |
| Try It returns both models, and their prediction ids increase | `TODO` | `TODO` |
| Leaderboard shows real rows with CIs | `TODO` | `TODO` |
| Cold-start message seen after the API had been idle | `TODO` | `TODO` |

## Deployment reflection (200–300 words): OUTLINE ONLY

> Emma writes this herself once the deployed dashboard shows real numbers. The outline below gives the questions to answer and the slots to fill. It contains no results and no personal experience.

1. **Cheaper, faster, and good enough?** (about 90 words)
   - **Cheaper:** frontier-LLM monthly estimate `TODO $` (model `TODO`, price checked `TODO date`) against small-model hosting `TODO $/month`. State the volume assumed.
   - **Faster:** fine-tuned median server latency `TODO ms` against zero-shot `TODO ms` (from Cost & Latency). Cold-start time observed: `TODO s`.
   - **Good enough:** test spam F1 `TODO` (95% CI `TODO`) against the zero-shot `TODO`. Paired difference `TODO` (CI `TODO`). Is that enough for a team that reviews flagged messages instead of deleting them? Answer yes, no or "only if …".
2. **Defend one presentation choice** (about 70 words)
   - Pick one design decision and say why it helps this audience. Candidates: showing CIs beside every score; keeping validation and test separate; the MOCK banner; refusing to show stale or unlogged predictions; putting the assumptions beside the cost estimate.
   - Say what it costs (for example, a busier screen).
3. **An uncomfortable number, honestly** (about 80 words)
   - Name a real number from the deployed app that weakens the case. Possibilities: a wide CI, a recall that misses spam, a zero-shot result closer than expected, a long cold start, or memory close to 512 MB.
   - Say what it means for the SMS team and what you would do about it.
4. **Luke 14:28** (about 40 words)
   - "For which of you, desiring to build a tower, does not first sit down and count the cost, whether he has enough to complete it?" (Luke 14:28, ESV)
   - Connect counting the cost to the number in part 3: you count honestly before you build, including the costs that make the project look worse.

## Remaining dependencies (outside `ui/`)
- **Published results:** the leaderboard stays empty until real rows are published to Supabase. This needs training and evaluation to finish, and the publish step to set `is_selected`.
- **The "deployed model" box on the Model Card** stays "pending" until `is_deployed` is set. Publishing never sets that flag. It is set in a separate manual step, after checking that the live API serves that exact artifact (see `docs/CONTRACTS.md`, rule 11).
- **Team API:** Try It and Cost & Latency need the API deployed on Render with both models.
- **Cost assumptions:** must be filled in by Emma from a dated public price page.
