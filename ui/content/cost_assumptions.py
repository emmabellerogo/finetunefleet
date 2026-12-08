"""Assumptions behind the Cost & Latency comparison.

The frontier-LLM price below was read by the project owner (Emma) from the provider's public
price page on the date recorded; it is a dated assumption, not a quote. Every value here is
only the dashboard's starting point: users can change any input in the tab, and those
changes last only for their browser session.

Not measured: no frontier LLM was called. Its accuracy and latency are unknown here; only
its price is estimated. The fee estimate covers per-message API fees and hosting fees only;
development and training labor are excluded.
"""
from __future__ import annotations

# --- Frontier LLM pricing (provided by Emma from the price page, checked on the date below) --
FRONTIER_MODEL_NAME = "gpt-6.2-sol"
FRONTIER_PRICING_TIER = "Standard"
FRONTIER_INPUT_USD_PER_MTOK = 2.0     # USD per 1,000,000 input tokens
FRONTIER_OUTPUT_USD_PER_MTOK = 10.0   # USD per 1,000,000 output tokens
FRONTIER_PRICE_DATE_CHECKED = "2026-12-07"
FRONTIER_PRICE_SOURCE = "https://developers.openai.com/api/docs/pricing"

# --- Hosting the small model --------------------------------------------------------------
# $0/month under the current free plans (Render Free web service, Streamlit Community Cloud,
# Supabase Free). Free-plan limits apply; see docs/DEPLOYMENT.md.
SELF_HOSTED_MONTHLY_USD = 0.0
SELF_HOSTED_BASIS = "current free plans: Render Free, Streamlit Community Cloud, Supabase Free"

# What the fee estimate deliberately leaves out.
EXCLUDED_FROM_ESTIMATE = ("Development and training labor (people's time, local training "
                          "compute) is excluded: the estimate covers per-message API fees "
                          "and monthly hosting fees only.")

# --- Assumptions (editable in the UI; not measurements) ------------------------------------
# Rough English heuristic for converting characters to tokens. ASSUMPTION.
CHARS_PER_TOKEN = 4.0
# Instruction text sent with every message to a prompted LLM (task description plus the two
# label definitions). ASSUMPTION, not measured.
PROMPT_OVERHEAD_TOKENS = 80
# A one-word label ("spam"/"ham") plus formatting. ASSUMPTION, not measured.
OUTPUT_TOKENS_PER_MESSAGE = 3
# Illustrative inbox volume for a small team. ASSUMPTION; edit it to match your own inbox.
DEFAULT_MESSAGES_PER_MONTH = 2000

ASSUMPTION_NOT_SET = "assumption not yet set"
