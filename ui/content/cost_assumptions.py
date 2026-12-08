"""Assumptions behind the Cost & Latency comparison.

=====================  USER-PROVIDED VALUES (TODO)  =========================
The frontier-LLM price, model name and the date the price was checked must be
filled in by the project owner from the provider's current public price page.
They are deliberately left as ``None``: the UI then shows "assumption not yet
set" instead of an invented number. Users can also type values into the tab;
those overrides last only for their browser session.
=============================================================================
"""
from __future__ import annotations

# --- USER-PROVIDED: frontier LLM pricing (TODO: fill in, do not guess) -------
FRONTIER_MODEL_NAME = None            # e.g. "<provider> <model name>"
FRONTIER_INPUT_USD_PER_MTOK = None    # USD per 1,000,000 input tokens
FRONTIER_OUTPUT_USD_PER_MTOK = None   # USD per 1,000,000 output tokens
FRONTIER_PRICE_DATE_CHECKED = None    # e.g. "YYYY-MM-DD"
FRONTIER_PRICE_SOURCE = None          # URL of the price page that was checked

# --- USER-PROVIDED: what hosting the small model costs per month (TODO) ------
SELF_HOSTED_MONTHLY_USD = None        # e.g. the API host's plan price

# --- Team estimates (editable in the UI; not measurements) -------------------
# Rough English heuristic for converting characters to tokens.
CHARS_PER_TOKEN = 4.0
# Instruction text sent with every message to a prompted LLM (task description
# plus the two label definitions). Estimate, not measured.
PROMPT_OVERHEAD_TOKENS = 80
# A one-word label ("spam"/"ham") plus formatting. Estimate, not measured.
OUTPUT_TOKENS_PER_MESSAGE = 3
# Illustrative inbox volume for a small team. Edit it to match your own inbox.
DEFAULT_MESSAGES_PER_MONTH = 2000

ASSUMPTION_NOT_SET = "assumption not yet set"
