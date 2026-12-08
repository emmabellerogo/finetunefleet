"""Static content for the Concepts tab: pre-training objectives and when to use them.

Kept as data so the view stays thin and the LaTeX can be reviewed in one place.
"""
from __future__ import annotations

from typing import Dict, List

OBJECTIVES: List[Dict[str, str]] = [
    {
        "name": "Masked language modelling (MLM)",
        "example_models": "BERT, RoBERTa, DistilBERT (encoder only)",
        "latex": (
            r"\mathcal{L}_{\text{MLM}}(\theta) = -\,\mathbb{E}_{x\sim\mathcal{D}}"
            r"\sum_{i \in M} \log p_\theta\!\left(x_i \,\middle|\, x_{\setminus M}\right)"
        ),
        "plain": (
            "Hide a random subset $M$ of the tokens (about 15%) and predict each "
            "hidden token from the visible ones on both sides, $x_{\\setminus M}$. "
            "Because every token sees its full left and right context, the model "
            "learns strong whole-sentence representations."
        ),
        "favors": (
            "Understanding tasks on a fixed input: text classification (like "
            "spam vs ham), token tagging and extractive question answering, after "
            "adding a small task head and fine-tuning. Not built to generate text."
        ),
    },
    {
        "name": "Causal language modelling (CLM)",
        "example_models": "GPT-style decoder-only models",
        "latex": (
            r"\mathcal{L}_{\text{CLM}}(\theta) = -\,\mathbb{E}_{x\sim\mathcal{D}}"
            r"\sum_{t=1}^{T} \log p_\theta\!\left(x_t \,\middle|\, x_{<t}\right)"
        ),
        "plain": (
            "Predict each next token from the tokens before it only ($x_{<t}$). "
            "Every position is a training signal, and the same objective is used "
            "to generate text one token at a time."
        ),
        "favors": (
            "Open-ended generation, chat, and (at large scale, usually with "
            "instruction tuning on top) zero-shot and few-shot prompting: the task "
            "is described in words and the answer is generated."
        ),
    },
    {
        "name": "Span corruption (denoising sequence-to-sequence)",
        "example_models": "T5 family (encoder-decoder)",
        "latex": (
            r"\mathcal{L}_{\text{SC}}(\theta) = -\,\mathbb{E}_{x\sim\mathcal{D}}"
            r"\sum_{j=1}^{|y|} \log p_\theta\!\left(y_j \,\middle|\, y_{<j},\, \tilde{x}\right)"
        ),
        "plain": (
            "Replace random contiguous spans of the input with sentinel tokens to "
            "get the corrupted input $\\tilde{x}$; the decoder must output the "
            "missing spans $y$ (each preceded by its sentinel). The encoder reads "
            "the input bidirectionally and the decoder generates."
        ),
        "favors": (
            "Text-to-text tasks: summarisation, translation, question answering "
            "and classification phrased as generating a label word (for example "
            "the string 'spam')."
        ),
    },
    {
        "name": "Contrastive pre-training (InfoNCE)",
        "example_models": "SimCSE / sentence-embedding models, CLIP (text and image)",
        "latex": (
            r"\mathcal{L}_{\text{InfoNCE}}(\theta) = -\frac{1}{N}\sum_{i=1}^{N}"
            r"\log \frac{\exp\!\left(\operatorname{sim}(z_i, z_i^{+})/\tau\right)}"
            r"{\sum_{j=1}^{N} \exp\!\left(\operatorname{sim}(z_i, z_j^{+})/\tau\right)}"
        ),
        "plain": (
            "Encode each example $x_i$ to a vector $z_i$. Pull it towards its "
            "positive partner $z_i^{+}$ (an augmented view, paraphrase or paired "
            "caption) and push it away from the other $N-1$ items in the batch, "
            "with cosine similarity $\\operatorname{sim}$ and temperature $\\tau$."
        ),
        "favors": (
            "Embeddings for search and retrieval, semantic similarity, clustering "
            "and duplicate detection; classification via a light classifier or "
            "nearest neighbours on the embeddings. Does not generate text."
        ),
    },
]

# Rows: objective; columns: task. Ratings are general tendencies from the
# literature, NOT measurements made in this project.
MATRIX_COLUMNS = [
    "Short-text classification (this app's task)",
    "Token tagging / extractive QA",
    "Open-ended generation",
    "Summarise / translate (seq2seq)",
    "Search, similarity, deduplication",
    "Zero-shot use via prompting",
]
MATRIX_ROWS = {
    "MLM (encoder)": ["Strong", "Strong", "Poor", "Poor", "Fair", "Poor"],
    "CLM (decoder)": ["Good", "Fair", "Strong", "Good", "Fair", "Strong at large scale"],
    "Span corruption (enc-dec)": ["Good", "Fair", "Fair", "Strong", "Fair", "Good if instruction-tuned"],
    "Contrastive (bi-encoder)": ["Good", "Poor", "Not applicable", "Not applicable", "Strong", "Fair (label similarity)"],
}
MATRIX_NOTE = (
    "Strong / Good / Fair / Poor are qualitative, general tendencies, not results "
    "measured in this project. Instruction tuning and scale change the picture: "
    "zero-shot prompting ability comes mostly from large, instruction-tuned models, "
    "not from the pre-training objective alone."
)

WHY_SMALL_MODEL = (
    "Spam vs ham is a short, fixed, two-label classification task with thousands of "
    "labelled examples available. That is the classic case for fine-tuning a small "
    "pre-trained model: it is cheap to run on every message, fast, keeps message "
    "text inside our own service, and behaves the same way every time."
)

WHEN_ZERO_SHOT_WINS: List[str] = [
    "**Little or no labelled data that matches your inbox.** Our training set is an "
    "old public corpus. If your messages look different (new scam styles such as "
    "fake parcel fees, crypto offers or bank-impersonation links), a large model's "
    "broad knowledge can recognise them while the small model has never seen them.",
    "**The task keeps changing.** If you want new categories next month (for "
    "example 'complaint', 'urgent', 'press enquiry'), rewriting a prompt is "
    "faster than collecting labels and retraining.",
    "**You need a reason, not just a label.** A large model can explain in words why "
    "it flagged a message; the small classifier only returns a score.",
    "**Other languages or mixed-language messages** that the English training data "
    "does not cover.",
    "**Very low volume.** At a handful of messages a day, per-message API fees can be "
    "smaller than the effort of hosting and maintaining your own model.",
]
WHEN_FINE_TUNED_WINS: List[str] = [
    "High or steady message volume, where per-message fees add up.",
    "Tight latency or predictable cost.",
    "Privacy: message text never leaves your own service.",
    "A stable task with good labelled data, where you can measure accuracy and "
    "expect the same answer for the same message.",
]
HONESTY_NOTE = (
    "What this project actually measured: the fine-tuned small model against the "
    "zero-shot baseline that this app serves (see the Leaderboard). It did NOT "
    "evaluate a large frontier model on this data, so the points above about large "
    "models are informed expectations, not results from this project. The Cost & "
    "Latency tab compares cost using stated assumptions only."
)
