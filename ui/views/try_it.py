"""Try It tab: classify one message with both models, side by side."""
from __future__ import annotations

import streamlit as st

from api_client import MAX_INPUT_CHARS, CallResult, predict_pair
from ui_config import UiConfig
from views.common import (
    failure_streak,
    fmt_time,
    get_api_client,
    mock_tab_banner,
    set_failure_streak,
    show_error,
)

STATE_KEY = "try_it_result"
TEXT_KEY = "try_it_text"
RETRY_FLAG = "try_it_retry_requested"


def _request_retry() -> None:
    st.session_state[RETRY_FLAG] = True

COLUMN_TITLES = {
    "predict": ("Fine-tuned small model", "Trained on labelled SMS examples for this exact task."),
    "predict_zero_shot": ("Zero-shot baseline", "Not trained on this task; it is only told what spam is."),
}


def _run(cfg: UiConfig, text: str) -> None:
    # Clear the previous answer first, so a failure can never leave an old
    # result on screen looking current.
    st.session_state.pop(STATE_KEY, None)
    client = get_api_client(cfg)
    with st.spinner("Asking both models... (the first request after a quiet period can take up to a minute)"):
        ft, zs, streak, rid = predict_pair(client, text, failure_streak())
    set_failure_streak(streak)
    st.session_state[STATE_KEY] = {"text": text, "request_id": rid, "results": [ft, zs]}


def _render_result(res: CallResult) -> None:
    title, blurb = COLUMN_TITLES[res.endpoint]
    st.subheader(("MOCK - " if res.is_mock else "") + title)
    st.caption(blurb)
    if not res.ok:
        show_error(res.error, "No result")
        return
    d = res.data
    if d["label"] == "spam":
        st.error("**Likely SPAM**" + (" (MOCK)" if res.is_mock else ""))
    else:
        st.success("**Looks genuine (not spam)**" + (" (MOCK)" if res.is_mock else ""))
    st.metric("Spam probability", f"{float(d['spam_probability']):.0%}")
    st.markdown(
        f"- **Model:** `{d['run_name']}` (based on `{d['model_id']}`)\n"
        f"- **Time the model took on the server:** {float(d['latency_ms']):.0f} ms\n"
        f"- **Round trip from this page** (includes network and any wake-up): "
        f"{res.round_trip_ms:.0f} ms"
    )
    if res.is_mock:
        st.caption("MOCK: this answer came from a keyword rule inside the page, not a "
                   "model, and nothing was logged.")
    else:
        st.caption(
            f"Logged by the service as prediction #{d['prediction_id']}. Message "
            f"fingerprint `{str(d['input_hash'])[:12]}...` (a keyed hash; the message "
            "text itself is not stored)."
        )


def render(cfg: UiConfig) -> None:
    mock_tab_banner(cfg, "api")
    st.header("Try it: is this message spam?")
    st.write(
        "Paste a message as it arrived through your SMS form. Two models check it at "
        "the same moment: the small model we fine-tuned for spam, and a zero-shot "
        "baseline that was never trained on this task. You see both answers side by side."
    )
    text = st.text_area(
        "Incoming SMS",
        key=TEXT_KEY,
        max_chars=MAX_INPUT_CHARS,
        height=110,
        placeholder="e.g. Hi, is the library open late on Thursday?",
    )
    check = st.button("Check this message", type="primary", key="try_it_check")
    retry = st.session_state.pop(RETRY_FLAG, False)
    state = st.session_state.get(STATE_KEY)

    if check or (retry and state):
        to_send = text if check else state["text"]
        if not to_send or not to_send.strip():
            st.session_state.pop(STATE_KEY, None)
            st.warning("Type or paste a message first.")
        else:
            _run(cfg, to_send)

    state = st.session_state.get(STATE_KEY)
    if not state:
        return

    if state["text"] != text:
        st.info("The answers below are for a PREVIOUS message, not the text currently in "
                "the box. Press **Check this message** to check the new text.")
    results = state["results"]
    when = max(r.completed_at for r in results)
    st.caption(f"Checked at {fmt_time(when)}. Both requests share request id "
               f"`{state['request_id']}`.")

    left, right = st.columns(2)
    with left:
        _render_result(results[0])
    with right:
        _render_result(results[1])

    if not all(r.ok for r in results):
        st.button("Try again", key="try_it_retry", on_click=_request_retry,
                  help="Sends the same message again once the service responds.")
    else:
        a, b = results[0].data["label"], results[1].data["label"]
        if a == b:
            st.info(f"Both models agree: **{a}**.")
        else:
            st.info(f"The models disagree: fine-tuned says **{a}**, zero-shot says **{b}**.")
