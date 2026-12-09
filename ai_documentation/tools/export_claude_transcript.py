"""Export a Claude Code session log (.jsonl) as a Markdown transcript for ai_documentation/.

Written by Claude (Claude Code) for Emma to run by hand. It only reads the log and writes
one Markdown file. It makes no network calls.

What it keeps, verbatim:
  * the user's typed and pasted prompts;
  * Claude's visible replies (assistant text blocks);
  * the instructions Claude sent to its sub-agents (Agent prompts, SendMessage text).
What it leaves out:
  * Claude's hidden reasoning ("thinking" blocks);
  * tool calls other than the two above, and every tool result (command output,
    file contents), because these can contain data that must not be published;
  * harness-injected <system-reminder>, IDE and command-caveat tags.

Secrets: values matching common key, token and URL patterns are replaced with
[REDACTED:<kind>]. The script prints how many redactions it made. Read the
output before committing it, because a pattern list cannot catch everything.

Usage (from the repository root):
    python3 ai_documentation/tools/export_claude_transcript.py \
        ~/.claude/projects/<project-dir>/<session-id>.jsonl \
        ai_documentation/claude_session_<date>.md --title "..."
Add --sidechain to export a sub-agent log (subagents/agent-*.jsonl); then its
"user" turns are the prompts it received from the main session.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

STRIP_TAGS = re.compile(
    r"<(system-reminder|ide_opened_file|ide_selection|local-command-caveat|"
    r"local-command-stdout|command-name|command-message|command-args)>.*?</\1>",
    re.S,
)
PASTE_TAGS = re.compile(r"</?pasted_content[^>]*>")

REDACTIONS = [
    ("jwt", re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
    ("supabase-url", re.compile(r"https://[a-z0-9]{15,}\.supabase\.co\S*")),
    ("api-key", re.compile(r"\b(?:sk|pk|rk|sbp|ghp|gho|github_pat|hf)_[A-Za-z0-9_-]{16,}")),
    ("hex-secret", re.compile(r"\b[0-9a-fA-F]{64}\b(?![^\n]*(?:sha256|fingerprint|commit|revision|@))")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("password-assign", re.compile(r"(?i)\b(password|passwd|secret|service_key|anon_key|hash_key)\s*[=:]\s*\S{6,}")),
]
EMAIL_ALLOW = {"noreply@anthropic.com"}


def redact(text: str, counts: Counter) -> str:
    for kind, pat in REDACTIONS:
        def sub(m, kind=kind):
            if kind == "email" and m.group(0) in EMAIL_ALLOW:
                return m.group(0)
            counts[kind] += 1
            return f"[REDACTED:{kind}]"
        text = pat.sub(sub, text)
    return text


def clean_user_text(text: str) -> str:
    text = STRIP_TAGS.sub("", text)
    text = PASTE_TAGS.sub("", text)
    return text.strip()


def entries(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def render(path: Path, title: str, sidechain: bool) -> tuple[str, Counter, Counter]:
    counts, kinds = Counter(), Counter()
    out = [f"# {title}", "",
           f"Exported from the Claude Code session log `{path.name}` with "
           "`ai_documentation/tools/export_claude_transcript.py`.",
           "Prompts and visible replies are verbatim, apart from redaction markers. Hidden reasoning, "
           "tool results and harness tags are omitted. Times are UTC, as in the log.", ""]
    for e in entries(path):
        if bool(e.get("isSidechain")) != sidechain or e.get("type") not in ("user", "assistant"):
            continue
        if e.get("isCompactSummary") or e.get("isMeta"):
            kinds["skipped-summary/meta"] += 1
            continue
        msg = e.get("message") or {}
        content = msg.get("content")
        ts = (e.get("timestamp") or "")[:19].replace("T", " ")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else (content or [])
        if e["type"] == "user":
            texts = [clean_user_text(b.get("text", "")) for b in blocks if b.get("type") == "text"]
            texts = [t for t in texts if t and not t.startswith("[Request interrupted")]
            if texts:
                kinds["user"] += 1
                out += [f"## User ({ts} UTC)", "", redact("\n\n".join(texts), counts), ""]
        else:
            for b in blocks:
                if b.get("type") == "text" and b.get("text", "").strip():
                    kinds["assistant"] += 1
                    out += [f"### Claude ({ts} UTC)", "", redact(b["text"].strip(), counts), ""]
                elif b.get("type") == "tool_use" and b.get("name") in ("Agent", "SendMessage"):
                    inp = b.get("input") or {}
                    body = inp.get("prompt") or inp.get("message") or ""
                    label = inp.get("description") or inp.get("to") or ""
                    kinds["agent-instruction"] += 1
                    out += [f"### Claude → sub-agent via {b['name']} ({label}) ({ts} UTC)", "",
                            "```text", redact(body, counts).replace("```", "``​`"), "```", ""]
                elif b.get("type") == "thinking":
                    kinds["omitted-thinking"] += 1
                elif b.get("type") == "tool_use":
                    kinds["omitted-tool-call"] += 1
    return "\n".join(out) + "\n", counts, kinds


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--title", default="Claude Code session transcript")
    ap.add_argument("--sidechain", action="store_true", help="export a sub-agent log")
    a = ap.parse_args()
    if a.out.exists():
        print(f"refusing to overwrite {a.out}", file=sys.stderr)
        return 2
    md, counts, kinds = render(a.log, a.title, a.sidechain)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(md, encoding="utf-8")
    print(f"wrote {a.out} ({len(md):,} chars)")
    print("sections:", dict(kinds))
    print("redactions:", dict(counts) or "none")
    if counts:
        print("Review every [REDACTED:...] marker before committing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
