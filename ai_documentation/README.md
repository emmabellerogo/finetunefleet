# AI-use documentation: FineTuneFleet (Products 6 and 6B)

**Status: incomplete.** The required full transcripts are not in this folder yet; see "Missing records" below.

## What the course requires

The CST-435 standing instructions, section "AI tool usage — mandatory documentation", require the following for every assignment:

> - Conversation transcripts: prompts, AI responses, follow-up iterations, how suggestions were refined/debugged.
> - Prompt engineering examples for code generation, debugging, concept explanations, architecture decisions.
> - Integration notes: which parts of the code came from AI, how they were modified, what was learned, where AI guidance was followed vs. where the student deviated.
>
> Create a dedicated folder per project: `ai_documentation/` containing:
> - `ai_conversations.md` (or .txt) — full transcripts
> - `prompts_used.md` — key prompts
> - `ai_assistance_log.md` — what AI helped with

## Record types

- **Transcript:** exported verbatim from a session log.
- **Summary:** written afterwards by Claude from the session and its files. Every summary is labelled as one, and none is a transcript.
- **Pending:** the record exists outside the repository but has not been added yet.

## Files

| File | Contents | Type | Complete? |
|---|---|---|---|
| [ai_conversations.md](ai_conversations.md) | Index of transcripts and the ChatGPT disclosure | Index; transcripts pending | **No.** Claude transcripts must be exported (see below) |
| [prompts_used.md](prompts_used.md) | Key prompts | Verbatim, where available in the working context; otherwise labelled as summary | Partly. The early prompts will be verbatim once the export is added |
| [ai_assistance_log.md](ai_assistance_log.md) | What AI did, what Emma did, and the validation actually run, through deployment, CI and documentation | Summary | **No.** "What I learned" must be written by Emma |
| [tools/export_claude_transcript.py](tools/export_claude_transcript.py) | Exporter that turns a Claude Code `.jsonl` log into Markdown, with hidden reasoning and tool output removed and secrets redacted | Code written by Claude | Not yet run |

## Missing records

1. **Claude Code main-session transcript.** Session `61f2912d-…`, December 7, 2026. It covers the whole project, from planning to documentation. Emma needs to run the exporter (command in `ai_conversations.md`) after the session's last turn, then review the output for anything private.
2. **Claude sub-agent transcripts.** Workstreams A–D, four logs under that session's `subagents/` folder. They are exported the same way, with `--sidechain`.
3. **Possibly related earlier session.** A Claude Code log dated November 22, 2026 (`d667b84c-…`) exists for this project folder. Claude has not checked whether it belongs to Products 6/6B. Emma should decide whether it belongs here.
4. **ChatGPT.** At present only the disclosure sentence Emma supplied is recorded. If the instructor wants full ChatGPT transcripts under the rule above, Emma must export them; they must not be reconstructed.
5. **Teammates' AI use.** None: Emma was the sole contributor, so this folder covers all AI use on the project.
6. **"What I learned."** The course asks for it in the integration notes. Emma must write it herself.
