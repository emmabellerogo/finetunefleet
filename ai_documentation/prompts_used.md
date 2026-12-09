# Key prompts

Prompts are given verbatim where Claude still had the exact text. Prompts that are paraphrased, because only a summary of them was left, are marked **Summary**. Every verbatim prompt will also appear in the exported transcript (see [ai_conversations.md](ai_conversations.md)); if the two ever disagree, the transcript is authoritative.

Tool: Claude Code (VS Code extension), December 7, 2026. The ChatGPT prompts are not recorded here (see ai_conversations.md).

## 1. Repository inspection and planning (architecture decision): Summary

Emma asked Claude to:
- inspect the repository and read the assignment, rubric and tutorial;
- produce a status table, propose parallel workstreams, define contracts between them, explain how to isolate the work (separate worktrees or file ownership), identify the model-memory feasibility check, and give a manual checklist.

Her constraint, quoted in the session summary: "Do not install packages, download data/models, train, create cloud resources, modify Git history, commit, push, or deploy during this inspection."

## 2. Local implementation with parallel agents (code generation): Summary

Emma asked Claude to implement the project locally with four agents, each owning separate files:
- **A:** data
- **B:** memory feasibility, zero-shot baseline, and Trainer with three configurations
- **C:** FastAPI
- **D:** the 6B Streamlit dashboard on mock data

The scenario was a small communications team with an inbound-SMS form. The primary metric was spam F1.

She also listed contract corrections that the plan had to follow:
- Only safe summaries can be read with the anon key.
- If logging fails, the API returns 503.
- Models are selected on validation only.
- Validation and test results are kept separate.
- Model differences are tested with a paired bootstrap.
- Source hashes are kept separate from group hashes.
- The migration is additive.
- No user text goes into the database or logs.
- Both endpoints run live inference.
- Mac memory numbers are provisional.

Constraints she gave, quoted in the session summary:
- "NEVER commit, push, publish release assets, deploy, create cloud resources, or apply database migrations. I handle those actions."
- "User-submitted text must stay out of database records and application logs."
- "Do not claim Mac memory measurements prove Linux free-tier compatibility."
- "Do not fabricate results or claim rubric completion prematurely."

## 3. Later steering prompts: Summary

- Verify that `.env` is ignored without showing its contents. Generate `PREDICTION_HASH_KEY` locally without printing it.
- Review `db/migrations/002_finetunefleet.sql` for a fresh Supabase project, without connecting to it.
- Accept the dataset checkpoint and keep the split fixed. Pick the winner on validation spam F1 only, and keep the test split for final evaluation.
- After Emma applied the migration: run the loader's `--apply` mode, verify the database counts and that a rerun creates no duplicates, and verify that the anon key is blocked from documents and predictions ("An empty result alone does not prove access is blocked").
- Freeze the 13 files for the dataset commit. Quoted in the session summary: "do not change the baseline because one example scored poorly. Verify the model's intended scoring method, label mapping, prompt, and training provenance. Keep any validation-tuned decision rule separate and clearly labeled."

## 4. AI documentation (this folder): Verbatim

> Create the course-required ai_documentation/ using verified Claude prompts, outputs, contributions, and test results. For ChatGPT, include only this disclosure unless course rules require more: "ChatGPT assisted with project planning, explanations, and drafting prompts." Flag any additional required records; do not fabricate them or include secrets. Keep other agents working. Do not commit, push, or deploy.

An earlier, longer version of the same request also asked:

> Use only evidence available from this conversation, agent reports, files, and commands actually run […] Preserve exact prompts/responses where accessible. Label summaries as summaries. Never include keys, passwords, .env contents, private SMS inputs, or hidden internal reasoning. Do not fabricate team contributions, timestamps, model results, or deployments.

## 5. Integration checkpoint: Verbatim

> Please give me the current integration checkpoint:
> - Has B finished all three training configurations? Report actual validation scores, selected model, zero-shot results, and memory findings.
> - Has D finished the dashboard? What is still mocked?
> - Did the anon-key access checks pass?
> - Is the AI documentation ready, and what required evidence is missing?
> - Integrate completed work and run appropriate tests. Clearly distinguish mocked tests from real-model and live-database checks.
> - Identify the next stable commit checkpoint and exact files to select.
>
> Continue independent local work. Do not commit, push, deploy, or change cloud resources.

## 6. Workflow change, so Emma runs every command herself: Verbatim

> Change of workflow: you and all background agents are coding assistants only. I will run project commands myself.
>
> Stop launching training, evaluation, comparison, dataset uploads, installations, tests, or other execution commands. If training or evaluation is currently running, stop it gracefully and preserve existing checkpoints, logs, and results. Do not delete or overwrite completed work.
>
> You may inspect files and write or fix code. No commits, pushes, deployments, or cloud changes.
>
> […]
>
> Do not run that command. Wait for me to provide its output before giving the next dependent command. Apply these rules to every background agent.

## 7. Example of Claude prompting a sub-agent: Verbatim

This is the message Claude sent to the training agent (workstream B) after prompt 6:

> WORKFLOW CHANGE from the user, effective immediately: you are a coding assistant only. Do NOT launch or relaunch training, evaluation, comparison, dataset uploads, installs, tests, or any other execution command. The integrator is stopping the running `python -m training.train --all` process now; do not restart it. Do not delete or overwrite any checkpoints, logs, artifacts, or results. You may still read files and write or fix code in your own files. Reply via SendMessage with a short hand-back: which runs finished, which files you wrote, and how training resumes (does `training.train` skip completed runs or resume from checkpoint-*?). Then stop.

The full prompts that started workstreams A–D will be in the exported transcript. They are recorded there as the "Claude → sub-agent via Agent" sections.
