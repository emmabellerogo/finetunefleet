# Product 6B: “FleetDeck”: Deploying the Fine-Tuning Experiment Dashboard to the Cloud

> Copied verbatim from the Halo assignment page (saved by Emma on 2026-12-07). Navigation,
> calendar and other assignments' entries were removed; the assignment text is unchanged.

Start Date & Time

Nov 16, 2026, 12:00 AM

Due Date & Time

Dec 5, 2026, 11:59 PM

Points
20
Assessment Description
Natural language processing engineers and AI product developers are judged less on the fine-tuning run itself than on whether a stakeholder can see what it bought. In this individual assignment, you will build and deploy the customer-facing tier of your team’s FineTuneFleet service: a Streamlit application, hosted on Streamlit Community Cloud, that calls your team’s Render-hosted FastAPI endpoints over HTTPS and reads the Supabase experiments table with a read-only key. You will apply concepts related to cloud deployment, secrets management, experiment reporting, uncertainty communication, and cost analysis, and you will turn a leaderboard of training runs into a decision a non-technical customer can act on.

Note: This is an individual assignment. You may target the backend your CLC built together, but the Streamlit application, its deployment, and the reflection must be your own work.

Product Brief

The communications team from Product 6 will not read your Trainer logs. They asked one question: is the fine-tuned small model cheaper, faster, and good enough? Answer it in a browser. Build and deploy the interface that puts the fine-tuned and zero-shot outputs side by side on the customer’s own input, surfaces the experiment leaderboard, and states the cost-and-latency case in numbers a manager can repeat in a meeting.

Build Steps

Fork or branch your team’s Product 6 repository. The Streamlit application lives in ui/. In the README, document which team repository and which deployed Render service your dashboard targets.

Configure secrets. The FastAPI base URL and the Supabase anon key are read from Streamlit secrets (.streamlit/secrets.toml locally, the Streamlit Cloud secrets manager when deployed). No key is committed to the repository, and the Supabase service-role key never appears in the Streamlit tier.

Build the required tabs: ‘Concepts’ (LaTeX comparison of MLM, CLM, span-corruption, and contrastive pre-training), ‘Try It’ (input form rendering the fine-tuned and zero-shot outputs side by side, with every call logged server-side to predictions), ‘Experiment Leaderboard’ (anon-key view of the experiments table sorted by headline metric), ‘Cost & Latency’ (posts a fixed batch and reports server-side latency against an estimated frontier-LLM cost, sourced from predictions), and ‘Model Card.’

Show the uncertainty. The leaderboard displays the 95% bootstrap confidence interval next to every headline metric, and the Cost & Latency tab states the assumptions behind the frontier-LLM cost estimate on the same screen as the estimate.

Fail honestly. The dashboard degrades gracefully when the Render service is cold-starting or unreachable: it surfaces the error, does not crash, and never renders a stale or fabricated prediction as if it were live.

Deploy to Streamlit Community Cloud and verify the deployed application against the deployed Render service, not a local one. Record the public URL in the README.

Verify the boundary. Confirm in the README that the Streamlit tier loads no model weights and issues no SQL writes: every prediction crosses the network to FastAPI, and every write to Supabase happens server-side.

Deployment Reflection

Write 200-300 words in the README covering all of the following:

The Customer’s Question: Answer “cheaper, faster, and good enough?” in one sentence, then support it with the numbers your own dashboard displays. Cite figures, not adjectives.

Presentation Choices: Name one design decision in the dashboard that changes how convincing the result looks, and defend it.

Worldview Reflection: A dashboard can make a weak result look strong by choosing what to show. Identify one number you were tempted to leave off and state why you included it. Counting the true cost before making a claim is the posture Scripture commends: “For which of you, desiring to build a tower, does not first sit down and count the cost, whether he has enough to complete it?” (Luke 14:28, ESV).

Deliverables

Submit the following in a README:

GitHub URL (your fork or branch)

Your deployed Streamlit Cloud URL

The team Render.com URL your dashboard targets

The Supabase project reference

Deployment Reflection

Associated Press style is not required, but solid academic writing is expected.

This assignment uses a rubric. Please review the rubric prior to beginning the assignment to become familiar with the expectations for successful completion.

You are not required to submit this assignment to LopesWrite.
