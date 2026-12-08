# CLC - Product 6: “FineTuneFleet”: A Fine-Tuned LLM as a Service

> Copied verbatim from the Halo assignment page (saved by Emma on 2026-12-07). Navigation,
> calendar and other assignments' entries were removed; the assignment text is unchanged.

Start Date & Time

Nov 16, 2026, 12:00 AM

Due Date & Time

Dec 5, 2026, 11:59 PM

Points
80
Rubric
View Rubric
Assessment Traits
Group
Assessment Description
Natural language processing engineers, machine learning engineers, and AI product developers are increasingly tasked with determining whether fine-tuned language models can provide a cost-effective alternative to large commercial AI systems. In this assignment, you will design, build, and deploy a cloud-based application that compares a fine-tuned transformer model with a zero-shot baseline for either SMS spam classification or email summarization. You will apply concepts related to transfer learning, model fine-tuning, hyperparameter optimization, performance evaluation, API development, cloud deployment, and experiment tracking while collecting evidence to support model-selection decisions. Through this project, you will gain practical experience with modern NLP workflows and develop the analytical skills needed to evaluate tradeoffs among model quality, latency, cost, reproducibility, and responsible AI deployment in real-world business environments.

Product Brief

A small communications team needs either a spam classifier for an inbound-SMS form, or a short-email summarizer for a daily digest. They have read the marketing for frontier-LLM APIs and want to know whether a fine-tuned small model on free-tier compute would be cheaper, faster, and good enough. They also want every training experiment recorded so a future engineer can reproduce the choice you made. Your job is to find out, build the answer, and ship it as a hosted product with a clear cost-and-quality story. 

Architecture (Three Clouds)

The customer-facing Streamlit dashboard is not part of this assignment. It is built and deployed individually in Product 6B: “FleetDeck,” against the service and the experiment store you build here.

FastAPI on Render.com hosts the fine-tuned model behind /predict and the zero-shot baseline behind /predict_zero_shot.

Supabase holds the training corpus as a documents table with split labels, an experiments table (one row per Trainer run, with hyperparameters, headline metric, training duration, and checkpoint path), and a predictions table (request hash, fine-tuned output, zero-shot output, latency_ms).

 

Build Steps 

Complete the Build Steps as a group.

Fork the Three-Cloud Product Template. Choose ONE task variant: (A) SMS spam classification fine-tuned from distilbert-base-uncased, or (B) short-email summarization fine-tuned from t5-small. Document the customer scenario in the README pitch. 

Author a SQL migration for documents (id, text, label_or_summary, split), experiments (id, base_model, lr, batch_size, epochs, headline_metric, duration_seconds, created_at), and predictions(request_hash, fine_tuned_output, zero_shot_output, latency_ms, served_by_experiment_id, created_at). Apply it to Supabase. 

Prepare the dataset using Hugging Face datasets and load it into the documents table via db/load.py. Document the train/validation/test split, tokenization choices, and any data cleaning. 

Establish a zero-shot baseline. For (A) use an off-the-shelf pretrained classifier head; for (B) use t5-small without fine-tuning. Record the baseline metric as an experiments row tagged base_model='zero_shot'. 

Fine-tune with the Hugging Face Trainer API. Run at least three hyperparameter configurations (learning rate, batch size, epochs); each run inserts a row into experiments. Keep the best checkpoint. 

Evaluate the fine-tuned model with task-appropriate metrics (accuracy + F1 for A, ROUGE-1 / ROUGE-L for B). Report Δ vs. zero-shot baseline, plus a 95% bootstrap confidence interval on the headline metric. Persist the final headline numbers to experiments. 

Wrap the fine-tuned model behind a FastAPI POST /predict endpoint that also writes to predictions. Also expose POST /predict_zero_shot (the baseline), GET /experiments (returns a leaderboard from Supabase), GET /healthz, GET /version, and GET /metrics. 

The customer-facing Streamlit interface is not built here. Each student builds and deploys it individually in Product 6B: “FleetDeck.” Your FastAPI service and your experiments table must therefore be reachable, documented, and stable enough for a classmate’s dashboard to read them.

Product Presentation

Record a video screencast (3- to 5- minutes) professionally demonstrating your working product, from end-to-end, and your understanding of how the product was built.

Note: Each individual group member must create their own video demonstrating the working product to be included in the README file deliverable.

The video must:

Demonstrate the product working, end to end

Explain the theoretical concepts applied to the product and how have you implemented the concepts in the project.

Describe your specific, individual contribution to the team effort

 

 

Engineering Report

Write a report (800- to 1000-words) in README.

 

Note: Each individual group member must submit their own report, which can be submitted as a link to a shared file within the README file.

The report must include:

 

Decision Justification. Defend the model and dataset choice, and answer the customer’s real question: is the fine-tuned small model cheaper, faster, and good enough for this job? Cite numbers from the experiment leaderboard, not adjectives. 

Ethical Reflection. Discuss one realistic bias or misuse risk for your fine-tuned model, and describe a concrete mitigation you built into (or would build into) the service. Discuss what should and should not be persisted to Supabase (e.g., the original SMS/email text vs. only its hash). 

Worldview Reflection: Fine-tuning bends a model toward your data, and your data came from people. “Do not withhold good from those to whom it is due, when it is in your power to do it” (Proverbs 3:27, ESV). State what your service owes the people whose messages trained it, and what it persists about them.

Pytest Tests (tests/): Cover schema validation for /predict, a regression test that a frozen reference input produces a stable output, a behavioral test that the fine-tuned model strictly outperforms the zero-shot baseline on the held-out evaluation set, and a Supabase test that confirms each /predict call writes a row joined to an experiments row. 

Deployment: Deploy the FastAPI service on Render.com and the Supabase project. Include the README with the following links: Render.com, the Supabase project reference, and links to videos. 

Deliverables

Submit the following in a README:

GitHub URL 

Render.com URL

Supabase project reference

Product Presentation link(s)

Engineering Report link(s)

 

Note: Each individual in the CLC must include written evidence of your individual contribution to the project, as part of the team submission. Evidence must:

Summarize the key points as bullet points

List all of the tasks identified in the project

Associated Press style is not required, but solid academic writing is expected.

This assignment uses a rubric. Please review the rubric prior to beginning the assignment to become familiar with the expectations for successful completion.

You are not required to submit this assignment to LopesWrite.
