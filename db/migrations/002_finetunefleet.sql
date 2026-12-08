-- 002_finetunefleet.sql  (ADDITIVE: leaves 001_init.sql and its tables untouched)
-- FineTuneFleet: SMS spam fine-tuning experiment store.
-- Apply manually in the Supabase SQL Editor. Not applied by tooling.
--
-- Access model
--   * The API uses the SERVICE-ROLE key (bypasses RLS) and is the only writer.
--   * The Streamlit UI uses the ANON key and may only SELECT the safe summary
--     tables: dataset_versions, experiments, evaluation_results, model_comparisons.
--   * documents (corpus text) and predictions (per-request logs) have RLS
--     enabled and NO anon policy -> anon gets zero rows.
--   * User-submitted text is never stored: predictions keep a keyed hash only.
--
-- Standalone: needs no other migration, extension, or function (001_init.sql is
-- NOT required; none of its tables are referenced). Idempotent: every statement
-- is IF NOT EXISTS / DROP POLICY IF EXISTS / GRANT / REVOKE, and nothing drops
-- tables or deletes rows. Runs as one transaction: all or nothing.

begin;

-- ---------------------------------------------------------------------------
-- dataset_versions: one row per reproducible split of the public corpus.
-- ---------------------------------------------------------------------------
create table if not exists dataset_versions (
    dataset_version       text primary key,
    dataset_name          text        not null,
    source_url            text        not null,
    source_archive_sha256 text        not null,
    source_file_sha256    text        not null,
    split_seed            integer     not null,
    split_ratios          jsonb       not null,
    normalization         text        not null,
    fingerprint           text        not null,
    counts                jsonb       not null,
    created_at            timestamptz not null default now()
);

-- ---------------------------------------------------------------------------
-- documents: the labelled public corpus with split labels. NOT anon-readable.
--   source_sha256 = hash of the exact source text (row identity)
--   group_sha256  = hash of the normalized text (duplicate group; one split per group)
-- ---------------------------------------------------------------------------
create table if not exists documents (
    id                      bigint generated always as identity primary key,
    dataset_version         text        not null references dataset_versions (dataset_version) on delete cascade,
    source_line             integer     not null check (source_line >= 1),
    text                    text        not null,
    source_sha256           text        not null,
    group_sha256            text        not null,
    label                   smallint    not null check (label in (0, 1)),
    label_name              text        not null check (label_name in ('ham', 'spam')),
    split                   text        not null check (split in ('train', 'validation', 'test', 'adversarial_local', 'excluded')),
    is_group_representative boolean     not null,
    exclusion_reason        text,
    char_len                integer     not null,
    created_at              timestamptz not null default now(),
    unique (dataset_version, source_line)
);
create index if not exists idx_documents_version_split on documents (dataset_version, split);
create index if not exists idx_documents_group         on documents (group_sha256);

-- ---------------------------------------------------------------------------
-- experiments: one row per fine-tuning configuration AND one per zero-shot
-- baseline. Safe summary only (no text, no keys). anon SELECT.
-- ---------------------------------------------------------------------------
create table if not exists experiments (
    id                   bigint generated always as identity primary key,
    run_name             text        not null unique,
    kind                 text        not null check (kind in ('fine_tuned', 'zero_shot')),
    dataset_version      text        not null references dataset_versions (dataset_version),
    base_model           text        not null,
    base_model_revision  text        not null,
    seed                 integer,
    hyperparams          jsonb       not null default '{}'::jsonb,
    selection_metric     text        not null,
    best_checkpoint_step integer,
    train_examples       integer,
    train_duration_s     double precision,
    train_device         text,
    status               text        not null default 'completed' check (status in ('completed', 'failed')),
    is_selected          boolean     not null default false,
    is_deployed          boolean     not null default false,
    artifact_sha256      text,
    git_sha              text,
    notes                text,
    created_at           timestamptz not null default now()
);
-- At most one deployed model per kind.
create unique index if not exists uq_experiments_deployed_kind
    on experiments (kind) where is_deployed;

-- ---------------------------------------------------------------------------
-- evaluation_results: metrics + 95% bootstrap CIs per (experiment, split).
-- split='validation' rows are the selection leaderboard; split='test' rows
-- are the final held-out report. anon SELECT.
-- ---------------------------------------------------------------------------
create table if not exists evaluation_results (
    id                  bigint generated always as identity primary key,
    experiment_id       bigint      not null references experiments (id) on delete cascade,
    split               text        not null check (split in ('validation', 'test', 'adversarial_local')),
    n_examples          integer     not null,
    n_spam              integer     not null,
    f1_spam             double precision not null,
    f1_spam_ci_low      double precision not null,
    f1_spam_ci_high     double precision not null,
    precision_spam      double precision not null,
    precision_spam_ci_low  double precision not null,
    precision_spam_ci_high double precision not null,
    recall_spam         double precision not null,
    recall_spam_ci_low  double precision not null,
    recall_spam_ci_high double precision not null,
    accuracy            double precision not null,
    accuracy_ci_low     double precision not null,
    accuracy_ci_high    double precision not null,
    confusion           jsonb       not null,
    bootstrap_samples   integer     not null,
    bootstrap_seed      integer     not null,
    latency_ms_p50      double precision,
    latency_ms_p95      double precision,
    eval_device         text,
    created_at          timestamptz not null default now(),
    unique (experiment_id, split)
);

-- ---------------------------------------------------------------------------
-- model_comparisons: paired-bootstrap difference between two experiments on
-- the same examples. delta = metric(a) - metric(b). anon SELECT.
-- ---------------------------------------------------------------------------
create table if not exists model_comparisons (
    id                bigint generated always as identity primary key,
    split             text        not null check (split in ('validation', 'test', 'adversarial_local')),
    experiment_a_id   bigint      not null references experiments (id) on delete cascade,
    experiment_b_id   bigint      not null references experiments (id) on delete cascade,
    metric            text        not null,
    delta             double precision not null,
    ci_low            double precision not null,
    ci_high           double precision not null,
    method            text        not null default 'paired_bootstrap',
    bootstrap_samples integer     not null,
    bootstrap_seed    integer     not null,
    n_examples        integer     not null,
    created_at        timestamptz not null default now(),
    unique (split, experiment_a_id, experiment_b_id, metric)
);

-- ---------------------------------------------------------------------------
-- predictions: one row per SUCCESSFUL live prediction, linked to the serving
-- experiment. Keyed hash of the input only; never the text. NOT anon-readable.
-- ---------------------------------------------------------------------------
create table if not exists predictions (
    id               bigint generated always as identity primary key,
    experiment_id    bigint      not null references experiments (id),
    endpoint         text        not null check (endpoint in ('predict', 'predict_zero_shot')),
    request_id       uuid        not null,
    input_hash       text        not null,
    hash_scheme      text        not null,
    input_char_len   integer     not null,
    label            smallint    not null check (label in (0, 1)),
    label_name       text        not null check (label_name in ('ham', 'spam')),
    spam_probability double precision not null,
    latency_ms       double precision not null,
    source           text        not null check (source in ('api', 'ui_try_it', 'ui_cost_batch', 'test')),
    created_at       timestamptz not null default now()
);
create index if not exists idx_predictions_experiment on predictions (experiment_id);
create index if not exists idx_predictions_created_at on predictions (created_at desc);
create index if not exists idx_predictions_request    on predictions (request_id);

-- ---------------------------------------------------------------------------
-- Row Level Security
-- ---------------------------------------------------------------------------
alter table dataset_versions   enable row level security;
alter table documents          enable row level security;
alter table experiments        enable row level security;
alter table evaluation_results enable row level security;
alter table model_comparisons  enable row level security;
alter table predictions        enable row level security;

drop policy if exists "anon can read dataset_versions" on dataset_versions;
create policy "anon can read dataset_versions"
    on dataset_versions for select to anon, authenticated using (true);

drop policy if exists "anon can read experiments" on experiments;
create policy "anon can read experiments"
    on experiments for select to anon, authenticated using (true);

drop policy if exists "anon can read evaluation_results" on evaluation_results;
create policy "anon can read evaluation_results"
    on evaluation_results for select to anon, authenticated using (true);

drop policy if exists "anon can read model_comparisons" on model_comparisons;
create policy "anon can read model_comparisons"
    on model_comparisons for select to anon, authenticated using (true);

-- documents and predictions: intentionally NO anon/authenticated policy.

-- ---------------------------------------------------------------------------
-- Table privileges. Explicit, so the result does not depend on the project's
-- default privileges or its "expose new tables to the Data API" setting.
--   * anon / authenticated: SELECT on the four summary tables only, never write.
--   * documents / predictions: no privileges at all for anon / authenticated.
--   * service_role (API tier, bypasses RLS): full access for the writer.
-- ---------------------------------------------------------------------------
revoke all on table dataset_versions, documents, experiments,
                    evaluation_results, model_comparisons, predictions
    from anon, authenticated;

grant select on table dataset_versions, experiments,
                      evaluation_results, model_comparisons
    to anon, authenticated;

grant select, insert, update, delete on table
    dataset_versions, documents, experiments,
    evaluation_results, model_comparisons, predictions
    to service_role;

commit;
