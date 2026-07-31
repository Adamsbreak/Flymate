create table if not exists preference_profiles (
    user_id text primary key,
    profile_version bigint not null default 0,
    updated_at timestamptz not null default now()
);

create table if not exists long_term_preferences (
    id bigint generated always as identity primary key,
    user_id text not null references preference_profiles(user_id) on delete cascade,
    preference_key text not null,
    preference_value jsonb not null,
    scope jsonb not null default '{}'::jsonb,
    value_hash text generated always as (md5(preference_value::text)) stored,
    scope_hash text generated always as (md5(scope::text)) stored,
    status text not null check (status in ('candidate', 'active', 'rejected')),
    confidence numeric(5,4) not null check (confidence between 0 and 1),
    evidence_count integer not null default 0 check (evidence_count >= 0),
    distinct_goal_count integer not null default 0 check (distinct_goal_count >= 0),
    last_evidence_at timestamptz,
    activated_at timestamptz,
    updated_at timestamptz not null default now(),
    unique (user_id, preference_key, value_hash, scope_hash)
);

create index if not exists long_term_preferences_active_user_idx
    on long_term_preferences (user_id, preference_key, confidence desc)
    where status = 'active';

create index if not exists long_term_preferences_candidate_user_idx
    on long_term_preferences (user_id, preference_key, updated_at desc)
    where status = 'candidate';

create table if not exists preference_evidence (
    id bigint generated always as identity primary key,
    event_id text not null unique,
    user_id text not null,
    conversation_id text,
    goal_id text,
    turn_id text,
    preference_key text not null,
    preference_value jsonb not null,
    scope jsonb not null default '{}'::jsonb,
    evidence_type text not null check (
        evidence_type in (
            'explicit_long_term',
            'explicit_current_only',
            'repeated_request',
            'explicit_rejection',
            'behavioral_observation',
            'system_generated'
        )
    ),
    evidence_weight numeric(6,4) not null default 0,
    classifier_confidence numeric(5,4)
        check (classifier_confidence is null or classifier_confidence between 0 and 1),
    processing_status text not null default 'pending'
        check (processing_status in ('pending', 'processed', 'ignored', 'failed')),
    occurred_at timestamptz not null default now(),
    processed_at timestamptz,
    metadata jsonb not null default '{}'::jsonb
);

create index if not exists preference_evidence_pending_idx
    on preference_evidence (occurred_at, id)
    where processing_status = 'pending';

create index if not exists preference_evidence_user_lookup_idx
    on preference_evidence (user_id, preference_key, occurred_at desc);

create table if not exists preference_outbox (
    id bigint generated always as identity primary key,
    user_id text not null,
    profile_version bigint not null,
    event_type text not null,
    payload jsonb not null default '{}'::jsonb,
    status text not null default 'pending'
        check (status in ('pending', 'processing', 'done', 'failed')),
    attempts integer not null default 0 check (attempts >= 0),
    available_at timestamptz not null default now(),
    created_at timestamptz not null default now(),
    processed_at timestamptz
);

create index if not exists preference_outbox_pending_idx
    on preference_outbox (available_at, id)
    where status = 'pending';
