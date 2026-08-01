# Long-term preference memory

## Storage responsibilities

| Component | Responsibility |
|---|---|
| PostgreSQL `preference_evidence` | Append-only, idempotent evidence ledger |
| PostgreSQL `long_term_preferences` | Materialized candidate/active/rejected profile |
| PostgreSQL `preference_profiles` | Per-user profile version |
| PostgreSQL `preference_outbox` | Reliable cache-refresh event |
| Redis | Disposable, versioned active-profile snapshot |
| LangGraph State | Only the snapshot and evidence needed by the current run |
| LangGraph Checkpointer | Per-thread execution state, not cross-user preference truth |

## Read path

```text
user_id
  -> Redis active snapshot
  -> on miss/failure: PostgreSQL profile
  -> context match
  -> current-turn override
  -> requirements.effective_preferences
  -> domestic business adapters
```

Current-turn constraints and preferences always override long-term preferences. Close
soft choices such as two hotel brands are injected together instead of forcing a
clarification.

## Write path

```text
structured preference evidence
  -> idempotent PostgreSQL insert
  -> materialized profile update
  -> profile_version increment
  -> outbox event
  -> version-safe Redis refresh
```

System-generated recommendations and behavioral observations are stored for audit but
do not increase semantic brand confidence. Explicit durable preferences become active
immediately. Repeated requests start as candidates and activate only after the scoring
threshold.

## Hotel preference registry and execution context

`registry.py` is the reviewed contract between durable hotel memories and
business execution. A registry entry declares the canonical key, value shape,
consumers, multi-value behavior, and exact injection targets. Unknown
`hotel.*` records may remain in evidence/profile storage, but they are not
injected into a real query until a registry entry is added.

The current hotel catalog covers brand, area, star/type/bed preferences,
amenities, quietness, night safety, subway access, newer hotels, remote-area
avoidance, and positive/negative review attributes.

The hotel node receives a compiled `HotelContext`, not the complete graph
state. `ContextCompiler.for_hotel()` keeps only hotel trip constraints,
effective hotel preferences, hotel preference provenance, the profile snapshot
version, the current revision task, and the execution phase.

The same boundary now applies to flights. The flight registry covers airline,
cabin class, outbound/return time windows, red-eye avoidance, and nonstop
preference. `ContextCompiler.for_flight()` exposes only flight search
constraints and effective flight preferences. Cabin class is compiled into the
provider request; airline, time-window, red-eye, and nonstop preferences affect
candidate ranking. These are soft ranking preferences: a mandatory nonstop or
time constraint still belongs in the current turn's hard constraints.

Itinerary memory is also registry-driven. The initial catalog covers interests,
pace, avoid terms, indoor/outdoor environment, mobility mode, walking
tolerance, and compact-route preference. `ItineraryContext` contains only
itinerary constraints and preferences plus the selected flight's arrival/return
times and the selected hotel's area/anchor. It does not copy complete flight or
hotel candidate pools. Indoor/outdoor and walking preferences are compiled into
retrieval themes, pace adjustments, avoid terms, and compact-route scoring that
the current deterministic planner can execute.

## Local setup

1. Copy `.env.example` to `.env` and set `TRAVEL_POSTGRES_DSN`.
2. Optionally set `TRAVEL_REDIS_URL`; PostgreSQL remains authoritative without Redis.
3. Apply application migrations:

   ```powershell
   cd python
   python scripts/migrate_preference_db.py
   ```

4. During deployment, initialize LangGraph checkpoint tables once with
   `production_graph_from_env(setup_checkpointer=True)`.
5. Run the provider-backed proof:

   ```powershell
   cd python
   python scripts/preference_real_query_demo.py
   ```

The Web Demo creates an anonymous browser ID for local testing. Production must replace
that ID with a server-verified authenticated subject and must verify ownership of every
conversation and goal.
