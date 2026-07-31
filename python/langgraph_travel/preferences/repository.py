from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from threading import RLock
from typing import Protocol

from .models import PreferenceEvidence, PreferenceRecord, PreferenceSnapshot, utc_now


class PreferenceRepository(Protocol):
    def load_snapshot(self, user_id: str) -> PreferenceSnapshot: ...
    def append_evidence(self, evidence: PreferenceEvidence) -> int: ...
    def record_evidence(self, evidence: PreferenceEvidence) -> int: ...
    def process_pending(self, limit: int = 100) -> int: ...
    def pending_cache_refreshes(self, limit: int = 100) -> list[dict]: ...
    def mark_cache_refreshed(self, outbox_ids: list[int]) -> None: ...


def _materialized(evidence_type: str) -> bool:
    return evidence_type in {"explicit_long_term", "repeated_request", "explicit_rejection"}


def _confidence(evidence_count: int, distinct_goal_count: int) -> float:
    z = -2.2 + 0.35 * evidence_count + 0.9 * distinct_goal_count
    return round(1.0 / (1.0 + math.exp(-z)), 4)


class InMemoryPreferenceRepository:
    """Deterministic repository used by graph tests and local demos."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._profiles: dict[str, int] = defaultdict(int)
        self._records: dict[tuple[str, str, str, str], PreferenceRecord] = {}
        self._events: set[str] = set()
        self._pending: dict[str, PreferenceEvidence] = {}
        self._goals: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
        self._sequence = 0

    def load_snapshot(self, user_id: str) -> PreferenceSnapshot:
        with self._lock:
            preferences = [
                item.model_copy(deep=True)
                for key, item in self._records.items()
                if key[0] == user_id and item.status in {"active", "candidate"}
            ]
            return PreferenceSnapshot(
                user_id=user_id,
                profile_version=self._profiles[user_id],
                preferences=preferences,
                source="memory",
            )

    def record_evidence(self, evidence: PreferenceEvidence) -> int:
        with self._lock:
            if evidence.event_id in self._events:
                return self._profiles[evidence.user_id]
            self._events.add(evidence.event_id)
            if not _materialized(evidence.evidence_type):
                return self._profiles[evidence.user_id]

            key = (
                evidence.user_id,
                evidence.preference_key,
                _canonical(evidence.preference_value),
                _canonical(evidence.scope),
            )
            current = self._records.get(key)
            self._sequence += 1
            if current is None:
                current = PreferenceRecord(
                    preference_id=self._sequence,
                    user_id=evidence.user_id,
                    preference_key=evidence.preference_key,
                    preference_value=evidence.preference_value,
                    scope=evidence.scope,
                )
            current.evidence_count += 1
            if evidence.goal_id:
                self._goals[key].add(evidence.goal_id)
            current.distinct_goal_count = len(self._goals[key])
            current.last_evidence_at = evidence.occurred_at
            current.updated_at = utc_now()

            if evidence.evidence_type == "explicit_rejection":
                current.status = "rejected"
                current.confidence = 0.0
            elif evidence.evidence_type == "explicit_long_term":
                current.status = "active"
                current.confidence = max(current.confidence, evidence.classifier_confidence or 0.9)
                current.activated_at = current.activated_at or utc_now()
            else:
                current.confidence = _confidence(current.evidence_count, current.distinct_goal_count)
                if current.confidence >= 0.72:
                    current.status = "active"
                    current.activated_at = current.activated_at or utc_now()
                else:
                    current.status = "candidate"

            self._records[key] = current
            self._profiles[evidence.user_id] += 1
            return self._profiles[evidence.user_id]

    def append_evidence(self, evidence: PreferenceEvidence) -> int:
        with self._lock:
            if evidence.event_id in self._events or evidence.event_id in self._pending:
                return self._profiles[evidence.user_id]
            if evidence.evidence_type == "repeated_request":
                self._pending[evidence.event_id] = evidence.model_copy(deep=True)
            else:
                self._events.add(evidence.event_id)
            return self._profiles[evidence.user_id]

    def process_pending(self, limit: int = 100) -> int:
        with self._lock:
            items = list(self._pending.items())[:limit]
            for event_id, evidence in items:
                self._pending.pop(event_id, None)
                self.record_evidence(evidence)
            return len(items)

    def pending_cache_refreshes(self, limit: int = 100) -> list[dict]:
        return []

    def mark_cache_refreshed(self, outbox_ids: list[int]) -> None:
        return None


class PostgresPreferenceRepository:
    """PostgreSQL source of truth for preference evidence and materialized profiles."""

    def __init__(self, pool) -> None:
        self.pool = pool

    @classmethod
    def from_dsn(cls, dsn: str, *, min_size: int = 1, max_size: int = 10):
        from psycopg_pool import ConnectionPool

        return cls(ConnectionPool(dsn, min_size=min_size, max_size=max_size, open=True))

    def load_snapshot(self, user_id: str) -> PreferenceSnapshot:
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "select profile_version from preference_profiles where user_id = %s",
                    (user_id,),
                )
                profile = cur.fetchone()
                cur.execute(
                    """
                    select id, user_id, preference_key, preference_value, scope, status,
                           confidence, evidence_count, distinct_goal_count,
                           last_evidence_at, activated_at, updated_at
                    from long_term_preferences
                    where user_id = %s and status in ('active', 'candidate')
                    order by preference_key, confidence desc, updated_at desc
                    """,
                    (user_id,),
                )
                rows = cur.fetchall()
        return PreferenceSnapshot(
            user_id=user_id,
            profile_version=int(profile[0]) if profile else 0,
            preferences=[
                PreferenceRecord(
                    preference_id=row[0],
                    user_id=row[1],
                    preference_key=row[2],
                    preference_value=row[3],
                    scope=row[4],
                    status=row[5],
                    confidence=float(row[6]),
                    evidence_count=row[7],
                    distinct_goal_count=row[8],
                    last_evidence_at=row[9],
                    activated_at=row[10],
                    updated_at=row[11],
                )
                for row in rows
            ],
            source="postgresql",
        )

    def record_evidence(self, evidence: PreferenceEvidence) -> int:
        value_json = json.dumps(evidence.preference_value, ensure_ascii=False)
        scope_json = json.dumps(evidence.scope, ensure_ascii=False, sort_keys=True)
        with self.pool.connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        insert into preference_evidence (
                            event_id, user_id, conversation_id, goal_id, turn_id,
                            preference_key, preference_value, scope, evidence_type,
                            evidence_weight, classifier_confidence, occurred_at, metadata
                        )
                        values (
                            %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s,
                            %s, %s, %s, %s::jsonb
                        )
                        on conflict (event_id) do nothing
                        returning id
                        """,
                        (
                            evidence.event_id,
                            evidence.user_id,
                            evidence.conversation_id,
                            evidence.goal_id,
                            evidence.turn_id,
                            evidence.preference_key,
                            value_json,
                            scope_json,
                            evidence.evidence_type,
                            evidence.evidence_weight,
                            evidence.classifier_confidence,
                            evidence.occurred_at,
                            json.dumps(evidence.metadata, ensure_ascii=False),
                        ),
                    )
                    inserted = cur.fetchone()
                    cur.execute(
                        """
                        insert into preference_profiles (user_id)
                        values (%s)
                        on conflict (user_id) do nothing
                        """,
                        (evidence.user_id,),
                    )
                    if inserted is None or not _materialized(evidence.evidence_type):
                        if inserted is not None:
                            cur.execute(
                                """
                                update preference_evidence
                                set processing_status = 'ignored', processed_at = now()
                                where event_id = %s
                                """,
                                (evidence.event_id,),
                            )
                        cur.execute(
                            "select profile_version from preference_profiles where user_id = %s",
                            (evidence.user_id,),
                        )
                        return int(cur.fetchone()[0])

                    version = self._materialize(cur, evidence, value_json, scope_json)
                    cur.execute(
                        """
                        update preference_evidence
                        set processing_status = 'processed', processed_at = now()
                        where event_id = %s
                        """,
                        (evidence.event_id,),
                    )
                    return version

    def append_evidence(self, evidence: PreferenceEvidence) -> int:
        value_json = json.dumps(evidence.preference_value, ensure_ascii=False)
        scope_json = json.dumps(evidence.scope, ensure_ascii=False, sort_keys=True)
        with self.pool.connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        insert into preference_evidence (
                            event_id, user_id, conversation_id, goal_id, turn_id,
                            preference_key, preference_value, scope, evidence_type,
                            evidence_weight, classifier_confidence, occurred_at, metadata
                        )
                        values (
                            %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s,
                            %s, %s, %s, %s::jsonb
                        )
                        on conflict (event_id) do nothing
                        """,
                        (
                            evidence.event_id,
                            evidence.user_id,
                            evidence.conversation_id,
                            evidence.goal_id,
                            evidence.turn_id,
                            evidence.preference_key,
                            value_json,
                            scope_json,
                            evidence.evidence_type,
                            evidence.evidence_weight,
                            evidence.classifier_confidence,
                            evidence.occurred_at,
                            json.dumps(evidence.metadata, ensure_ascii=False),
                        ),
                    )
                    cur.execute(
                        """
                        insert into preference_profiles (user_id)
                        values (%s)
                        on conflict (user_id) do nothing
                        """,
                        (evidence.user_id,),
                    )
                    if evidence.evidence_type != "repeated_request":
                        cur.execute(
                            """
                            update preference_evidence
                            set processing_status = 'ignored', processed_at = now()
                            where event_id = %s and processing_status = 'pending'
                            """,
                            (evidence.event_id,),
                        )
                    cur.execute(
                        "select profile_version from preference_profiles where user_id = %s",
                        (evidence.user_id,),
                    )
                    return int(cur.fetchone()[0])

    def process_pending(self, limit: int = 100) -> int:
        processed = 0
        with self.pool.connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        select event_id, user_id, conversation_id, goal_id, turn_id,
                               preference_key, preference_value, scope, evidence_type,
                               evidence_weight, classifier_confidence, occurred_at, metadata
                        from preference_evidence
                        where processing_status = 'pending'
                          and evidence_type = 'repeated_request'
                        order by occurred_at, id
                        for update skip locked
                        limit %s
                        """,
                        (limit,),
                    )
                    rows = cur.fetchall()
                    for row in rows:
                        evidence = PreferenceEvidence(
                            event_id=row[0],
                            user_id=row[1],
                            conversation_id=row[2],
                            goal_id=row[3],
                            turn_id=row[4],
                            preference_key=row[5],
                            preference_value=row[6],
                            scope=row[7],
                            evidence_type=row[8],
                            evidence_weight=float(row[9]),
                            classifier_confidence=(
                                float(row[10]) if row[10] is not None else None
                            ),
                            occurred_at=row[11],
                            metadata=row[12],
                        )
                        self._materialize(
                            cur,
                            evidence,
                            json.dumps(
                                evidence.preference_value, ensure_ascii=False
                            ),
                            json.dumps(
                                evidence.scope,
                                ensure_ascii=False,
                                sort_keys=True,
                            ),
                        )
                        cur.execute(
                            """
                            update preference_evidence
                            set processing_status = 'processed', processed_at = now()
                            where event_id = %s
                            """,
                            (evidence.event_id,),
                        )
                        processed += 1
        return processed

    def pending_cache_refreshes(self, limit: int = 100) -> list[dict]:
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    select id, user_id, profile_version
                    from preference_outbox
                    where status = 'pending'
                      and available_at <= now()
                    order by id
                    limit %s
                    """,
                    (limit,),
                )
                return [
                    {
                        "outbox_id": int(row[0]),
                        "user_id": row[1],
                        "profile_version": int(row[2]),
                    }
                    for row in cur.fetchall()
                ]

    def mark_cache_refreshed(self, outbox_ids: list[int]) -> None:
        if not outbox_ids:
            return
        with self.pool.connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        update preference_outbox
                        set status = 'done', processed_at = now()
                        where id = any(%s) and status = 'pending'
                        """,
                        (outbox_ids,),
                    )

    def _materialize(self, cur, evidence: PreferenceEvidence, value_json: str, scope_json: str) -> int:
        cur.execute(
            """
            select id, confidence, evidence_count, status, activated_at
            from long_term_preferences
            where user_id = %s
              and preference_key = %s
              and preference_value = %s::jsonb
              and scope = %s::jsonb
            for update
            """,
            (evidence.user_id, evidence.preference_key, value_json, scope_json),
        )
        row = cur.fetchone()
        evidence_count = (int(row[2]) if row else 0) + 1
        cur.execute(
            """
            select count(distinct goal_id)
            from preference_evidence
            where user_id = %s
              and preference_key = %s
              and preference_value = %s::jsonb
              and scope = %s::jsonb
              and goal_id is not null
            """,
            (evidence.user_id, evidence.preference_key, value_json, scope_json),
        )
        distinct_goals = int(cur.fetchone()[0])
        if evidence.evidence_type == "explicit_rejection":
            status, confidence = "rejected", 0.0
        elif evidence.evidence_type == "explicit_long_term":
            status = "active"
            confidence = max(float(row[1]) if row else 0.0, evidence.classifier_confidence or 0.9)
        else:
            confidence = _confidence(evidence_count, distinct_goals)
            status = "active" if confidence >= 0.72 else "candidate"
        activated_at = row[4] if row else None
        if status == "active" and activated_at is None:
            activated_at = utc_now()

        cur.execute(
            """
            insert into long_term_preferences (
                user_id, preference_key, preference_value, scope, status,
                confidence, evidence_count, distinct_goal_count,
                last_evidence_at, activated_at
            )
            values (%s, %s, %s::jsonb, %s::jsonb, %s, %s, %s, %s, %s, %s)
            on conflict (user_id, preference_key, value_hash, scope_hash)
            do update set
                status = excluded.status,
                confidence = excluded.confidence,
                evidence_count = excluded.evidence_count,
                distinct_goal_count = excluded.distinct_goal_count,
                last_evidence_at = excluded.last_evidence_at,
                activated_at = coalesce(long_term_preferences.activated_at, excluded.activated_at),
                updated_at = now()
            """,
            (
                evidence.user_id,
                evidence.preference_key,
                value_json,
                scope_json,
                status,
                confidence,
                evidence_count,
                distinct_goals,
                evidence.occurred_at,
                activated_at,
            ),
        )
        cur.execute(
            """
            update preference_profiles
            set profile_version = profile_version + 1, updated_at = now()
            where user_id = %s
            returning profile_version
            """,
            (evidence.user_id,),
        )
        version = int(cur.fetchone()[0])
        cur.execute(
            """
            insert into preference_outbox (user_id, profile_version, event_type, payload)
            values (%s, %s, 'preference_profile_changed', %s::jsonb)
            """,
            (
                evidence.user_id,
                version,
                json.dumps({"event_id": evidence.event_id}, ensure_ascii=False),
            ),
        )
        return version


def _canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
