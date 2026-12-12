from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    false,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from services.worker.durable_contracts import (
    MAX_RELAY_RETRIES,
    MAX_REVISION,
    MIN_NAMESPACE_RETENTION_SECONDS,
    START_PROOF_SECONDS,
    CleanupPhase,
    CoordinatorState,
    DiagnosticCode,
    EffectKind,
    EffectPhase,
    FinalizerPhase,
    StartPhase,
    TargetKind,
)

from .db import Base


class RunRecord(Base):
    __tablename__ = "runs"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    objective: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), default="pending")
    token_limit: Mapped[int] = mapped_column(Integer)
    cost_limit_usd: Mapped[float] = mapped_column(Float)
    final_output: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    trace: Mapped[list[dict]] = mapped_column(JSON, default=list)
    attachments: Mapped[list[dict]] = mapped_column(JSON, default=list)
    skills: Mapped[list[dict]] = mapped_column(JSON, default=list)
    planner_backend: Mapped[str] = mapped_column(String(40), default="deterministic")
    workflow: Mapped[str] = mapped_column(String(40), default="standard")
    current_cycle: Mapped[int] = mapped_column(Integer, default=1)
    max_cycles: Mapped[int] = mapped_column(Integer, default=1)
    workspace_root: Mapped[str | None] = mapped_column(Text, nullable=True)
    write_tools_approved: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class TraceEventRecord(Base):
    __tablename__ = "trace_events"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    task_id: Mapped[str | None] = mapped_column(
        ForeignKey("tasks.id", ondelete="SET NULL"), nullable=True, index=True
    )
    kind: Mapped[str] = mapped_column(String(80))
    message: Mapped[str] = mapped_column(Text)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), server_default=func.now()
    )


class ContextManifestRecord(Base):
    __tablename__ = "context_manifests"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    task_id: Mapped[str] = mapped_column(ForeignKey("tasks.id", ondelete="CASCADE"), index=True)
    optimizer_version: Mapped[str] = mapped_column(String(40))
    budget_tokens: Mapped[int] = mapped_column(Integer)
    estimated_tokens: Mapped[int] = mapped_column(Integer)
    selected: Mapped[list[dict]] = mapped_column(JSON, default=list)
    omitted: Mapped[list[dict]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), server_default=func.now()
    )


class VersionRecord(Base):
    __tablename__ = "versions"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    cycle: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(20))
    revision: Mapped[str | None] = mapped_column(String(64), nullable=True)
    message: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), server_default=func.now()
    )


class WorkflowRevisionRecord(Base):
    __tablename__ = "workflow_revisions"
    __table_args__ = (UniqueConstraint("run_id", "revision", name="uq_workflow_revision"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    revision: Mapped[int] = mapped_column(Integer)
    workflow_type: Mapped[str] = mapped_column(String(40))
    iteration: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(20), default="active")
    parent_revision: Mapped[int | None] = mapped_column(Integer, nullable=True)
    task_ids: Mapped[list[str]] = mapped_column(JSON, default=list)
    reason: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), server_default=func.now()
    )


class ToolCallRecord(Base):
    __tablename__ = "tool_calls"
    __table_args__ = (
        UniqueConstraint(
            "run_id",
            "task_id",
            "idempotency_key",
            name="uq_tool_call_idempotency",
        ),
    )
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    task_id: Mapped[str] = mapped_column(ForeignKey("tasks.id", ondelete="CASCADE"), index=True)
    tool_name: Mapped[str] = mapped_column(String(120))
    arguments_json: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(20))
    result_excerpt: Mapped[str] = mapped_column(Text)
    result_hash: Mapped[str] = mapped_column(String(64))
    side_effect: Mapped[bool] = mapped_column(Boolean, default=False)
    approval_state: Mapped[str] = mapped_column(String(20), default="not_required")
    idempotency_key: Mapped[str | None] = mapped_column(String(160), nullable=True, index=True)
    rollback_json: Mapped[dict] = mapped_column(JSON, default=dict)
    rollback_status: Mapped[str] = mapped_column(String(20), default="not_required")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), server_default=func.now()
    )


class ApprovalRecord(Base):
    __tablename__ = "approvals"
    __table_args__ = (
        UniqueConstraint("run_id", "workflow_revision", name="uq_workflow_approval"),
    )
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    workflow_revision: Mapped[int] = mapped_column(Integer)
    decision: Mapped[str] = mapped_column(String(20))
    comment: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), server_default=func.now()
    )


class RunIdempotencyRecord(Base):
    __tablename__ = "run_idempotency"
    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class TaskRecord(Base):
    __tablename__ = "tasks"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    objective: Mapped[str] = mapped_column(Text)
    dependencies: Mapped[list[str]] = mapped_column(JSON, default=list)
    model_profile: Mapped[str] = mapped_column(String(10))
    agent_role: Mapped[str] = mapped_column(String(40), default="general")
    model_override: Mapped[str | None] = mapped_column(String(160), nullable=True)
    cycle: Mapped[int] = mapped_column(Integer, default=1)
    workflow_revision: Mapped[int] = mapped_column(Integer, default=1)
    status: Mapped[str] = mapped_column(String(20), default="pending")
    output: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


class QueueItemRecord(Base):
    __tablename__ = "task_queue"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    task_id: Mapped[str] = mapped_column(
        ForeignKey("tasks.id", ondelete="CASCADE"), unique=True, index=True
    )
    status: Mapped[str] = mapped_column(String(20), default="queued", index=True)
    priority: Mapped[int] = mapped_column(Integer, default=0, index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    worker_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


def _durable_codes(column: str, values) -> CheckConstraint:
    allowed = ", ".join(f"'{value}'" for value in values)
    return CheckConstraint(f"{column} IN ({allowed})", name=f"ck_temporal_{column}")


class TemporalRunRecord(Base):
    """Immutable backend registration, bounded dispatch intent and one finalizer slot."""

    __tablename__ = "temporal_runs"
    __table_args__ = (
        _durable_codes("start_phase", StartPhase),
        _durable_codes("coordinator_state", CoordinatorState),
        _durable_codes("cleanup_phase", CleanupPhase),
        _durable_codes("diagnostic_code", DiagnosticCode),
        _durable_codes("uncertainty_code", DiagnosticCode),
        _durable_codes("finalizer_kind", (TargetKind.SNAPSHOT, TargetKind.ROLLBACK)),
        _durable_codes("finalizer_phase", FinalizerPhase),
        CheckConstraint(
            "(namespace_uuid IS NULL AND namespace_retention_seconds IS NULL "
            "AND first_start_at IS NULL AND start_proof_deadline IS NULL "
            "AND start_phase NOT IN ('possibly_sent', 'acknowledged')) OR "
            "(namespace_uuid IS NOT NULL "
            f"AND namespace_retention_seconds >= {MIN_NAMESPACE_RETENTION_SECONDS} "
            "AND namespace_retention_seconds IS NOT NULL "
            "AND first_start_at IS NOT NULL AND start_proof_deadline IS NOT NULL "
            "AND start_proof_deadline > first_start_at AND start_phase <> 'pending')",
            name="ck_temporal_start_proof",
        ),
        CheckConstraint(
            "(start_phase <> 'acknowledged' OR first_chain_uuid IS NOT NULL) "
            "AND (first_chain_uuid IS NULL OR namespace_uuid IS NOT NULL)",
            name="ck_temporal_first_chain",
        ),
        CheckConstraint(
            "first_start_at IS NULL OR "
            "strftime('%Y-%m-%d %H:%M:%f', start_proof_deadline) = "
            f"strftime('%Y-%m-%d %H:%M:%f', first_start_at, '+{START_PROOF_SECONDS} seconds')",
            name="ck_temporal_sqlite_proof_interval",
        ).ddl_if(dialect="sqlite"),
        CheckConstraint(
            "first_start_at IS NULL OR start_proof_deadline = "
            f"first_start_at + INTERVAL '{START_PROOF_SECONDS} seconds'",
            name="ck_temporal_postgresql_proof_interval",
        ).ddl_if(dialect="postgresql"),
        CheckConstraint(
            "desired_generation >= 0 AND delivered_generation BETWEEN 0 AND desired_generation "
            "AND observed_generation BETWEEN 0 AND desired_generation",
            name="ck_temporal_generations",
        ),
        CheckConstraint(
            f"relay_retries BETWEEN 0 AND {MAX_RELAY_RETRIES}", name="ck_temporal_retries"
        ),
        CheckConstraint(
            "(relay_token IS NULL AND relay_expires_at IS NULL) OR "
            "(relay_token IS NOT NULL AND relay_expires_at IS NOT NULL)",
            name="ck_temporal_relay_lease",
        ),
        CheckConstraint(
            "(finalizer_kind IS NULL AND finalizer_target_uuid IS NULL "
            "AND finalizer_revision IS NULL AND finalizer_phase IS NULL) OR "
            "(finalizer_kind IS NOT NULL AND finalizer_target_uuid IS NOT NULL "
            f"AND finalizer_revision BETWEEN 1 AND {MAX_REVISION} "
            "AND finalizer_revision IS NOT NULL AND finalizer_phase IS NOT NULL)",
            name="ck_temporal_finalizer_target",
        ),
        CheckConstraint(
            "finalizer_epoch >= 0 AND "
            "((finalizer_owner IS NULL AND finalizer_expires_at IS NULL) OR "
            "(finalizer_owner IS NOT NULL AND finalizer_expires_at IS NOT NULL "
            "AND finalizer_phase IS NOT NULL AND finalizer_epoch > 0))",
            name="ck_temporal_finalizer_lease",
        ),
    )

    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True)
    route_fingerprint: Mapped[str] = mapped_column(String(64))
    workflow_id: Mapped[str] = mapped_column(String(50), unique=True)
    start_phase: Mapped[str] = mapped_column(String(16), server_default=StartPhase.PENDING)
    namespace_uuid: Mapped[str | None] = mapped_column(String(36))
    namespace_retention_seconds: Mapped[int | None] = mapped_column(BigInteger)
    first_start_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    start_proof_deadline: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    first_chain_uuid: Mapped[str | None] = mapped_column(String(36), unique=True)
    desired_generation: Mapped[int] = mapped_column(BigInteger, server_default="0")
    delivered_generation: Mapped[int] = mapped_column(BigInteger, server_default="0")
    observed_generation: Mapped[int] = mapped_column(BigInteger, server_default="0")
    dispatch_due_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    reconcile_due_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    relay_token: Mapped[str | None] = mapped_column(String(36))
    relay_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    relay_retries: Mapped[int] = mapped_column(Integer, server_default="0")
    coordinator_state: Mapped[str] = mapped_column(
        String(16), server_default=CoordinatorState.UNKNOWN
    )
    cleanup_phase: Mapped[str] = mapped_column(String(16), server_default=CleanupPhase.NONE)
    diagnostic_code: Mapped[str | None] = mapped_column(String(40))
    diagnostic_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    uncertainty_code: Mapped[str | None] = mapped_column(String(40))
    uncertainty_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finalizer_kind: Mapped[str | None] = mapped_column(String(16))
    finalizer_target_uuid: Mapped[str | None] = mapped_column(String(36))
    finalizer_revision: Mapped[int | None] = mapped_column(Integer)
    finalizer_phase: Mapped[str | None] = mapped_column(String(16))
    finalizer_receipt_id: Mapped[str | None] = mapped_column(String(36))
    finalizer_owner: Mapped[str | None] = mapped_column(String(36))
    finalizer_epoch: Mapped[int] = mapped_column(BigInteger, server_default="0")
    finalizer_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class TemporalTaskAttemptRecord(Base):
    """One effect witness per logical queue item, independent of activity deliveries."""

    __tablename__ = "temporal_task_attempts"
    __table_args__ = (
        _durable_codes("effect_kind", EffectKind),
        _durable_codes("effect_phase", EffectPhase),
        CheckConstraint(
            "attempt_cap BETWEEN 1 AND 2 AND outer_attempt BETWEEN 0 AND attempt_cap "
            f"AND inner_step BETWEEN 0 AND {MAX_REVISION} "
            "AND (outer_attempt > 0 OR inner_step = 0)",
            name="ck_temporal_attempt_ordinals",
        ),
        CheckConstraint(
            "claim_epoch >= 0 AND ((owner IS NULL AND owner_expires_at IS NULL) OR "
            "(owner IS NOT NULL AND owner_expires_at IS NOT NULL AND claim_epoch > 0))",
            name="ck_temporal_task_lease",
        ),
    )

    queue_item_id: Mapped[str] = mapped_column(
        ForeignKey("task_queue.id", ondelete="CASCADE"), primary_key=True
    )
    claim_epoch: Mapped[int] = mapped_column(BigInteger, server_default="0")
    owner: Mapped[str | None] = mapped_column(String(36))
    owner_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    attempt_cap: Mapped[int] = mapped_column(Integer)
    outer_attempt: Mapped[int] = mapped_column(Integer, server_default="0")
    inner_step: Mapped[int] = mapped_column(Integer, server_default="0")
    effect_kind: Mapped[str | None] = mapped_column(String(16))
    effect_phase: Mapped[str] = mapped_column(String(16), server_default=EffectPhase.PRISTINE)
    uncheckpointed_work: Mapped[bool] = mapped_column(Boolean, server_default=false())


class TaskContractRecord(Base):
    __tablename__ = "task_contracts"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    task_id: Mapped[str] = mapped_column(
        ForeignKey("tasks.id", ondelete="CASCADE"), unique=True, index=True
    )
    expected_output: Mapped[str] = mapped_column(Text)
    acceptance_checks: Mapped[list[str]] = mapped_column(JSON, default=list)
    prompt_version: Mapped[str] = mapped_column(String(40), default="v1")


class TaskCapabilityRecord(Base):
    __tablename__ = "task_capabilities"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    task_id: Mapped[str] = mapped_column(
        ForeignKey("tasks.id", ondelete="CASCADE"), unique=True, index=True
    )
    permissions: Mapped[list[str]] = mapped_column(JSON, default=list)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ArtifactRecord(Base):
    __tablename__ = "artifacts"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    source_task_id: Mapped[str] = mapped_column(ForeignKey("tasks.id", ondelete="CASCADE"))
    cache_entry_id: Mapped[str | None] = mapped_column(
        ForeignKey("cache_entries.id", ondelete="SET NULL"), nullable=True, index=True
    )
    kind: Mapped[str] = mapped_column(String(40), default="agent_result")
    content: Mapped[str] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    provenance: Mapped[dict] = mapped_column(JSON, default=dict)
    validation_state: Mapped[str] = mapped_column(String(20), default="validated")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class EvaluationRecord(Base):
    __tablename__ = "evaluations"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    task_id: Mapped[str | None] = mapped_column(
        ForeignKey("tasks.id", ondelete="SET NULL"), nullable=True
    )
    evaluator: Mapped[str] = mapped_column(String(80))
    status: Mapped[str] = mapped_column(String(20))
    score: Mapped[float] = mapped_column(Float)
    rationale: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ProjectRecord(Base):
    __tablename__ = "projects"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    name: Mapped[str] = mapped_column(String(160))
    directory: Mapped[str] = mapped_column(Text, unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ChatRecord(Base):
    __tablename__ = "chats"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    project_id: Mapped[str] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    title: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class ChatMessageRecord(Base):
    __tablename__ = "chat_messages"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    chat_id: Mapped[str] = mapped_column(ForeignKey("chats.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String(20))
    content: Mapped[str] = mapped_column(Text)
    model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    context_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    attachments: Mapped[list[dict]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), server_default=func.now()
    )


class CacheEntryRecord(Base):
    __tablename__ = "cache_entries"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    source_task_id: Mapped[str] = mapped_column(ForeignKey("tasks.id", ondelete="CASCADE"))
    output: Mapped[str] = mapped_column(Text)
    state: Mapped[str] = mapped_column(String(20), default="unverified")


class ResponseCacheRecord(Base):
    """Cross-run, read-only response reuse.

    This is intentionally separate from ``CacheEntryRecord``. Cache entries are
    run-scoped handoff artifacts and must never become discoverable merely
    because a later task happens to have a similar prompt.
    """

    __tablename__ = "response_cache"
    __table_args__ = (UniqueConstraint("exact_key", name="uq_response_cache_exact_key"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    exact_key: Mapped[str] = mapped_column(String(64), index=True)
    prompt_hash: Mapped[str] = mapped_column(String(64), index=True)
    context_hash: Mapped[str] = mapped_column(String(64), index=True)
    expected_output_hash: Mapped[str] = mapped_column(String(64), index=True)
    objective: Mapped[str] = mapped_column(Text)
    model: Mapped[str] = mapped_column(String(160))
    profile: Mapped[str] = mapped_column(String(10))
    output: Mapped[str] = mapped_column(Text)
    source_run_id: Mapped[str] = mapped_column(String(36))
    source_task_id: Mapped[str] = mapped_column(String(36))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class CacheGrantRecord(Base):
    __tablename__ = "cache_grants"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    recipient: Mapped[str] = mapped_column(String(64))
    entry_ids: Mapped[list[str]] = mapped_column(JSON, default=list)
    purpose: Mapped[str] = mapped_column(String(120))


class UsageRecord(Base):
    __tablename__ = "usage_events"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    task_id: Mapped[str | None] = mapped_column(
        ForeignKey("tasks.id", ondelete="SET NULL"), nullable=True
    )
    model: Mapped[str] = mapped_column(String(100))
    profile: Mapped[str] = mapped_column(String(10))
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    source: Mapped[str] = mapped_column(String(24))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# Query-plan-validated additive indexes. Also explicitly installed for old tables
# by db._upgrade_query_indexes; create_all alone skips existing tables.
QUERY_INDEXES = (
    Index("ix_task_queue_status_priority_id", QueueItemRecord.status,
          QueueItemRecord.priority.desc(), QueueItemRecord.id),
    Index("ix_task_queue_status_lease_id", QueueItemRecord.status,
          QueueItemRecord.lease_expires_at, QueueItemRecord.id),
    Index("ix_tasks_status_profile", TaskRecord.status, TaskRecord.model_profile),
    Index("ix_tasks_run_status", TaskRecord.run_id, TaskRecord.status),
    Index("ix_usage_events_created_at", UsageRecord.created_at),
    Index("ix_chat_messages_chat_created_id", ChatMessageRecord.chat_id,
          ChatMessageRecord.created_at, ChatMessageRecord.id),
)

DURABLE_QUERY_INDEXES = (
    Index(
        "ix_temporal_runs_dispatch_due",
        TemporalRunRecord.route_fingerprint,
        TemporalRunRecord.dispatch_due_at,
        TemporalRunRecord.run_id,
        sqlite_where=TemporalRunRecord.dispatch_due_at.is_not(None),
        postgresql_where=TemporalRunRecord.dispatch_due_at.is_not(None),
    ),
    Index(
        "ix_temporal_runs_reconcile_due",
        TemporalRunRecord.route_fingerprint,
        TemporalRunRecord.reconcile_due_at,
        TemporalRunRecord.run_id,
        sqlite_where=TemporalRunRecord.reconcile_due_at.is_not(None),
        postgresql_where=TemporalRunRecord.reconcile_due_at.is_not(None),
    ),
)
