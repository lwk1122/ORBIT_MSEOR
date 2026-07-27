"""Single-problem OR/MSE runtime shared by the demo and frozen runners."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
from importlib import metadata as importlib_metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

from . import api, corpus, db
from .data_grounding import (
    build_data_context,
    clone_data_assets,
    coerce_data_file_inputs,
    data_catalog_for_prompt,
    ingest_data_files,
    link_data_assets_to_problem,
    parse_data_file,
)
from .minimax_client import (
    bind_minimax_generation_policy,
    last_generation_metadata,
)
from .independent_checker import check_indexed_ir_solution
from .minimax_transport import bind_minimax_event_sink, minimax_chat_completions_url
from .optimization import (
    assess_problem_capability,
    available_solver_backends,
    build_indexed_model_ir_prompt,
    create_solver_claim_candidate,
    extract_indexed_ir_candidate_tournament,
    independently_resolve_lp,
    parse_lp_artifact,
    review_pending_solver_claim_candidates,
    select_solver_backend,
    solve_optimization_artifact,
)
from .model_assurance import (
    build_requirement_ledger,
    create_model_revision,
    create_failure_experience_candidate,
    create_modeling_experience_candidate,
    evaluate_model_diff,
    evaluate_template_model_diff,
    finalize_model_revision,
    persist_acceptance_report,
    persist_independent_check,
    persist_model_diff,
    persist_requirement_ledger,
    reviewed_experience_context,
    run_lp_acceptance_tests,
    run_template_acceptance_tests,
)
from .problem_profile import profile_or_problem_text
from .repair_state import RepairController, RepairPolicy, list_repair_attempts
from .template_solvers import TemplateSolveResult, solve_with_template


ROOT = Path(__file__).resolve().parents[2]
MANIFEST_SCHEMA = "orbit.solve_manifest.v1"
RESULT_SCHEMA = "orbit.solve_result.v1"
TERMINAL_STATUSES = {
    "solved_verified",
    "solved_with_warnings",
    "needs_input",
    "unsupported",
    "provider_failed",
    "parse_failed",
    "compile_failed",
    "semantic_failed",
    "verification_failed",
    "solver_infeasible",
    "solver_unbounded",
    "solver_failed",
    "internal_error",
}


@dataclass(frozen=True)
class SolveRuntimeConfig:
    workflow_mode: str = "modeling_fast"
    model: str = "MiniMax-M2.7"
    temperature: float = 0.2
    structured_max_tokens: int = 16384
    continuation_max_tokens: int = 4096
    provider_max_retries: int = 1
    request_timeout_s: float = 420.0
    total_timeout_s: float = 600.0
    candidate_count: int = 1
    allow_repair: bool = True
    solver_backend: str = "auto"
    independent_resolve: bool = True
    max_solver_repairs: int = 0

    @classmethod
    def from_env(cls, workflow_mode: str = "modeling_fast") -> "SolveRuntimeConfig":
        reviewed = workflow_mode == "modeling_reviewed"
        return cls(
            workflow_mode=workflow_mode,
            model=os.getenv("MINIMAX_MODEL", "MiniMax-M2.7"),
            temperature=float(os.getenv("ORBIT_STRUCTURED_TEMPERATURE", "0.2")),
            structured_max_tokens=int(
                os.getenv("ORBIT_STRUCTURED_MAX_TOKENS", "16384")
            ),
            continuation_max_tokens=int(
                os.getenv("MINIMAX_FINAL_MAX_TOKENS", "4096")
            ),
            provider_max_retries=int(
                os.getenv("ORBIT_PROVIDER_MAX_RETRIES", "1")
            ),
            request_timeout_s=float(
                os.getenv("MINIMAX_REQUEST_TIMEOUT_S", "420")
            ),
            total_timeout_s=float(
                os.getenv("ORBIT_SOLVE_TIMEOUT_S", "900" if reviewed else "600")
            ),
            candidate_count=1,
            allow_repair=os.getenv(
                "ORBIT_STRUCTURED_REPAIR", "1" if reviewed else "0"
            )
            == "1",
            solver_backend=os.getenv("ORBIT_SOLVER_BACKEND", "auto"),
            independent_resolve=os.getenv("ORBIT_INDEPENDENT_RESOLVE", "1") == "1",
            max_solver_repairs=int(
                os.getenv("ORBIT_MAX_SOLVER_REPAIRS", "1" if reviewed else "0")
            ),
        )


@dataclass(frozen=True)
class PreparedSolve:
    topic_id: int
    subtopic_id: int
    solve_run_id: int
    problem_text: str
    context_text: str
    combined_text: str
    source_refs: tuple[str, ...]
    config: SolveRuntimeConfig
    template_result: TemplateSolveResult
    expected_endpoint: str
    data_asset_ids: tuple[int, ...] = ()
    data_catalog: tuple[dict[str, Any], ...] = ()
    data_context: dict[str, Any] | None = None
    lifecycle_action: str = "build"
    parent_topic_id: int | None = None
    revision_id: int | None = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return "unavailable"


def _python_tree_sha256(path: Path) -> str:
    entries = [
        {
            "path": source.relative_to(path).as_posix(),
            "sha256": _file_sha256(source),
        }
        for source in sorted(path.rglob("*.py"))
        if "__pycache__" not in source.parts
    ]
    return _sha256_text(_canonical_json(entries))


def _package_version(distribution: str) -> str:
    try:
        return importlib_metadata.version(distribution)
    except importlib_metadata.PackageNotFoundError:
        return "unavailable"


def _git_metadata() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
        )
        return {"git_commit": commit, "git_dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": "unavailable", "git_dirty": None}


def build_solve_manifest(
    *,
    problem_text: str,
    context_text: str,
    config: SolveRuntimeConfig,
    data_catalog: list[dict[str, Any]] | None = None,
    requirement_contract: list[dict[str, Any]] | None = None,
    lifecycle_action: str = "build",
    parent_topic_id: int | None = None,
) -> dict[str, Any]:
    combined_text = combine_problem_text(problem_text, context_text)
    base_prompt = build_indexed_model_ir_prompt(
        combined_text,
        data_catalog=data_catalog,
        requirement_contract=requirement_contract,
    )
    rendered_prompt = f"{base_prompt}\n\nGenerate candidate 1 independently."
    prompt_sentinel = "__ORBIT_SOURCE_TEXT_PLACEHOLDER__"
    prompt_contract = build_indexed_model_ir_prompt(
        prompt_sentinel,
        data_catalog=data_catalog,
        requirement_contract=requirement_contract,
    ).replace(
        prompt_sentinel, "{{SOURCE_TEXT}}"
    )
    system_prompt = (
        "You extract finite indexed LP/MILP model IR. Return strict JSON only."
    )
    payload = {
        "schema": MANIFEST_SCHEMA,
        "created_at": _utc_now(),
        **_git_metadata(),
        "input_sha256": _sha256_text(combined_text),
        "prompt": {
            "system": system_prompt,
            "contract": prompt_contract,
            "rendered_sha256": _sha256_text(rendered_prompt),
            "candidate_suffix": "Generate candidate 1 independently.",
        },
        "route": "template_priority_then_structured_ir",
        "lifecycle": {
            "action": lifecycle_action,
            "parent_topic_id": parent_topic_id,
        },
        "data": {
            "catalog": data_catalog or [],
            "asset_hashes": [
                {
                    "asset_ref": item.get("asset_ref"),
                    "name": item.get("name"),
                    "row_count": item.get("row_count"),
                    "schema_sha256": _sha256_text(_canonical_json(item.get("fields") or [])),
                }
                for item in data_catalog or []
            ],
        },
        "requirements": requirement_contract or [],
        "provider": "minimax",
        "actual_endpoint_expected": minimax_chat_completions_url(),
        "secret_source": "environment:MINIMAX_API_KEY",
        "config": asdict(config),
        "evaluation_policy": {
            "generation_has_gold_access": False,
            "scorer": "none_runtime",
        },
        "runtime": {
            "python": sys.version.split()[0],
            "scipy": _package_version("scipy"),
            "httpx": _package_version("httpx"),
            "problem_capability": assess_problem_capability(combined_text),
            "solver_capabilities": available_solver_backends(),
        },
        "components": {
            "orbit_source_tree_sha256": _python_tree_sha256(
                ROOT / "src" / "orbit_or"
            ),
            "template_solvers_sha256": _file_sha256(
                ROOT / "src" / "orbit_or" / "template_solvers.py"
            ),
            "optimization_sha256": _file_sha256(
                ROOT / "src" / "orbit_or" / "optimization.py"
            ),
            "transport_sha256": _file_sha256(
                ROOT / "src" / "orbit_or" / "minimax_transport.py"
            ),
        },
    }
    payload["manifest_sha256"] = _sha256_text(_canonical_json(payload))
    return payload


def combine_problem_text(problem_text: str, context_text: str = "") -> str:
    problem = str(problem_text or "").strip()
    context = str(context_text or "").strip()
    if not context:
        return problem
    return f"{problem}\n\nAdditional user-provided context:\n{context}"


def _short_summary(text: str) -> str:
    cleaned = " ".join(str(text or "").split())
    return cleaned[:117] + "..." if len(cleaned) > 120 else cleaned


def _api_key_configured() -> bool:
    value = os.getenv("MINIMAX_API_KEY", "").strip()
    return bool(value and value != "your_minimax_api_key_here")


class SolveRecorder:
    def __init__(self, prepared: PreparedSolve):
        self.prepared = prepared
        self.last_provider_metadata: dict[str, Any] = {}

    def record(
        self,
        *,
        event_type: str,
        stage: str,
        status: str,
        progress: int,
        message: str,
        metadata: dict[str, Any] | None = None,
        execution_mode: str | None = None,
    ) -> None:
        safe_metadata = metadata or {}
        api.update_solve_run(
            self.prepared.solve_run_id,
            status=status,
            stage=stage,
            progress_percent=progress,
            execution_mode=execution_mode,
        )
        api.insert_solve_event(
            solve_run_id=self.prepared.solve_run_id,
            topic_id=self.prepared.topic_id,
            event_type=event_type,
            stage=stage,
            status=status,
            progress_percent=progress,
            message=message,
            metadata_json=_canonical_json(safe_metadata),
        )

    def terminal(
        self,
        *,
        status: str,
        stage: str,
        reason: str,
        message: str,
        result: dict[str, Any] | None = None,
        execution_mode: str | None = None,
    ) -> None:
        if status not in TERMINAL_STATUSES:
            raise ValueError(f"Unknown terminal solve status: {status}")
        payload = result or {}
        api.update_solve_run(
            self.prepared.solve_run_id,
            status=status,
            stage=stage,
            progress_percent=100,
            execution_mode=execution_mode,
            terminal_reason=reason,
            result_json=_canonical_json(payload),
            completed=True,
        )
        api.insert_solve_event(
            solve_run_id=self.prepared.solve_run_id,
            topic_id=self.prepared.topic_id,
            event_type="terminal",
            stage=stage,
            status=status,
            progress_percent=100,
            message=message,
            metadata_json=_canonical_json({"reason": reason, "result": payload}),
        )

    def transport_event(self, event: dict[str, Any]) -> None:
        event_type = str(event.get("event_type") or "provider_event")
        mapping = {
            "request_started": ("provider_request", 25, "Provider request started."),
            "connected": ("provider_connected", 30, "Provider stream connected."),
            "reasoning": ("provider_reasoning", 38, "Provider is constructing the model."),
            "final_content": ("provider_final", 48, "Provider returned final content."),
            "provider_completed": ("provider_final", 50, "Provider segment completed."),
            "provider_incomplete": ("provider_final", 50, "Provider segment ended without final content."),
            "provider_failed": ("provider_request", 25, "Provider request failed before generation."),
        }
        stage, progress, message = mapping.get(
            event_type, ("provider_request", 25, "Provider state changed.")
        )
        metadata = dict(event.get("metadata") or {})
        if metadata:
            self.last_provider_metadata = metadata
        metadata["segment_kind"] = event.get("segment_kind")
        self.record(
            event_type=event_type,
            stage=stage,
            status="running",
            progress=progress,
            message=message,
            metadata=metadata,
            execution_mode="structured_artifact",
        )


def prepare_solve(
    problem_text: str,
    context_text: str = "",
    *,
    config: SolveRuntimeConfig | None = None,
    data_files: list[Any] | tuple[Any, ...] | None = None,
    lifecycle_action: str = "build",
    parent_topic_id: int | None = None,
) -> PreparedSolve:
    submitted_problem_text = str(problem_text or "").strip()
    context_text = str(context_text or "").strip()
    if not submitted_problem_text:
        raise ValueError("problem is required")
    runtime_config = config or SolveRuntimeConfig.from_env()
    if runtime_config.workflow_mode not in {"modeling_fast", "modeling_reviewed"}:
        raise ValueError("Invalid workflow mode")
    lifecycle_action = str(lifecycle_action or "build").strip().lower()
    if lifecycle_action not in {"build", "revise"}:
        raise ValueError("lifecycle_action must be build or revise")
    if lifecycle_action == "revise" and parent_topic_id is None:
        raise ValueError("revision requires parent_topic_id")

    # Parse every new attachment before creating a topic. A malformed file is
    # a request error and must not leave a queued or partially initialized run.
    normalized_data_files = coerce_data_file_inputs(data_files)
    for data_file in normalized_data_files:
        parse_data_file(data_file)

    db.init_db()
    effective_problem_text = submitted_problem_text
    if lifecycle_action == "revise":
        prior_review = api.get_mse_review_snapshot(int(parent_topic_id))
        prior_problems = prior_review.get("problems") or []
        if not prior_problems:
            raise ValueError(f"No prior optimization model found for topic {parent_topic_id}")
        prior_source = str(prior_problems[0].get("source_text") or "").strip()
        effective_problem_text = (
            f"Previously submitted problem and accepted context:\n{prior_source}\n\n"
            f"Revision request:\n{submitted_problem_text}"
        )
    combined = combine_problem_text(effective_problem_text, context_text)
    topic_config = {
        "domain_profile": "mse",
        "mse_workflow_mode": runtime_config.workflow_mode,
        "subtopic_candidate_count": "1",
        "max_replan_rounds": "0",
        "max_rounds": "1",
        "blog_language": "zh",
    }
    topic_id = api.create_topic(_short_summary(submitted_problem_text), combined, topic_config)
    subtopic_id = api.create_subtopic(
        topic_id, "Solve submitted OR/MSE problem", combined
    )
    document = corpus.ingest_text_document(
        topic_id=topic_id,
        title="Submitted OR/MSE problem",
        text=combined,
        doc_type="text",
        access_scope="topic",
        metadata={"source": "solve_runtime"},
    )
    chunks = api.get_corpus_chunks_for_document(int(document["document_id"]))
    assets = (
        ingest_data_files(topic_id, normalized_data_files)
        if normalized_data_files
        else clone_data_assets(int(parent_topic_id), topic_id)
        if lifecycle_action == "revise" and parent_topic_id is not None
        else []
    )
    document_refs = [f"D{chunk['id']}" for chunk in chunks[:8]]
    asset_refs = [f"A{asset['id']}" for asset in assets]
    source_refs = tuple([*document_refs, *asset_refs])
    data_catalog = data_catalog_for_prompt(topic_id)
    data_context = build_data_context(topic_id) if assets else {"assets": []}
    profile = profile_or_problem_text(problem_text=combined)
    hard_case = bool(
        assets
        or len(combined) >= 1200
        or profile.get("industrial_realism") == "high"
        or re.search(r"\b(?:nonlinear|quadratic|stochastic|robust|multi[- ]objective)\b", combined, re.IGNORECASE)
    )
    if runtime_config.workflow_mode == "modeling_reviewed" and hard_case:
        runtime_config = replace(
            runtime_config,
            candidate_count=max(
                runtime_config.candidate_count,
                min(4, int(os.getenv("ORBIT_HARD_CANDIDATES", "2"))),
            ),
        )
    template_result = (
        solve_with_template(combined)
        if not assets and lifecycle_action == "build"
        else TemplateSolveResult(False)
    )
    requirement_contract = build_requirement_ledger(combined)
    manifest = build_solve_manifest(
        problem_text=effective_problem_text,
        context_text=context_text,
        config=runtime_config,
        data_catalog=data_catalog,
        requirement_contract=requirement_contract,
        lifecycle_action=lifecycle_action,
        parent_topic_id=parent_topic_id,
    )
    execution_mode = (
        "deterministic_template" if template_result.matched else "structured_artifact"
    )
    solve_run_id = api.create_solve_run(
        topic_id=topic_id,
        subtopic_id=subtopic_id,
        input_hash=manifest["input_sha256"],
        manifest_json=_canonical_json(manifest),
        manifest_hash=manifest["manifest_sha256"],
        execution_mode=execution_mode,
    )
    revision_id = create_model_revision(
        topic_id=topic_id,
        request_text=submitted_problem_text,
        action=lifecycle_action,
        parent_topic_id=parent_topic_id,
        data_asset_ids=[int(asset["id"]) for asset in assets],
    )
    prepared = PreparedSolve(
        topic_id=topic_id,
        subtopic_id=subtopic_id,
        solve_run_id=solve_run_id,
        problem_text=submitted_problem_text,
        context_text=context_text,
        combined_text=combined,
        source_refs=source_refs,
        config=runtime_config,
        template_result=template_result,
        expected_endpoint=str(manifest["actual_endpoint_expected"]),
        data_asset_ids=tuple(int(asset["id"]) for asset in assets),
        data_catalog=tuple(data_catalog),
        data_context=data_context,
        lifecycle_action=lifecycle_action,
        parent_topic_id=parent_topic_id,
        revision_id=revision_id,
    )
    SolveRecorder(prepared).record(
        event_type="created",
        stage="understanding",
        status="running",
        progress=5,
        message="Problem, structured data schema, and run manifest frozen.",
        metadata={
            "manifest_sha256": manifest["manifest_sha256"],
            "data_asset_count": len(assets),
            "candidate_count": runtime_config.candidate_count,
            "lifecycle_action": lifecycle_action,
        },
        execution_mode=execution_mode,
    )
    return prepared


def _template_payload(result: TemplateSolveResult) -> dict[str, Any]:
    return {
        "matched": result.matched,
        "template_id": result.template_id,
        "status": result.status,
        "objective_value": result.objective_value,
        "variable_values": result.variable_values or {},
        "confidence": result.confidence,
        "notes": result.notes,
        "artifact": result.artifact or {},
    }


def _persist_template_result(prepared: PreparedSolve, recorder: SolveRecorder) -> dict[str, Any]:
    result = prepared.template_result
    recorder.record(
        event_type="template_matched",
        stage="template_solving",
        status="running",
        progress=55,
        message=f"Matched deterministic template {result.template_id}.",
        execution_mode="deterministic_template",
    )
    problem_id = api.insert_optimization_problem(
        topic_id=prepared.topic_id,
        subtopic_id=prepared.subtopic_id,
        title=_short_summary(prepared.problem_text),
        source_text=prepared.combined_text,
        problem_class="deterministic_template_or",
        domain_context=result.template_id,
        status="solved" if result.status == "optimal" else result.status,
        source_refs_json=_canonical_json(list(prepared.source_refs)),
        metadata_json=_canonical_json({"template_result": _template_payload(result)}),
        created_by="template_priority_runtime",
    )
    link_data_assets_to_problem(prepared.topic_id, problem_id)
    requirements = persist_requirement_ledger(
        problem_id=problem_id,
        topic_id=prepared.topic_id,
        source_text=prepared.combined_text,
        source_refs=prepared.source_refs,
    )
    component_ids = [
        api.insert_optimization_component(
            problem_id=problem_id,
            topic_id=prepared.topic_id,
            component_type="objective",
            natural_text=(
                f"Template {result.template_id} returned {result.status} with "
                f"objective {result.objective_value}."
            ),
            formal_text=(
                f"objective_value = {result.objective_value}"
                if result.objective_value is not None
                else None
            ),
            symbol="objective_value",
            source_refs_json=_canonical_json(list(prepared.source_refs)),
            review_status="reviewed",
            validation_notes="Deterministic template result.",
        )
    ]
    for name, value in (result.variable_values or {}).items():
        component_ids.append(
            api.insert_optimization_component(
                problem_id=problem_id,
                topic_id=prepared.topic_id,
                component_type="decision_variable",
                natural_text=f"{name} takes value {value}.",
                formal_text=f"{name} = {value}",
                symbol=str(name),
                source_refs_json=_canonical_json(list(prepared.source_refs)),
                review_status="reviewed",
                validation_notes="Deterministic template result.",
            )
        )
    artifact_content = json.dumps(
        _template_payload(result), ensure_ascii=False, indent=2, sort_keys=True
    )
    artifact_id = api.insert_optimization_artifact(
        problem_id=problem_id,
        topic_id=prepared.topic_id,
        artifact_type="deterministic_template_solution",
        model_language="template_json",
        content=artifact_content,
        parser_status="valid",
        parser_notes=_canonical_json(
            {"status": "valid", "validator": "template_priority_runtime"}
        ),
        linked_component_ids_json=_canonical_json(component_ids),
        generator_role="template_priority_runtime",
    )
    code_evidence_id = api.insert_code_evidence(
        prepared.topic_id,
        prepared.subtopic_id,
        hypothesis=f"Template {result.template_id} solves the submitted problem.",
        source_code="orbit_or.template_solvers.solve_with_template(problem_text)",
        stdout=artifact_content,
        stderr="",
        exit_code=0 if result.status == "optimal" else 1,
        execution_time_s=0.0,
        iterations=1,
        success=result.status == "optimal",
        requesting_role="template_priority_runtime",
        summary=f"{result.status}; objective={result.objective_value}",
    )
    solver_run_id = api.insert_solver_run(
        artifact_id=artifact_id,
        problem_id=problem_id,
        topic_id=prepared.topic_id,
        solver_backend=f"deterministic_template:{result.template_id}",
        status=result.status,
        objective_value=result.objective_value,
        variable_values_json=_canonical_json(result.variable_values or {}),
        stdout=artifact_content,
        stderr="",
        elapsed_time_s=0.0,
        code_evidence_id=code_evidence_id,
    )
    model_diff = evaluate_template_model_diff(
        requirements=requirements,
        template_id=result.template_id,
        confidence=result.confidence,
    )
    persist_model_diff(
        problem_id=problem_id,
        topic_id=prepared.topic_id,
        model_ir_id=None,
        report=model_diff,
    )
    acceptance = run_template_acceptance_tests(
        status=result.status,
        objective_value=result.objective_value,
        variable_values=result.variable_values or {},
        confidence=result.confidence,
    )
    persist_acceptance_report(
        problem_id=problem_id,
        topic_id=prepared.topic_id,
        artifact_id=artifact_id,
        solver_run_id=solver_run_id,
        report=acceptance,
    )
    persist_independent_check(
        problem_id=problem_id,
        topic_id=prepared.topic_id,
        artifact_id=artifact_id,
        solver_run_id=solver_run_id,
        checker_type="template_consistency",
        status="passed" if acceptance["status"] == "passed" else "failed",
        objective_value=result.objective_value,
        max_violation=0.0 if acceptance["status"] == "passed" else None,
        details=acceptance,
    )
    verification_passed = (
        result.status == "optimal"
        and acceptance["status"] == "passed"
        and model_diff["status"] == "valid"
    )
    if verification_passed:
        problem = api.get_optimization_problem(problem_id) or {"id": problem_id}
        solver_run = (api.get_solver_runs(problem_id) or [{"id": solver_run_id}])[0]
        create_solver_claim_candidate(
            topic_id=prepared.topic_id,
            subtopic_id=prepared.subtopic_id,
            problem=problem,
            artifact={
                "id": artifact_id,
                "parser_status": "valid",
                "model_language": "template_json",
            },
            solver_run=solver_run,
        )
        review_pending_solver_claim_candidates(prepared.topic_id)
    payload = {
        "schema": RESULT_SCHEMA,
        "problem_id": problem_id,
        "artifact_id": artifact_id,
        "solver_run_id": solver_run_id,
        "solver_status": result.status,
        "objective_value": result.objective_value,
        "variables": result.variable_values or {},
        "template_id": result.template_id,
        "model_diff": model_diff.get("summary") or {},
        "verification": {
            "acceptance": acceptance,
            "independent_solver": {
                "status": "not_applicable",
                "checker_type": "template_consistency",
            },
        },
    }
    terminal_status = (
        "solved_verified"
        if verification_passed
        else "verification_failed"
        if result.status == "optimal"
        else _solver_terminal_status(result.status)
    )
    conclusion = _deterministic_conclusion(payload)
    _close_topic(prepared, conclusion)
    recorder.terminal(
        status=terminal_status,
        stage="completed",
        reason=result.status,
        message=conclusion,
        result=payload,
        execution_mode="deterministic_template",
    )
    finalize_model_revision(
        topic_id=prepared.topic_id,
        problem_id=problem_id,
        model_ir_id=None,
        artifact_id=artifact_id,
        solver_run_id=solver_run_id,
        status=terminal_status,
        change_summary={
            "lifecycle_action": prepared.lifecycle_action,
            "template_id": result.template_id,
            "model_diff": model_diff.get("summary") or {},
        },
    )
    return payload


def _solver_terminal_status(status: str) -> str:
    normalized = str(status or "").lower()
    if "infeasible" in normalized:
        return "solver_infeasible"
    if "unbounded" in normalized:
        return "solver_unbounded"
    if "unsupported" in normalized:
        return "unsupported"
    return "solver_failed"


def _solver_outcome_rank(status: str) -> int:
    return {
        "optimal": 5,
        "solver_infeasible": 4,
        "solver_unbounded": 4,
        "unsupported_model_class": 2,
        "solver_unavailable": 1,
        "solver_failed": 0,
        "solver_parse_error": 0,
    }.get(str(status or "").lower(), 0)


def _deterministic_conclusion(result: dict[str, Any]) -> str:
    status = str(result.get("solver_status") or result.get("status") or "unknown")
    objective = result.get("objective_value")
    variables = result.get("variables") or {}
    if status == "optimal":
        variable_text = ", ".join(
            f"{name}={float(value):.6g}"
            if isinstance(value, (int, float))
            else f"{name}={value}"
            for name, value in sorted(variables.items())
        )
        objective_text = (
            f"{float(objective):.6g}"
            if isinstance(objective, (int, float))
            else str(objective)
        )
        return (
            f"Solver-backed result: status optimal; objective value {objective_text}"
            f"{'; variables: ' + variable_text if variable_text else ''}. "
            "The result is valid for the stored model artifact and deterministic "
            "source guardrails; independent re-solving should reproduce the status "
            "and objective. These checks do not by themselves establish full "
            "natural-language semantic fidelity."
        )
    return f"Solver completed with status {status}. No optimal decision vector is reported."


def _close_topic(prepared: PreparedSolve, conclusion: str) -> None:
    api.post_message(
        prepared.topic_id,
        prepared.subtopic_id,
        "solve_runtime",
        conclusion,
        msg_type="summary",
        round_number=1,
        turn_kind="deterministic_final_result",
    )
    api.close_subtopic(prepared.subtopic_id, conclusion)
    api.update_topic_conclusion(prepared.topic_id, conclusion)
    api.set_topic_status(prepared.topic_id, "Closed")


def _persist_failure(
    prepared: PreparedSolve,
    recorder: SolveRecorder,
    *,
    problem_id: int,
    status: str,
    reason: str,
    message: str,
    execution_mode: str = "structured_artifact",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    api.insert_model_diagnostic(
        problem_id=problem_id,
        topic_id=prepared.topic_id,
        diagnostic_type=reason,
        severity="error",
        message=message,
        source_refs_json=_canonical_json(list(prepared.source_refs)),
    )
    payload = {
        "schema": RESULT_SCHEMA,
        "problem_id": problem_id,
        "status": status,
        "reason": reason,
        "message": message,
    }
    if details:
        payload["details"] = details
    if status in {
        "parse_failed",
        "compile_failed",
        "semantic_failed",
        "verification_failed",
        "solver_infeasible",
        "solver_unbounded",
        "solver_failed",
    }:
        create_failure_experience_candidate(
            topic_id=prepared.topic_id,
            problem_text=prepared.combined_text,
            failure_type=reason,
            details={"status": status, **(details or {})},
            source_refs=prepared.source_refs,
        )
    finalize_model_revision(
        topic_id=prepared.topic_id,
        problem_id=problem_id,
        model_ir_id=(details or {}).get("model_ir_id"),
        artifact_id=(details or {}).get("artifact_id"),
        solver_run_id=(details or {}).get("solver_run_id"),
        status=status,
        change_summary={
            "lifecycle_action": prepared.lifecycle_action,
            "reason": reason,
        },
    )
    _close_topic(prepared, message)
    recorder.terminal(
        status=status,
        stage="completed",
        reason=reason,
        message=message,
        result=payload,
        execution_mode=execution_mode,
    )
    return payload


def _classify_model_failure(
    tournament: dict[str, Any], provider_metadata: dict[str, Any]
) -> tuple[str, str, str]:
    error_type = str(provider_metadata.get("error_type") or "")
    if error_type:
        return (
            "provider_failed",
            error_type,
            f"MiniMax provider generation failed: {error_type}.",
        )
    best = tournament.get("best") or {}
    indexed_ir = best.get("indexed_ir")
    if isinstance(indexed_ir, dict):
        ir_status = str(indexed_ir.get("status") or "").lower()
        issues = indexed_ir.get("issues") or []
        issue_text = " ".join(
            str(item.get("message") or item) if isinstance(item, dict) else str(item)
            for item in issues
        ).strip()
        if ir_status in {"insufficient_data", "incomplete"}:
            if re.search(r"nonlinear|non-linear|unsupported", issue_text, re.IGNORECASE):
                return "unsupported", "unsupported_problem_class", issue_text or "The current LP/MILP runtime does not support this model class."
            return "needs_input", "missing_model_data", issue_text or "The problem statement lacks data required to construct a complete model."
        return "compile_failed", "indexed_ir_compile_failed", issue_text or "Structured model IR could not be compiled into a valid LP/MILP artifact."
    return (
        "parse_failed",
        "structured_output_parse_failed",
        "MiniMax returned final content, but it was not valid orbit_indexed_model_ir.v1 JSON.",
    )


async def execute_prepared_solve(prepared: PreparedSolve) -> dict[str, Any]:
    recorder = SolveRecorder(prepared)
    if prepared.template_result.matched:
        return _persist_template_result(prepared, recorder)

    problem_id = api.insert_optimization_problem(
        topic_id=prepared.topic_id,
        subtopic_id=prepared.subtopic_id,
        title=_short_summary(prepared.problem_text),
        source_text=prepared.combined_text,
        problem_class="management_science_optimization",
        status="modeling",
        source_refs_json=_canonical_json(list(prepared.source_refs)),
        metadata_json=_canonical_json(
            {"runtime": MANIFEST_SCHEMA, "structured_schema": "orbit_indexed_model_ir.v1"}
        ),
        created_by="solve_runtime",
    )
    link_data_assets_to_problem(prepared.topic_id, problem_id)
    requirements = persist_requirement_ledger(
        problem_id=problem_id,
        topic_id=prepared.topic_id,
        source_text=prepared.combined_text,
        source_refs=prepared.source_refs,
    )
    capability = assess_problem_capability(prepared.combined_text)
    if capability.get("model_class") != "linear_or_mixed_integer":
        return _persist_failure(
            prepared,
            recorder,
            problem_id=problem_id,
            status="unsupported",
            reason="natural_language_capability_route_unavailable",
            message=(
                f"Detected model class {capability.get('model_class')}. "
                f"{capability.get('reason')} The single-problem natural-language "
                "generator currently emits LP/MILP IR only, so ORBIT will not "
                "silently linearize or approximate this request. A validated "
                "cp_sat_json, routing_json, or quadratic_ir artifact may be "
                "submitted through the solver API when its backend is available."
            ),
            details={"capability": capability},
        )
    if not _api_key_configured():
        return _persist_failure(
            prepared,
            recorder,
            problem_id=problem_id,
            status="provider_failed",
            reason="provider_api_key_missing",
            message=(
                "The deterministic template route did not match, and the MiniMax "
                "API key is not configured. This is an infrastructure failure, not "
                "a request for additional model data."
            ),
        )

    recorder.record(
        event_type="structured_model_started",
        stage="model_generation",
        status="running",
        progress=20,
        message="Generating compact structured model IR.",
        execution_mode="structured_artifact",
    )
    try:
        with bind_minimax_event_sink(recorder.transport_event):
            with bind_minimax_generation_policy(
                request_timeout_s=prepared.config.request_timeout_s,
                continuation=True,
                continuation_max_tokens=prepared.config.continuation_max_tokens,
                expected_endpoint=prepared.expected_endpoint,
            ):
                tournament = await asyncio.wait_for(
                    extract_indexed_ir_candidate_tournament(
                        topic_id=prepared.topic_id,
                        problem_id=problem_id,
                        source_text=prepared.combined_text,
                        model=prepared.config.model,
                        temperature=prepared.config.temperature,
                        candidate_count=prepared.config.candidate_count,
                        max_tokens=prepared.config.structured_max_tokens,
                        allow_repair=prepared.config.allow_repair,
                        repair_invalid_json=False,
                        provider_max_retries=prepared.config.provider_max_retries,
                        generator_role="canonical_structured_runtime",
                        data_catalog=list(prepared.data_catalog),
                        data_context=prepared.data_context,
                        requirement_contract=build_requirement_ledger(
                            prepared.combined_text
                        ),
                        experience_context=reviewed_experience_context(
                            prepared.combined_text
                        ),
                        repair_budgets={
                            "schema": 1 if prepared.config.allow_repair else 0,
                            "binding": 1 if prepared.config.allow_repair else 0,
                            "semantic": 1 if prepared.config.allow_repair else 0,
                            "iis": 0,
                            "runtime": 0,
                        },
                    ),
                    timeout=prepared.config.total_timeout_s,
                )
    except TimeoutError:
        return _persist_failure(
            prepared,
            recorder,
            problem_id=problem_id,
            status="provider_failed",
            reason="solve_timeout",
            message=(
                f"The structured generation exceeded the {prepared.config.total_timeout_s:.0f}-second "
                "application deadline and was closed deterministically."
            ),
        )
    except Exception as exc:
        provider_error = str(recorder.last_provider_metadata.get("error_type") or "")
        if provider_error:
            return _persist_failure(
                prepared,
                recorder,
                problem_id=problem_id,
                status="provider_failed",
                reason=provider_error,
                message=f"MiniMax provider generation failed: {provider_error}.",
            )
        return _persist_failure(
            prepared,
            recorder,
            problem_id=problem_id,
            status="internal_error",
            reason="runtime_exception",
            message=f"Structured solve runtime failed: {type(exc).__name__}: {exc}",
        )

    provider_metadata = recorder.last_provider_metadata or dict(
        last_generation_metadata.get() or {}
    )
    best_candidate = tournament.get("best") or {}
    indexed_ir = best_candidate.get("indexed_ir")
    raw_text = str(best_candidate.get("raw_text") or "")
    parsed_output = isinstance(indexed_ir, dict)
    recorder.record(
        event_type=(
            "structured_output_parsed"
            if parsed_output
            else "structured_output_parse_failed"
        ),
        stage="model_parsing",
        status="running",
        progress=58,
        message=(
            "Provider output parsed as orbit_indexed_model_ir.v1."
            if parsed_output
            else "Provider final content did not parse as orbit_indexed_model_ir.v1."
        ),
        metadata={
            "parsed": parsed_output,
            "schema": indexed_ir.get("schema") if parsed_output else None,
            "ir_status": indexed_ir.get("status") if parsed_output else None,
            "response_text_sha256": _sha256_text(raw_text) if raw_text else None,
            "response_text_chars": len(raw_text),
            "repair_attempt": bool(best_candidate.get("repair_attempt")),
        },
        execution_mode="structured_artifact",
    )
    artifact_id = tournament.get("artifact_id")
    if not artifact_id:
        status, reason, message = _classify_model_failure(tournament, provider_metadata)
        return _persist_failure(
            prepared,
            recorder,
            problem_id=problem_id,
            status=status,
            reason=reason,
            message=message,
        )

    artifacts = api.get_optimization_artifacts(problem_id)
    artifact = next(
        (item for item in artifacts if int(item.get("id") or 0) == int(artifact_id)),
        None,
    )
    if not artifact:
        return _persist_failure(
            prepared,
            recorder,
            problem_id=problem_id,
            status="compile_failed",
            reason="artifact_not_persisted",
            message="Structured model compiled, but the artifact record was not persisted.",
        )
    try:
        artifact_notes = json.loads(str(artifact.get("parser_notes") or "{}"))
    except json.JSONDecodeError:
        artifact_notes = {}
    recorder.record(
        event_type="artifact_compiled",
        stage="semantic_validation",
        status="running",
        progress=64,
        message="Structured model IR compiled into a deterministic LP/MILP artifact.",
        metadata={
            "artifact_id": artifact_id,
            "parser_status": artifact.get("parser_status"),
            "syntax_status": (artifact_notes.get("syntax_validation") or {}).get(
                "status"
            ),
        },
        execution_mode="structured_artifact",
    )
    if artifact.get("parser_status") != "valid":
        parser_notes = artifact_notes
        semantic_failure = any(
            (parser_notes.get(key) or {}).get("status") == "invalid"
            for key in ("component_semantics", "source_semantics")
        )
        return _persist_failure(
            prepared,
            recorder,
            problem_id=problem_id,
            status="semantic_failed" if semantic_failure else "compile_failed",
            reason="semantic_validation_failed" if semantic_failure else "artifact_validation_failed",
            message=(
                "The generated model artifact failed source/component semantic checks."
                if semantic_failure
                else "The generated model artifact failed LP/MILP validation."
            ),
        )

    binding_report = best_candidate.get("binding_report") or {
        "status": "valid",
        "records": [],
        "issues": [],
        "bound_names": [],
    }
    model_diff = evaluate_model_diff(
        indexed_ir=(
            best_candidate.get("materialized_ir")
            or best_candidate.get("indexed_ir")
            or {}
        ),
        requirements=requirements,
        binding_report=binding_report,
    )
    persist_model_diff(
        problem_id=problem_id,
        topic_id=prepared.topic_id,
        model_ir_id=tournament.get("model_ir_id"),
        report=model_diff,
    )
    recorder.record(
        event_type="model_contract_checked",
        stage="semantic_validation",
        status="running",
        progress=68,
        message=(
            "Model contract and data bindings passed deterministic comparison."
            if model_diff["status"] == "valid"
            else "Model contract comparison found blocking semantic differences."
        ),
        metadata={
            "model_diff": model_diff.get("summary") or {},
            "binding_status": binding_report.get("status"),
        },
    )
    if model_diff["status"] != "valid":
        return _persist_failure(
            prepared,
            recorder,
            problem_id=problem_id,
            status="semantic_failed",
            reason="model_contract_failed",
            message="The generated model conflicts with one or more high-confidence source requirements.",
            details={"model_diff": model_diff, "binding": binding_report},
        )

    recorder.record(
        event_type="artifact_validated",
        stage="semantic_validation",
        status="running",
        progress=68,
        message="Structured model compiled and passed deterministic semantic checks.",
        metadata={"artifact_id": artifact_id},
    )
    try:
        parsed = parse_lp_artifact(str(artifact.get("content") or ""))
        solver_backend = select_solver_backend(
            parsed,
            preferred=prepared.config.solver_backend,
        )
        recorder.record(
            event_type="solver_started",
            stage="solver_execution",
            status="running",
            progress=78,
            message=f"Executing {solver_backend}.",
            metadata={"artifact_id": artifact_id, "solver_backend": solver_backend},
        )
        solver = solve_optimization_artifact(
            topic_id=prepared.topic_id,
            problem_id=problem_id,
            artifact_id=int(artifact_id),
            content=str(artifact.get("content") or ""),
            model_language="lp",
            solver_backend=solver_backend,
        )
    except Exception as exc:
        return _persist_failure(
            prepared,
            recorder,
            problem_id=problem_id,
            status="solver_failed",
            reason="solver_dispatch_error",
            message=f"Solver dispatch failed: {type(exc).__name__}: {exc}",
        )

    repair_controller = RepairController(
        problem_id=problem_id,
        topic_id=prepared.topic_id,
        policy=RepairPolicy(
            {
                "schema": 0,
                "binding": 0,
                "semantic": 0,
                "iis": 1,
                "runtime": max(
                    prepared.config.max_solver_repairs,
                    1 if prepared.config.solver_backend == "auto" else 0,
                ),
            }
        ),
    )
    solver_status = str(solver.get("status") or "solver_failed")
    if solver_status in {"solver_failed", "solver_parse_error", "solver_unavailable"}:
        attempt_id = repair_controller.begin(
            "runtime",
            {
                "backend": solver_backend,
                "status": solver_status,
                "stderr": solver.get("stderr") or "",
            },
            input_artifact_id=int(artifact_id),
        )
        if attempt_id is not None:
            try:
                fallback_backend = select_solver_backend(
                    parsed,
                    exclude={solver_backend},
                )
                retry = solve_optimization_artifact(
                    topic_id=prepared.topic_id,
                    problem_id=problem_id,
                    artifact_id=int(artifact_id),
                    content=str(artifact.get("content") or ""),
                    model_language="lp",
                    solver_backend=fallback_backend,
                )
            except Exception as exc:
                repair_controller.complete(
                    attempt_id,
                    status="stopped",
                    evidence={"error": f"{type(exc).__name__}: {exc}"},
                )
            else:
                retry_status = str(retry.get("status") or "solver_failed")
                improved = _solver_outcome_rank(retry_status) > _solver_outcome_rank(
                    solver_status
                )
                repair_controller.complete(
                    attempt_id,
                    status="resolved" if improved else "stopped",
                    evidence={
                        "backend": fallback_backend,
                        "status": retry_status,
                        "stderr": retry.get("stderr") or "",
                    },
                    output_artifact_id=int(artifact_id),
                )
                if improved:
                    if solver.get("diagnostic_id"):
                        api.update_model_diagnostic_status(
                            int(solver["diagnostic_id"]),
                            status="resolved",
                            resolution=f"Resolved by bounded fallback to {fallback_backend}.",
                        )
                    solver = retry
                    solver_backend = fallback_backend
                    solver_status = retry_status
                    recorder.record(
                        event_type="runtime_repair_completed",
                        stage="solver_execution",
                        status="running",
                        progress=84,
                        message=f"Primary backend failed; bounded fallback {fallback_backend} completed.",
                        metadata={"solver_status": retry_status},
                    )
    if solver_status == "solver_infeasible" and solver.get("diagnostic_details"):
        attempt_id = repair_controller.begin(
            "iis",
            solver["diagnostic_details"],
            input_artifact_id=int(artifact_id),
        )
        if attempt_id is not None:
            repair_controller.complete(
                attempt_id,
                status="diagnosed_no_mutation",
                evidence=solver["diagnostic_details"],
            )
    payload = {
        "schema": RESULT_SCHEMA,
        "problem_id": problem_id,
        "model_ir_id": tournament.get("model_ir_id"),
        "artifact_id": int(artifact_id),
        "solver_run_id": solver.get("solver_run_id"),
        "solver_status": solver_status,
        "objective_value": solver.get("objective_value"),
        "variables": solver.get("variable_values") or {},
        "binding": {
            "status": binding_report.get("status"),
            "bound_names": binding_report.get("bound_names") or [],
            "asset_count": binding_report.get("asset_count", len(prepared.data_asset_ids)),
        },
        "model_diff": model_diff.get("summary") or {},
        "repairs": list_repair_attempts(problem_id),
    }
    terminal_status = _solver_terminal_status(solver_status)
    if solver_status == "optimal":
        acceptance = run_lp_acceptance_tests(
            parsed=parsed,
            objective_value=solver.get("objective_value"),
            variable_values=solver.get("variable_values") or {},
            model_diff=model_diff,
            binding_report=binding_report,
        )
        persist_acceptance_report(
            problem_id=problem_id,
            topic_id=prepared.topic_id,
            artifact_id=int(artifact_id),
            solver_run_id=solver.get("solver_run_id"),
            report=acceptance,
        )
        arithmetic_status = "passed" if acceptance["status"] == "passed" else "failed"
        persist_independent_check(
            problem_id=problem_id,
            topic_id=prepared.topic_id,
            artifact_id=int(artifact_id),
            solver_run_id=solver.get("solver_run_id"),
            checker_type="artifact_arithmetic",
            status=arithmetic_status,
            objective_value=solver.get("objective_value"),
            max_violation=(acceptance.get("summary") or {}).get(
                "max_constraint_violation"
            ),
            details=acceptance,
        )
        indexed_checker = check_indexed_ir_solution(
            best_candidate.get("materialized_ir")
            or best_candidate.get("indexed_ir")
            or {},
            variable_values=solver.get("variable_values") or {},
            objective_value=solver.get("objective_value"),
        )
        persist_independent_check(
            problem_id=problem_id,
            topic_id=prepared.topic_id,
            artifact_id=int(artifact_id),
            solver_run_id=solver.get("solver_run_id"),
            checker_type="indexed_ir_simulator",
            status=str(indexed_checker.get("status") or "failed"),
            objective_value=indexed_checker.get("objective_value"),
            max_violation=indexed_checker.get("max_violation"),
            details=indexed_checker,
        )
        independent_solver = {
            "status": "skipped",
            "checker_type": "independent_solver",
            "message": "Independent re-solve disabled by configuration.",
        }
        if prepared.config.independent_resolve:
            independent_solver = independently_resolve_lp(
                str(artifact.get("content") or ""),
                primary_backend=solver_backend,
                expected_status=solver_status,
                expected_objective=solver.get("objective_value"),
            )
        persist_independent_check(
            problem_id=problem_id,
            topic_id=prepared.topic_id,
            artifact_id=int(artifact_id),
            solver_run_id=solver.get("solver_run_id"),
            checker_type=str(independent_solver.get("checker_type") or "independent_solver"),
            status=str(independent_solver.get("status") or "unknown"),
            objective_value=independent_solver.get("observed_objective"),
            max_violation=None,
            details=independent_solver,
        )
        payload["verification"] = {
            "acceptance": acceptance,
            "indexed_ir_checker": indexed_checker,
            "independent_solver": independent_solver,
        }
        recorder.record(
            event_type="acceptance_checked",
            stage="solver_execution",
            status="running",
            progress=90,
            message=(
                "Acceptance tests and the direct indexed-IR checker passed."
                if acceptance["status"] == "passed"
                and indexed_checker.get("status") == "passed"
                else "The returned decision vector failed deterministic acceptance tests."
            ),
            metadata={
                "acceptance": acceptance.get("summary") or {},
                "indexed_ir_checker": indexed_checker,
                "independent_solver": independent_solver,
            },
        )
        if (
            acceptance["status"] != "passed"
            or indexed_checker.get("status") != "passed"
            or independent_solver.get("status") == "failed"
        ):
            return _persist_failure(
                prepared,
                recorder,
                problem_id=problem_id,
                status="verification_failed",
                reason="acceptance_or_independent_check_failed",
                message="The solver result did not pass all deterministic acceptance checks.",
                details=payload,
            )
        problem = api.get_optimization_problem(problem_id) or {"id": problem_id}
        run = (api.get_solver_runs(problem_id) or [{}])[0]
        create_solver_claim_candidate(
            topic_id=prepared.topic_id,
            subtopic_id=prepared.subtopic_id,
            problem=problem,
            artifact=artifact,
            solver_run=run,
        )
        review_pending_solver_claim_candidates(prepared.topic_id)
        api.insert_model_diagnostic(
            problem_id=problem_id,
            topic_id=prepared.topic_id,
            artifact_id=int(artifact_id),
            solver_run_id=solver.get("solver_run_id"),
            diagnostic_type="independent_semantic_audit_pending",
            severity="warning",
            message=(
                "The provider-generated model passed deterministic source guardrails "
                "and solver checks, but has not received independent natural-language "
                "semantic review."
            ),
            source_refs_json=_canonical_json(list(prepared.source_refs)),
        )
        if independent_solver.get("status") == "skipped":
            api.insert_model_diagnostic(
                problem_id=problem_id,
                topic_id=prepared.topic_id,
                artifact_id=int(artifact_id),
                solver_run_id=solver.get("solver_run_id"),
                diagnostic_type="independent_solver_unavailable",
                severity="warning",
                message=str(independent_solver.get("message") or "No independent solver backend is installed."),
                source_refs_json=_canonical_json(list(prepared.source_refs)),
                details_json=_canonical_json(independent_solver),
            )
        create_modeling_experience_candidate(
            topic_id=prepared.topic_id,
            problem_text=prepared.combined_text,
            indexed_ir=(best_candidate.get("indexed_ir") or {}),
            validation_summary={
                "acceptance": acceptance.get("summary") or {},
                "indexed_ir_checker": indexed_checker,
                "independent_solver": independent_solver,
            },
            source_refs=prepared.source_refs,
        )
        open_diagnostics = api.get_model_diagnostics(problem_id, status="open")
        warnings = [item for item in open_diagnostics if item.get("severity") == "warning"]
        terminal_status = "solved_with_warnings" if warnings else "solved_verified"
    conclusion = _deterministic_conclusion(payload)
    _close_topic(prepared, conclusion)
    recorder.terminal(
        status=terminal_status,
        stage="completed",
        reason=solver_status,
        message=conclusion,
        result=payload,
        execution_mode="structured_artifact",
    )
    finalize_model_revision(
        topic_id=prepared.topic_id,
        problem_id=problem_id,
        model_ir_id=tournament.get("model_ir_id"),
        artifact_id=int(artifact_id),
        solver_run_id=solver.get("solver_run_id"),
        status=terminal_status,
        change_summary={
            "lifecycle_action": prepared.lifecycle_action,
            "model_diff": model_diff.get("summary") or {},
        },
    )
    return payload


async def solve_problem_once(
    problem_text: str,
    context_text: str = "",
    *,
    config: SolveRuntimeConfig | None = None,
    data_files: list[Any] | tuple[Any, ...] | None = None,
    lifecycle_action: str = "build",
    parent_topic_id: int | None = None,
) -> PreparedSolve:
    prepared = prepare_solve(
        problem_text,
        context_text,
        config=config,
        data_files=data_files,
        lifecycle_action=lifecycle_action,
        parent_topic_id=parent_topic_id,
    )
    try:
        await execute_prepared_solve(prepared)
    except asyncio.CancelledError as exc:
        terminalize_unexpected_failure(prepared, exc)
        raise
    except Exception as exc:
        terminalize_unexpected_failure(prepared, exc)
    return prepared


def terminalize_unexpected_failure(
    prepared: PreparedSolve, exc: BaseException
) -> dict[str, Any]:
    """Close a run after an exception escaped the normal stage handlers."""
    existing = api.get_solve_run_for_topic(prepared.topic_id) or {}
    if str(existing.get("status") or "") in TERMINAL_STATUSES:
        try:
            return json.loads(str(existing.get("result_json") or "{}"))
        except json.JSONDecodeError:
            return {"status": existing.get("status")}

    message = f"Solve runtime stopped unexpectedly: {type(exc).__name__}: {exc}"
    payload = {
        "schema": RESULT_SCHEMA,
        "status": "internal_error",
        "reason": "unhandled_runtime_exception",
        "message": message,
    }
    try:
        review = api.get_mse_review_snapshot(prepared.topic_id)
        problems = review.get("problems") or []
        if problems:
            api.insert_model_diagnostic(
                problem_id=int(problems[0]["id"]),
                topic_id=prepared.topic_id,
                diagnostic_type="unhandled_runtime_exception",
                severity="error",
                message=message,
                source_refs_json=_canonical_json(list(prepared.source_refs)),
            )
    except Exception:
        pass

    SolveRecorder(prepared).terminal(
        status="internal_error",
        stage="completed",
        reason="unhandled_runtime_exception",
        message=message,
        result=payload,
    )
    try:
        _close_topic(prepared, message)
    except Exception:
        pass
    return payload
