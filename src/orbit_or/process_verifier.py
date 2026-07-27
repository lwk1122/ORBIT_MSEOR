"""Audited process-verifier dataset export and a small offline verifier."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

from .data_grounding import get_grounding_snapshot
from .db import get_db
from .model_assurance import get_assurance_snapshot
from .repair_state import list_repair_attempts


EXAMPLE_SCHEMA = "orbit.process_verifier_example.v1"
DATASET_SCHEMA = "orbit.process_verifier_dataset.v1"
FEATURE_NAMES = (
    "requirement_count",
    "model_diff_coverage",
    "model_diff_errors",
    "model_diff_warnings",
    "binding_count",
    "derived_parameter_count",
    "acceptance_total",
    "acceptance_pass_rate",
    "independent_check_count",
    "independent_failure_count",
    "diagnostic_error_count",
    "diagnostic_warning_count",
    "repair_count",
    "solver_optimal",
    "objective_finite",
)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str)


def _sha(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _safe_json(raw: Any, fallback: Any) -> Any:
    try:
        return json.loads(str(raw or ""))
    except (json.JSONDecodeError, TypeError):
        return fallback


def _run_rows(topic_ids: Iterable[int] | None = None) -> list[dict[str, Any]]:
    ids = sorted({int(value) for value in topic_ids or []})
    where = ""
    params: list[Any] = []
    if ids:
        placeholders = ",".join("?" for _ in ids)
        where = f"WHERE SolveRun.topic_id IN ({placeholders})"
        params.extend(ids)
    with get_db() as conn:
        rows = conn.execute(
            f"""
            SELECT SolveRun.*,
                   (SELECT id FROM OptimizationProblem problem
                    WHERE problem.topic_id = SolveRun.topic_id
                    ORDER BY id DESC LIMIT 1) AS problem_id
            FROM SolveRun
            {where}
            ORDER BY SolveRun.id ASC
            """,
            params,
        ).fetchall()
    return [dict(row) for row in rows if row["problem_id"] is not None]


def build_verifier_examples(
    *,
    topic_ids: Iterable[int] | None = None,
    human_labels: dict[int, dict[str, Any]] | None = None,
    task: str = "process",
) -> list[dict[str, Any]]:
    """Build row-level examples without exporting private source text or data rows."""
    if task not in {"process", "binding"}:
        raise ValueError("task must be process or binding")
    labels = human_labels or {}
    examples: list[dict[str, Any]] = []
    for run in _run_rows(topic_ids):
        topic_id = int(run["topic_id"])
        problem_id = int(run["problem_id"])
        assurance = get_assurance_snapshot(problem_id)
        grounding = get_grounding_snapshot(topic_id, problem_id)
        repairs = list_repair_attempts(problem_id)
        with get_db() as conn:
            solver = conn.execute(
                "SELECT * FROM SolverRun WHERE problem_id = ? ORDER BY id DESC LIMIT 1",
                (problem_id,),
            ).fetchone()
            diagnostics = conn.execute(
                "SELECT severity, status, diagnostic_type FROM ModelDiagnostic WHERE problem_id = ?",
                (problem_id,),
            ).fetchall()
            artifact = conn.execute(
                "SELECT model_language, content, parser_status FROM OptimizationArtifact WHERE problem_id = ? ORDER BY id DESC LIMIT 1",
                (problem_id,),
            ).fetchone()
        acceptance = assurance.get("acceptance_summary") or {}
        model_diff = assurance.get("model_diff_summary") or {}
        independent = assurance.get("independent_checks") or []
        acceptance_total = int(acceptance.get("total") or 0)
        acceptance_passed = int(acceptance.get("passed") or 0)
        solver_status = str(solver["status"] if solver else "")
        objective = solver["objective_value"] if solver else None
        features = {
            "requirement_count": float(len(assurance.get("requirements") or [])),
            "model_diff_coverage": float(
                (model_diff.get("matched") or 0) / max(1, model_diff.get("total") or 0)
            ),
            "model_diff_errors": float(model_diff.get("errors") or 0),
            "model_diff_warnings": float(model_diff.get("warnings") or 0),
            "binding_count": float(len(grounding.get("bindings") or [])),
            "derived_parameter_count": float(len(grounding.get("derived_parameters") or [])),
            "acceptance_total": float(acceptance_total),
            "acceptance_pass_rate": float(acceptance_passed / max(1, acceptance_total)),
            "independent_check_count": float(len(independent)),
            "independent_failure_count": float(
                sum(1 for row in independent if row.get("status") == "failed")
            ),
            "diagnostic_error_count": float(
                sum(1 for row in diagnostics if row["severity"] == "error" and row["status"] == "open")
            ),
            "diagnostic_warning_count": float(
                sum(1 for row in diagnostics if row["severity"] == "warning" and row["status"] == "open")
            ),
            "repair_count": float(len(repairs)),
            "solver_optimal": 1.0 if solver_status == "optimal" else 0.0,
            "objective_finite": 1.0
            if isinstance(objective, (int, float)) and math.isfinite(float(objective))
            else 0.0,
        }
        deterministic_label = int(
            str(run.get("status") or "") in {"solved_verified", "solved_with_warnings"}
            and int(model_diff.get("errors") or 0) == 0
            and int(acceptance.get("failed") or 0) == 0
            and not any(row.get("status") == "failed" for row in independent)
        )
        human = labels.get(topic_id) or {}
        label = int(bool(human.get("label"))) if "label" in human else deterministic_label
        label_source = str(human.get("source") or "deterministic_acceptance")
        binding_shapes = [
            {
                "parameter_name": row.get("parameter_name"),
                "binding_type": row.get("binding_type"),
                "key_fields": _safe_json(row.get("key_fields_json"), []),
                "value_field": row.get("value_field"),
                "unit": row.get("unit"),
                "status": row.get("status"),
            }
            for row in grounding.get("bindings") or []
        ]
        if task == "binding" and not binding_shapes:
            continue
        structure = {
            "task": task,
            "requirement_types": sorted(
                str(row.get("requirement_type") or "")
                for row in assurance.get("requirements") or []
            ),
            "data_schemas": [
                {
                    "name_hash": _sha(asset.get("source_name"))[:16],
                    "row_count": asset.get("row_count"),
                    "fields": [
                        {
                            "name": field.get("normalized_name"),
                            "type": field.get("field_type"),
                            "unit": field.get("unit"),
                            "nullable": bool(field.get("nullable")),
                        }
                        for field in asset.get("fields") or []
                    ],
                }
                for asset in grounding.get("assets") or []
            ],
            "bindings": binding_shapes,
            "model_language": artifact["model_language"] if artifact else None,
            "parser_status": artifact["parser_status"] if artifact else None,
        }
        provenance = {
            "solve_run_id": int(run["id"]),
            "topic_id": topic_id,
            "problem_id": problem_id,
            "manifest_hash": run.get("manifest_hash"),
            "artifact_sha256": _sha(artifact["content"] if artifact else ""),
            "label_source": label_source,
        }
        examples.append(
            {
                "schema": EXAMPLE_SCHEMA,
                "record_id": _sha(provenance),
                "features": features,
                "structure": structure,
                "label": label,
                "label_source": label_source,
                "provenance": provenance,
            }
        )
    return examples


def export_verifier_dataset(
    output_path: str | Path,
    *,
    topic_ids: Iterable[int] | None = None,
    human_labels: dict[int, dict[str, Any]] | None = None,
    task: str = "process",
) -> dict[str, Any]:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    examples = build_verifier_examples(
        topic_ids=topic_ids,
        human_labels=human_labels,
        task=task,
    )
    content = "".join(_json(example) + "\n" for example in examples)
    path.write_text(content, encoding="utf-8")
    manifest = {
        "schema": DATASET_SCHEMA,
        "task": task,
        "example_count": len(examples),
        "positive_count": sum(int(example["label"]) for example in examples),
        "human_label_count": sum(
            1 for example in examples if example["label_source"] == "human_blind_review"
        ),
        "feature_names": list(FEATURE_NAMES),
        "dataset_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "output_path": str(path),
    }
    manifest_path = path.with_suffix(path.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def train_linear_process_verifier(
    dataset_path: str | Path,
    output_path: str | Path,
    *,
    min_examples: int = 100,
    require_human_labels: bool = True,
    epochs: int = 300,
    learning_rate: float = 0.03,
) -> dict[str, Any]:
    """Train a portable logistic verifier; refuse immature audit data by default."""
    import torch

    rows = [
        json.loads(line)
        for line in Path(dataset_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) < min_examples:
        raise ValueError(f"Verifier training requires at least {min_examples} audited examples")
    if require_human_labels and any(row.get("label_source") != "human_blind_review" for row in rows):
        raise ValueError("Verifier training requires human_blind_review labels unless explicitly overridden")
    labels = [int(row.get("label") or 0) for row in rows]
    if len(set(labels)) < 2:
        raise ValueError("Verifier training requires both accepted and rejected examples")

    train_rows = [row for row in rows if int(row["record_id"][:8], 16) % 5 != 0]
    valid_rows = [row for row in rows if int(row["record_id"][:8], 16) % 5 == 0]
    if not train_rows or not valid_rows:
        raise ValueError("Hash split produced an empty train or validation partition")

    train_x = torch.tensor(
        [[float(row["features"].get(name, 0.0)) for name in FEATURE_NAMES] for row in train_rows],
        dtype=torch.float32,
    )
    train_y = torch.tensor([[float(row["label"])] for row in train_rows], dtype=torch.float32)
    valid_x = torch.tensor(
        [[float(row["features"].get(name, 0.0)) for name in FEATURE_NAMES] for row in valid_rows],
        dtype=torch.float32,
    )
    valid_y = torch.tensor([[float(row["label"])] for row in valid_rows], dtype=torch.float32)
    mean = train_x.mean(dim=0)
    scale = train_x.std(dim=0).clamp_min(1e-6)
    torch.manual_seed(0)
    model = torch.nn.Linear(len(FEATURE_NAMES), 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for _ in range(max(1, int(epochs))):
        optimizer.zero_grad()
        loss = loss_fn(model((train_x - mean) / scale), train_y)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        probabilities = torch.sigmoid(model((valid_x - mean) / scale))
        predictions = (probabilities >= 0.5).float()
        accuracy = float((predictions == valid_y).float().mean().item())
        validation_loss = float(loss_fn(model((valid_x - mean) / scale), valid_y).item())
    bundle = {
        "schema": "orbit.linear_process_verifier.v1",
        "dataset_sha256": hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),
        "feature_names": list(FEATURE_NAMES),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "weight": model.weight.detach().flatten().tolist(),
        "bias": float(model.bias.detach().item()),
        "metrics": {
            "train_examples": len(train_rows),
            "validation_examples": len(valid_rows),
            "validation_accuracy": accuracy,
            "validation_loss": validation_loss,
        },
        "training": {
            "epochs": int(epochs),
            "learning_rate": float(learning_rate),
            "require_human_labels": bool(require_human_labels),
            "split": "record_id_sha256_mod_5",
        },
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return bundle


def score_with_linear_verifier(bundle: dict[str, Any], features: dict[str, Any]) -> float:
    names = bundle.get("feature_names") or []
    mean = bundle.get("mean") or []
    scale = bundle.get("scale") or []
    weight = bundle.get("weight") or []
    bias = float(bundle.get("bias") or 0.0)
    if not (len(names) == len(mean) == len(scale) == len(weight)):
        raise ValueError("Invalid linear verifier bundle")
    logit = bias + sum(
        float(weight[index])
        * (float(features.get(name, 0.0)) - float(mean[index]))
        / max(float(scale[index]), 1e-9)
        for index, name in enumerate(names)
    )
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exponential = math.exp(logit)
    return exponential / (1.0 + exponential)

