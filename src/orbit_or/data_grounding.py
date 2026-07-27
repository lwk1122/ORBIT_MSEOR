"""Structured data ingestion and deterministic parameter binding for ORBIT."""

from __future__ import annotations

import ast
import base64
import csv
from dataclasses import dataclass
import hashlib
from io import BytesIO, StringIO
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import shutil
from typing import Any, Iterable
import xml.etree.ElementTree as ET
import zipfile

from .db import get_db, get_db_path


MAX_DATA_FILES = 8
MAX_DATA_FILE_BYTES = 20 * 1024 * 1024
MAX_XLSX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
MAX_DATA_ROWS = 50_000
PREVIEW_ROWS = 12
_SUPPORTED_SUFFIXES = {".csv", ".json", ".xlsx"}
_FIELD_UNIT_RE = re.compile(r"^\s*(.*?)\s*(?:\[([^\]]+)\]|\(([^()]+)\))\s*$")
_NORMALIZE_RE = re.compile(r"[^a-z0-9]+")
_UNIT_ALIASES = {
    "g": ("mass", 0.001),
    "gram": ("mass", 0.001),
    "grams": ("mass", 0.001),
    "kg": ("mass", 1.0),
    "kilogram": ("mass", 1.0),
    "kilograms": ("mass", 1.0),
    "t": ("mass", 1000.0),
    "ton": ("mass", 1000.0),
    "tons": ("mass", 1000.0),
    "tonne": ("mass", 1000.0),
    "tonnes": ("mass", 1000.0),
    "second": ("time", 1.0),
    "seconds": ("time", 1.0),
    "minute": ("time", 60.0),
    "minutes": ("time", 60.0),
    "hour": ("time", 3600.0),
    "hours": ("time", 3600.0),
    "day": ("time", 86400.0),
    "days": ("time", 86400.0),
    "week": ("time", 604800.0),
    "weeks": ("time", 604800.0),
    "m": ("distance", 1.0),
    "meter": ("distance", 1.0),
    "meters": ("distance", 1.0),
    "km": ("distance", 1000.0),
    "kilometer": ("distance", 1000.0),
    "kilometers": ("distance", 1000.0),
    "mile": ("distance", 1609.344),
    "miles": ("distance", 1609.344),
    "usd": ("currency:usd", 1.0),
    "dollar": ("currency:usd", 1.0),
    "dollars": ("currency:usd", 1.0),
    "rmb": ("currency:rmb", 1.0),
    "cny": ("currency:rmb", 1.0),
    "yuan": ("currency:rmb", 1.0),
    "unit": ("count", 1.0),
    "units": ("count", 1.0),
    "%": ("ratio:percent", 1.0),
}


class DataGroundingError(ValueError):
    """Raised when a structured data asset cannot be ingested or bound safely."""


@dataclass(frozen=True)
class DataFileInput:
    name: str
    content: bytes
    media_type: str
    source_path: str | None = None


@dataclass(frozen=True)
class ParsedTable:
    sheet_name: str | None
    fields: tuple[dict[str, Any], ...]
    records: tuple[dict[str, Any], ...]


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _safe_name(value: str) -> str:
    name = Path(str(value or "data")).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return cleaned or "data.csv"


def _canonical_sort_key(value: Any) -> tuple[str, str]:
    return type(value).__name__, str(value)


def _unit_conversion(source_unit: str | None, target_unit: str | None) -> tuple[float, str | None]:
    source = str(source_unit or "").strip().casefold()
    target = str(target_unit or "").strip().casefold()
    if not target:
        return 1.0, source_unit
    if not source:
        raise DataGroundingError(
            f"Target unit {target_unit!r} was declared, but the source field has no unit"
        )
    if source == target:
        return 1.0, target_unit
    source_definition = _UNIT_ALIASES.get(source)
    target_definition = _UNIT_ALIASES.get(target)
    if source_definition is None or target_definition is None:
        raise DataGroundingError(
            f"Unsupported deterministic unit conversion: {source_unit} -> {target_unit}"
        )
    if source_definition[0] != target_definition[0]:
        raise DataGroundingError(
            f"Incompatible units: {source_unit} -> {target_unit}"
        )
    return source_definition[1] / target_definition[1], target_unit


def normalize_field_name(value: Any) -> str:
    normalized = _NORMALIZE_RE.sub("_", str(value or "").strip().casefold()).strip("_")
    return normalized or "field"


def _field_name_and_unit(value: Any, ordinal: int) -> tuple[str, str | None]:
    raw = str(value or "").strip() or f"field_{ordinal + 1}"
    match = _FIELD_UNIT_RE.match(raw)
    if not match:
        return raw, None
    name = match.group(1).strip() or raw
    unit = (match.group(2) or match.group(3) or "").strip() or None
    return name, unit


def _coerce_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (dict, list)):
        return _json(value)
    text = str(value).strip()
    if not text:
        return None
    lowered = text.casefold()
    if lowered in {"true", "yes"}:
        return True
    if lowered in {"false", "no"}:
        return False
    numeric = text.replace(",", "")
    if re.fullmatch(r"[+-]?\d+", numeric):
        try:
            return int(numeric)
        except ValueError:
            return text
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", numeric):
        try:
            value_float = float(numeric)
            return value_float if math.isfinite(value_float) else text
        except ValueError:
            return text
    return text


def _infer_field_type(values: Iterable[Any]) -> tuple[str, bool]:
    observed = list(values)
    non_null = [value for value in observed if value is not None and value != ""]
    nullable = len(non_null) != len(observed)
    if not non_null:
        return "null", True
    if all(isinstance(value, bool) for value in non_null):
        return "boolean", nullable
    if all(isinstance(value, int) and not isinstance(value, bool) for value in non_null):
        return "integer", nullable
    if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in non_null):
        return "number", nullable
    return "string", nullable


def _records_to_table(
    headers: list[Any],
    rows: Iterable[Iterable[Any]],
    *,
    sheet_name: str | None = None,
) -> ParsedTable:
    names: list[str] = []
    units: list[str | None] = []
    normalized: list[str] = []
    for ordinal, raw in enumerate(headers):
        name, unit = _field_name_and_unit(raw, ordinal)
        key = normalize_field_name(name)
        if key in normalized:
            raise DataGroundingError(f"Duplicate normalized data field: {name!r}")
        names.append(name)
        units.append(unit)
        normalized.append(key)

    records: list[dict[str, Any]] = []
    for raw_row in rows:
        values = list(raw_row)
        if not any(value not in (None, "") for value in values):
            continue
        record = {
            normalized[index]: _coerce_scalar(values[index] if index < len(values) else None)
            for index in range(len(normalized))
        }
        records.append(record)
        if len(records) > MAX_DATA_ROWS:
            raise DataGroundingError(f"Data file exceeds {MAX_DATA_ROWS} rows")

    fields: list[dict[str, Any]] = []
    for ordinal, key in enumerate(normalized):
        values = [record.get(key) for record in records]
        field_type, nullable = _infer_field_type(values)
        fields.append(
            {
                "field_name": names[ordinal],
                "normalized_name": key,
                "field_type": field_type,
                "unit": units[ordinal],
                "ordinal": ordinal,
                "nullable": nullable,
            }
        )
    return ParsedTable(sheet_name, tuple(fields), tuple(records))


def _decode_text(content: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DataGroundingError("Data file is not valid text")


def _parse_csv(content: bytes) -> ParsedTable:
    text = _decode_text(content)
    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.reader(StringIO(text), dialect=dialect))
    if not rows:
        raise DataGroundingError("CSV file is empty")
    return _records_to_table(rows[0], rows[1:])


def _parse_json(content: bytes) -> ParsedTable:
    try:
        payload = json.loads(_decode_text(content))
    except json.JSONDecodeError as exc:
        raise DataGroundingError(f"Invalid JSON data: {exc.msg}") from exc
    if isinstance(payload, dict):
        for key in ("records", "rows", "data"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
        else:
            payload = [payload]
    if not isinstance(payload, list) or not payload:
        raise DataGroundingError("JSON data must contain a nonempty object list")
    if not all(isinstance(item, dict) for item in payload):
        raise DataGroundingError("JSON rows must be objects")
    headers: list[str] = []
    for row in payload:
        for key in row:
            if str(key) not in headers:
                headers.append(str(key))
    return _records_to_table(headers, ([row.get(key) for key in headers] for row in payload))


def _xlsx_shared_strings(archive: zipfile.ZipFile) -> list[str]:
    try:
        root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
    except KeyError:
        return []
    namespace = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    return [
        "".join(node.text or "" for node in item.iter(f"{namespace}t"))
        for item in root.findall(f"{namespace}si")
    ]


def _xlsx_sheet_target(archive: zipfile.ZipFile) -> tuple[str, str]:
    main_ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rel_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    package_ns = "{http://schemas.openxmlformats.org/package/2006/relationships}"
    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    targets = {
        rel.attrib["Id"]: rel.attrib["Target"]
        for rel in rels.findall(f"{package_ns}Relationship")
    }
    for sheet in workbook.findall(f".//{main_ns}sheet"):
        relation_id = sheet.attrib.get(f"{rel_ns}id")
        target = targets.get(str(relation_id))
        if target:
            normalized = target.lstrip("/")
            if not normalized.startswith("xl/"):
                normalized = f"xl/{normalized}"
            return str(sheet.attrib.get("name") or "Sheet1"), normalized
    raise DataGroundingError("XLSX workbook has no readable worksheet")


def _xlsx_column_index(reference: str) -> int:
    letters = "".join(char for char in reference if char.isalpha()).upper()
    result = 0
    for char in letters:
        result = result * 26 + ord(char) - 64
    return max(0, result - 1)


def _parse_xlsx(content: bytes) -> ParsedTable:
    try:
        archive = zipfile.ZipFile(BytesIO(content))
    except zipfile.BadZipFile as exc:
        raise DataGroundingError("Invalid XLSX file") from exc
    with archive:
        if sum(item.file_size for item in archive.infolist()) > MAX_XLSX_UNCOMPRESSED_BYTES:
            raise DataGroundingError("XLSX uncompressed content exceeds 100 MB")
        shared = _xlsx_shared_strings(archive)
        sheet_name, target = _xlsx_sheet_target(archive)
        root = ET.fromstring(archive.read(target))
    namespace = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rows: list[list[Any]] = []
    for row_node in root.findall(f".//{namespace}row"):
        values: list[Any] = []
        for cell in row_node.findall(f"{namespace}c"):
            index = _xlsx_column_index(cell.attrib.get("r", "A1"))
            while len(values) <= index:
                values.append(None)
            cell_type = cell.attrib.get("t")
            value_node = cell.find(f"{namespace}v")
            if cell_type == "inlineStr":
                text_nodes = cell.findall(f".//{namespace}t")
                value: Any = "".join(node.text or "" for node in text_nodes)
            elif value_node is None:
                value = None
            elif cell_type == "s":
                shared_index = int(value_node.text or 0)
                value = shared[shared_index] if shared_index < len(shared) else ""
            elif cell_type == "b":
                value = value_node.text == "1"
            else:
                value = _coerce_scalar(value_node.text)
            values[index] = value
        if any(value not in (None, "") for value in values):
            rows.append(values)
    if not rows:
        raise DataGroundingError("XLSX worksheet is empty")
    return _records_to_table(rows[0], rows[1:], sheet_name=sheet_name)


def parse_data_file(data_file: DataFileInput) -> ParsedTable:
    suffix = Path(data_file.name).suffix.casefold()
    if suffix == ".csv":
        return _parse_csv(data_file.content)
    if suffix == ".json":
        return _parse_json(data_file.content)
    if suffix == ".xlsx":
        return _parse_xlsx(data_file.content)
    raise DataGroundingError(f"Unsupported data file type: {suffix or data_file.media_type}")


def coerce_data_file_inputs(values: Iterable[Any] | None) -> list[DataFileInput]:
    files: list[DataFileInput] = []
    for raw in values or []:
        if isinstance(raw, DataFileInput):
            item = raw
        elif isinstance(raw, (str, os.PathLike)):
            path = Path(raw).expanduser().resolve()
            content = path.read_bytes()
            item = DataFileInput(
                name=path.name,
                content=content,
                media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
                source_path=str(path),
            )
        elif isinstance(raw, dict):
            name = _safe_name(str(raw.get("name") or "data.csv"))
            content = raw.get("content")
            if content is None and raw.get("content_base64") is not None:
                try:
                    content = base64.b64decode(str(raw["content_base64"]), validate=True)
                except (ValueError, TypeError) as exc:
                    raise DataGroundingError(f"Invalid base64 content for {name}") from exc
            if isinstance(content, str):
                content = content.encode("utf-8")
            if not isinstance(content, bytes):
                raise DataGroundingError(f"Missing binary content for {name}")
            item = DataFileInput(
                name=name,
                content=content,
                media_type=str(raw.get("media_type") or mimetypes.guess_type(name)[0] or "application/octet-stream"),
                source_path=str(raw.get("source_path") or "") or None,
            )
        else:
            raise DataGroundingError(f"Unsupported data input: {type(raw).__name__}")
        suffix = Path(item.name).suffix.casefold()
        if suffix not in _SUPPORTED_SUFFIXES:
            raise DataGroundingError(f"Only CSV, JSON, and XLSX files are supported: {item.name}")
        if len(item.content) > MAX_DATA_FILE_BYTES:
            raise DataGroundingError(f"Data file exceeds {MAX_DATA_FILE_BYTES // (1024 * 1024)} MB: {item.name}")
        files.append(item)
    if len(files) > MAX_DATA_FILES:
        raise DataGroundingError(f"At most {MAX_DATA_FILES} data files may be attached")
    return files


def inspect_data_files(values: Iterable[Any] | None) -> list[dict[str, Any]]:
    """Parse attachments without persistence for GUI/API preflight previews."""
    previews: list[dict[str, Any]] = []
    for data_file in coerce_data_file_inputs(values):
        parsed = parse_data_file(data_file)
        previews.append(
            {
                "name": data_file.name,
                "media_type": data_file.media_type,
                "byte_size": len(data_file.content),
                "sha256": hashlib.sha256(data_file.content).hexdigest(),
                "sheet_name": parsed.sheet_name,
                "row_count": len(parsed.records),
                "column_count": len(parsed.fields),
                "fields": list(parsed.fields),
                "preview": list(parsed.records[:PREVIEW_ROWS]),
            }
        )
    return previews


def _data_root() -> Path:
    configured = os.getenv("ORBIT_DATA_DIR", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    db_path = Path(get_db_path()).expanduser().resolve()
    return db_path.parent / f"{db_path.stem}_data"


def ingest_data_files(topic_id: int, values: Iterable[Any] | None) -> list[dict[str, Any]]:
    inputs = coerce_data_file_inputs(values)
    if not inputs:
        return []
    topic_dir = _data_root() / f"topic_{int(topic_id)}"
    topic_dir.mkdir(parents=True, exist_ok=True)
    assets: list[dict[str, Any]] = []
    for data_file in inputs:
        parsed = parse_data_file(data_file)
        source_hash = hashlib.sha256(data_file.content).hexdigest()
        with get_db() as conn:
            existing = conn.execute(
                "SELECT id FROM DataAsset WHERE topic_id = ? AND source_hash = ?",
                (topic_id, source_hash),
            ).fetchone()
            if existing:
                asset_id = int(existing["id"])
            else:
                cursor = conn.execute(
                    """
                    INSERT INTO DataAsset (
                        topic_id, source_name, media_type, source_hash, byte_size,
                        sheet_name, row_count, column_count, schema_json,
                        preview_json, status, metadata_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'valid', ?)
                    """,
                    (
                        topic_id,
                        _safe_name(data_file.name),
                        data_file.media_type,
                        source_hash,
                        len(data_file.content),
                        parsed.sheet_name,
                        len(parsed.records),
                        len(parsed.fields),
                        _json(list(parsed.fields)),
                        _json(list(parsed.records[:PREVIEW_ROWS])),
                        _json({"source_path": data_file.source_path}),
                    ),
                )
                asset_id = int(cursor.lastrowid)
                for field in parsed.fields:
                    conn.execute(
                        """
                        INSERT INTO DataField (
                            asset_id, field_name, normalized_name, field_type,
                            unit, ordinal, nullable, semantic_role, metadata_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, '{}')
                        """,
                        (
                            asset_id,
                            field["field_name"],
                            field["normalized_name"],
                            field["field_type"],
                            field.get("unit"),
                            int(field["ordinal"]),
                            1 if field.get("nullable") else 0,
                        ),
                    )
        storage_name = f"A{asset_id}_{_safe_name(data_file.name)}"
        storage_path = topic_dir / storage_name
        storage_path.write_bytes(data_file.content)
        with get_db() as conn:
            conn.execute(
                "UPDATE DataAsset SET storage_path = ? WHERE id = ?",
                (str(storage_path), asset_id),
            )
        assets.append(get_data_asset(asset_id) or {"id": asset_id})
    return assets


def get_data_asset(asset_id: int) -> dict[str, Any] | None:
    with get_db() as conn:
        row = conn.execute("SELECT * FROM DataAsset WHERE id = ?", (asset_id,)).fetchone()
        if not row:
            return None
        asset = dict(row)
        fields = conn.execute(
            "SELECT * FROM DataField WHERE asset_id = ? ORDER BY ordinal ASC",
            (asset_id,),
        ).fetchall()
    asset["fields"] = [dict(field) for field in fields]
    return asset


def list_data_assets(topic_id: int) -> list[dict[str, Any]]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id FROM DataAsset WHERE topic_id = ? ORDER BY id ASC",
            (topic_id,),
        ).fetchall()
    return [asset for row in rows if (asset := get_data_asset(int(row["id"]))) is not None]


def link_data_assets_to_problem(topic_id: int, problem_id: int) -> None:
    with get_db() as conn:
        conn.execute(
            "UPDATE DataAsset SET problem_id = ? WHERE topic_id = ? AND problem_id IS NULL",
            (problem_id, topic_id),
        )


def clone_data_assets(source_topic_id: int, target_topic_id: int) -> list[dict[str, Any]]:
    inputs: list[DataFileInput] = []
    for asset in list_data_assets(source_topic_id):
        path = Path(str(asset.get("storage_path") or ""))
        if not path.is_file():
            continue
        inputs.append(
            DataFileInput(
                name=str(asset.get("source_name") or path.name),
                content=path.read_bytes(),
                media_type=str(asset.get("media_type") or "application/octet-stream"),
                source_path=str(path),
            )
        )
    return ingest_data_files(target_topic_id, inputs)


def _asset_records(asset: dict[str, Any]) -> list[dict[str, Any]]:
    path = Path(str(asset.get("storage_path") or ""))
    if not path.is_file():
        raise DataGroundingError(f"Stored data asset is missing: A{asset.get('id')}")
    parsed = parse_data_file(
        DataFileInput(
            name=str(asset.get("source_name") or path.name),
            content=path.read_bytes(),
            media_type=str(asset.get("media_type") or "application/octet-stream"),
            source_path=str(path),
        )
    )
    return [dict(record) for record in parsed.records]


def build_data_context(topic_id: int) -> dict[str, Any]:
    assets: list[dict[str, Any]] = []
    for asset in list_data_assets(topic_id):
        assets.append({**asset, "records": _asset_records(asset)})
    return {"assets": assets}


def data_catalog_for_prompt(topic_id: int) -> list[dict[str, Any]]:
    catalog: list[dict[str, Any]] = []
    for asset in list_data_assets(topic_id):
        catalog.append(
            {
                "asset_ref": f"A{asset['id']}",
                "name": asset.get("source_name"),
                "sheet": asset.get("sheet_name"),
                "row_count": asset.get("row_count"),
                "fields": [
                    {
                        "name": field.get("normalized_name"),
                        "source_name": field.get("field_name"),
                        "type": field.get("field_type"),
                        "unit": field.get("unit"),
                        "nullable": bool(field.get("nullable")),
                    }
                    for field in asset.get("fields") or []
                ],
            }
        )
    return catalog


def _resolve_asset(binding: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    wanted_id = binding.get("asset_id")
    wanted_name = str(binding.get("asset") or binding.get("file") or "").casefold()
    assets = context.get("assets") or []
    for asset in assets:
        if wanted_id is not None and int(asset.get("id") or 0) == int(wanted_id):
            return asset
        if wanted_name and str(asset.get("source_name") or "").casefold() == wanted_name:
            return asset
        if wanted_name and f"a{asset.get('id')}" == wanted_name:
            return asset
    if len(assets) == 1 and not wanted_id and not wanted_name:
        return assets[0]
    raise DataGroundingError(f"Binding references an unknown data asset: {binding}")


_ALLOWED_FUNCTIONS = {
    "abs": abs,
    "ceil": math.ceil,
    "exp": math.exp,
    "floor": math.floor,
    "log": math.log,
    "max": max,
    "min": min,
    "round": round,
    "sqrt": math.sqrt,
}
_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.USub,
    ast.UAdd,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Call,
)


def _safe_expression(expression: str, row: dict[str, Any]) -> float:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise DataGroundingError(f"Invalid derived-parameter expression: {expression}") from exc
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise DataGroundingError(f"Unsafe expression node: {type(node).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCTIONS:
                raise DataGroundingError("Derived parameters may use only approved math functions")
        if isinstance(node, ast.Name) and node.id not in row and node.id not in _ALLOWED_FUNCTIONS:
            raise DataGroundingError(f"Unknown expression field: {node.id}")
    value = eval(
        compile(tree, "<derived-parameter>", "eval"),
        {"__builtins__": {}, **_ALLOWED_FUNCTIONS},
        dict(row),
    )
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise DataGroundingError("Derived parameter did not produce a finite number")
    return float(value)


def _materialize_binding(
    binding: dict[str, Any],
    context: dict[str, Any],
    *,
    expression: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    asset = _resolve_asset(binding, context)
    records = [dict(record) for record in asset.get("records") or []]
    key_fields = [normalize_field_name(value) for value in binding.get("key_fields") or []]
    value_field = normalize_field_name(binding.get("value_field") or binding.get("field") or "")
    if not records:
        raise DataGroundingError(f"Data asset A{asset['id']} has no records")
    if expression:
        values = [_safe_expression(expression, record) for record in records]
        source_unit = None
    else:
        if not value_field:
            raise DataGroundingError("Parameter binding needs value_field or expression")
        if any(value_field not in record for record in records):
            raise DataGroundingError(f"Unknown binding value field: {value_field}")
        values = [record.get(value_field) for record in records]
        source_unit = next(
            (
                field.get("unit")
                for field in asset.get("fields") or []
                if field.get("normalized_name") == value_field
            ),
            None,
        )
    if any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in values):
        raise DataGroundingError(f"Bound values must be numeric: {value_field or expression}")
    target_unit = binding.get("unit") or source_unit
    conversion, materialized_unit = _unit_conversion(source_unit, target_unit) if not expression else (1.0, target_unit)
    values = [float(value) * conversion for value in values]

    if not key_fields:
        distinct = {float(value) for value in values}
        if len(distinct) != 1:
            raise DataGroundingError("Scalar binding has multiple distinct values; declare key_fields")
        materialized: Any = float(values[0])
    else:
        unsorted_materialized: dict[str, float] = {}
        for record, value in zip(records, values):
            missing = [field for field in key_fields if field not in record or record[field] is None]
            if missing:
                raise DataGroundingError(f"Missing binding key fields: {missing}")
            key_values = [record[field] for field in key_fields]
            key = ",".join(str(item) for item in key_values)
            numeric = float(value)
            if key in unsorted_materialized and not math.isclose(float(unsorted_materialized[key]), numeric):
                raise DataGroundingError(f"Conflicting duplicate binding key: {key}")
            unsorted_materialized[key] = numeric
        materialized = {
            key: unsorted_materialized[key] for key in sorted(unsorted_materialized)
        }
    record = {
        "asset_id": int(asset["id"]),
        "asset_name": asset.get("source_name"),
        "binding_type": "derived" if expression else ("scalar" if not key_fields else "keyed"),
        "key_fields": key_fields,
        "value_field": value_field or None,
        "expression": expression,
        "source_unit": source_unit,
        "unit": materialized_unit,
        "conversion_factor": conversion,
        "source_refs": [f"A{asset['id']}"],
        "materialized": materialized,
    }
    return materialized, record


def materialize_indexed_ir_bindings(
    indexed_ir: dict[str, Any],
    context: dict[str, Any] | None,
    *,
    source_text: str = "",
) -> dict[str, Any]:
    cloned = json.loads(json.dumps(indexed_ir))
    context = context or {"assets": []}
    records: list[dict[str, Any]] = []
    issues: list[dict[str, str]] = []
    has_external_assets = bool(context.get("assets"))
    source_numbers = [float(value) for value in re.findall(
        r"(?<![A-Za-z_])[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?",
        source_text,
    )]

    for set_name, raw in list((cloned.get("sets") or {}).items()):
        binding = raw.get("binding") if isinstance(raw, dict) else None
        if not isinstance(binding, dict):
            continue
        try:
            asset = _resolve_asset(binding, context)
            field = normalize_field_name(binding.get("field") or binding.get("value_field") or "")
            values: list[Any] = []
            for row in asset.get("records") or []:
                value = row.get(field)
                if value is not None and value not in values:
                    values.append(value)
            if not values:
                raise DataGroundingError(f"Set binding {set_name} produced no values")
            values = sorted(values, key=_canonical_sort_key)
            cloned["sets"][set_name] = values
            records.append(
                {
                    "parameter_name": set_name,
                    "asset_id": int(asset["id"]),
                    "asset_name": asset.get("source_name"),
                    "binding_type": "set",
                    "key_fields": [],
                    "value_field": field,
                    "expression": None,
                    "unit": None,
                    "source_refs": [f"A{asset['id']}"],
                    "materialized": values,
                }
            )
        except DataGroundingError as exc:
            issues.append({"issue_type": "set_binding_error", "severity": "error", "message": str(exc)})

    for parameter_name, raw in list((cloned.get("parameters") or {}).items()):
        if not isinstance(raw, dict):
            continue
        binding = raw.get("binding")
        derived = raw.get("derived")
        if not isinstance(binding, dict) and not isinstance(derived, dict):
            raw_values = raw.get("values", raw.get("value"))
            literal_numbers: list[float] = []

            def collect_literals(value: Any) -> None:
                if isinstance(value, bool):
                    return
                if isinstance(value, (int, float)):
                    literal_numbers.append(float(value))
                elif isinstance(value, dict):
                    for child in value.values():
                        collect_literals(child)
                elif isinstance(value, list):
                    for child in value:
                        collect_literals(child)

            collect_literals(raw_values)
            unexplained = [
                value
                for value in literal_numbers
                if value not in {0.0, 1.0}
                and not any(math.isclose(value, source_value, rel_tol=1e-9, abs_tol=1e-9) for source_value in source_numbers)
            ]
            if has_external_assets and len(literal_numbers) > 1 and unexplained:
                issues.append(
                    {
                        "issue_type": "unbound_external_parameter",
                        "severity": "error",
                        "message": (
                            f"{parameter_name}: table-shaped parameter values lack "
                            "a DataAsset binding and are not traceable to source text"
                        ),
                    }
                )
            continue
        specification = dict(derived if isinstance(derived, dict) else binding)
        if raw.get("unit") and not specification.get("unit"):
            specification["unit"] = raw["unit"]
        expression = str(specification.get("expression") or "").strip() or None
        try:
            materialized, record = _materialize_binding(
                specification,
                context,
                expression=expression,
            )
            cloned["parameters"][parameter_name] = {
                "values": materialized,
                "unit": raw.get("unit") or specification.get("unit"),
                "binding": binding,
                "derived": derived,
            }
            records.append({"parameter_name": parameter_name, **record})
        except DataGroundingError as exc:
            issues.append({"issue_type": "parameter_binding_error", "severity": "error", "message": f"{parameter_name}: {exc}"})

    externally_bound = {record["parameter_name"] for record in records}
    report = {
        "status": "invalid" if issues else "valid",
        "issues": issues,
        "records": records,
        "bound_names": sorted(externally_bound),
        "asset_count": len(context.get("assets") or []),
    }
    cloned["binding_summary"] = {
        "status": report["status"],
        "bound_names": report["bound_names"],
        "asset_refs": sorted(
            {ref for record in records for ref in record.get("source_refs") or []}
        ),
    }
    return {"indexed_ir": cloned, "report": report}


def _materialized_summary(value: Any) -> dict[str, Any]:
    serialized = _json(value)
    if isinstance(value, dict):
        preview = dict(list(value.items())[:PREVIEW_ROWS])
        count = len(value)
    elif isinstance(value, list):
        preview = value[:PREVIEW_ROWS]
        count = len(value)
    else:
        preview = value
        count = 1
    return {
        "count": count,
        "sha256": hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
        "preview": preview,
    }


def persist_binding_report(
    *,
    problem_id: int,
    topic_id: int,
    model_ir_id: int | None,
    report: dict[str, Any],
) -> list[int]:
    ids: list[int] = []
    with get_db() as conn:
        for record in report.get("records") or []:
            materialized_json = _json(_materialized_summary(record.get("materialized")))
            validation_json = _json(
                {
                    "status": "valid",
                    "issues": [],
                    "source_unit": record.get("source_unit"),
                    "target_unit": record.get("unit"),
                    "conversion_factor": record.get("conversion_factor", 1.0),
                }
            )
            if record.get("binding_type") == "derived":
                cursor = conn.execute(
                    """
                    INSERT INTO DerivedParameter (
                        problem_id, topic_id, asset_id, parameter_name,
                        expression, dependencies_json, key_fields_json, unit,
                        status, materialized_json, validation_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'valid', ?, ?)
                    """,
                    (
                        problem_id,
                        topic_id,
                        record["asset_id"],
                        record["parameter_name"],
                        record.get("expression") or "",
                        _json(sorted(set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", record.get("expression") or "")) - set(_ALLOWED_FUNCTIONS))),
                        _json(record.get("key_fields") or []),
                        record.get("unit"),
                        materialized_json,
                        validation_json,
                    ),
                )
            else:
                cursor = conn.execute(
                    """
                    INSERT INTO ParameterBinding (
                        problem_id, topic_id, model_ir_id, asset_id,
                        parameter_name, binding_type, key_fields_json,
                        value_field, expression, unit, status,
                        materialized_json, validation_json, source_refs_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'valid', ?, ?, ?)
                    """,
                    (
                        problem_id,
                        topic_id,
                        model_ir_id,
                        record["asset_id"],
                        record["parameter_name"],
                        record["binding_type"],
                        _json(record.get("key_fields") or []),
                        record.get("value_field"),
                        record.get("expression"),
                        record.get("unit"),
                        materialized_json,
                        validation_json,
                        _json(record.get("source_refs") or []),
                    ),
                )
            ids.append(int(cursor.lastrowid))
    return ids


def get_grounding_snapshot(topic_id: int, problem_id: int | None = None) -> dict[str, Any]:
    assets = list_data_assets(topic_id)
    params: list[Any] = [topic_id]
    problem_clause = ""
    if problem_id is not None:
        problem_clause = " AND problem_id = ?"
        params.append(problem_id)
    with get_db() as conn:
        bindings = conn.execute(
            f"SELECT * FROM ParameterBinding WHERE topic_id = ?{problem_clause} ORDER BY id ASC",
            params,
        ).fetchall()
        derived = conn.execute(
            f"SELECT * FROM DerivedParameter WHERE topic_id = ?{problem_clause} ORDER BY id ASC",
            params,
        ).fetchall()
    return {
        "assets": assets,
        "bindings": [dict(row) for row in bindings],
        "derived_parameters": [dict(row) for row in derived],
    }


def remove_topic_data_files(topic_id: int) -> None:
    topic_dir = _data_root() / f"topic_{int(topic_id)}"
    if topic_dir.exists():
        shutil.rmtree(topic_dir)
