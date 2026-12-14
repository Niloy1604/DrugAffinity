"""
Batch Prediction CSV Ingestion, Export Formatting & Chunked Dataset Execution (Plan 5.2).

Reuses Plan 5.1's CandidatePredictionService without modifying Plan 5.1 limits
(max_batch_size=1_000) or touching frozen Phase 4.4 / T001 source artifacts.
"""

import csv
import io
from pathlib import Path
from typing import List, Optional, Sequence, Union

from backend.ml.domain import ApplicabilityDomainStatus
from backend.prediction.models import (
    BatchPredictionResult,
    BatchPredictionSummary,
    CandidateInput,
    RankedCandidatePrediction,
    SortByField,
    SortDirection,
)
from backend.prediction.service import (
    DEFAULT_MAX_BATCH_SIZE,
    SORT_DIRECTIONS,
    CandidatePredictionService,
    _sort_key,
)

DEFAULT_MAX_FILE_SIZE_BYTES = 2 * 1024 * 1024  # 2 MiB

FORMULA_INJECTION_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

EXPORT_CSV_COLUMNS: List[str] = [
    "input_index",
    "rank",
    "compound_id",
    "status",
    "original_smiles",
    "canonical_smiles",
    "standardized_smiles",
    "predicted_pIC50",
    "estimated_ic50_nM",
    "is_experimental_measurement",
    "tanimoto_similarity_to_reference",
    "reference_smiles",
    "ad_distance",
    "ad_status",
    "ensemble_disagreement",
    "model_artifact_sha256",
    "manifest_sha256",
    "error_message",
]


class CsvValidationError(ValueError):
    """Raised when an input CSV is empty, invalidly encoded, malformed, or lacks 'smiles'."""


class CsvSizeLimitError(ValueError):
    """Raised when an uploaded CSV exceeds max_file_size_bytes or max_batch_size."""

    def __init__(self, message: str, limit_type: str = "batch_size") -> None:
        super().__init__(message)
        self.limit_type = limit_type


def _sanitize_csv_cell(value: Optional[str]) -> str:
    """
    Export-only spreadsheet formula-injection protection.

    Prefixes a leading single quote (') when an untrusted text cell starts with
    =, +, -, @, \\t, or \\r. Never mutates in-memory or JSON representations.
    """
    if value is None:
        return ""
    text = str(value)
    if text.startswith(FORMULA_INJECTION_PREFIXES):
        return f"'{text}"
    return text


def _format_optional_value(value: Optional[Union[int, float]]) -> str:
    if value is None:
        return ""
    return str(value)


def _resolve_identifier(
    row: Sequence[str],
    compound_id_idx: Optional[int],
    id_idx: Optional[int],
    chembl_id_idx: Optional[int],
) -> Optional[str]:
    """
    Deterministic identifier precedence:
    1. `compound_id` when present and non-blank
    2. `id` when present and non-blank
    3. `molecule_chembl_id` (for T001 EGFR CSV) when present and non-blank
    """
    for idx in (compound_id_idx, id_idx, chembl_id_idx):
        if idx is not None and idx < len(row):
            val = row[idx].strip()
            if val:
                return val
    return None


def parse_candidate_csv(
    content: Union[bytes, str],
    *,
    max_file_size_bytes: Optional[int] = DEFAULT_MAX_FILE_SIZE_BYTES,
    max_batch_size: Optional[int] = DEFAULT_MAX_BATCH_SIZE,
) -> List[CandidateInput]:
    """
    Parse and validate a candidate CSV payload without running inference.

    Preserves exact `original_smiles` strings and deterministic `input_index`
    submission order (`0..N-1`).
    """
    if isinstance(content, bytes):
        if max_file_size_bytes is not None and len(content) > max_file_size_bytes:
            raise CsvSizeLimitError(
                f"CSV file size {len(content)} bytes exceeds maximum allowed "
                f"{max_file_size_bytes} bytes.",
                limit_type="file_size",
            )
        if len(content) == 0:
            raise CsvValidationError("CSV file is empty.")
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise CsvValidationError("CSV file is not valid UTF-8 encoding.") from exc
    elif isinstance(content, str):
        encoded_len = len(content.encode("utf-8"))
        if max_file_size_bytes is not None and encoded_len > max_file_size_bytes:
            raise CsvSizeLimitError(
                f"CSV payload size {encoded_len} bytes exceeds maximum allowed "
                f"{max_file_size_bytes} bytes.",
                limit_type="file_size",
            )
        text = content.lstrip("\ufeff")
    else:
        raise CsvValidationError("CSV input must be bytes or str.")

    if not text.strip():
        raise CsvValidationError("CSV file is empty.")

    try:
        reader = csv.reader(io.StringIO(text, newline=""))
        rows = list(reader)
    except csv.Error as exc:
        raise CsvValidationError(f"Malformed CSV syntax: {exc}") from exc

    if not rows or not rows[0]:
        raise CsvValidationError("CSV file is missing a header row.")

    headers = [h.strip() for h in rows[0]]
    if "smiles" not in headers:
        raise CsvValidationError("CSV header must include required 'smiles' column.")

    smiles_idx = headers.index("smiles")
    compound_id_idx = headers.index("compound_id") if "compound_id" in headers else None
    id_idx = headers.index("id") if "id" in headers else None
    chembl_id_idx = (
        headers.index("molecule_chembl_id") if "molecule_chembl_id" in headers else None
    )

    candidates: List[CandidateInput] = []
    expected_cols = len(headers)

    for line_num, raw_row in enumerate(rows[1:], start=2):
        if not raw_row:
            continue
        if len(raw_row) != expected_cols:
            raise CsvValidationError(
                f"Malformed CSV at line {line_num}: expected {expected_cols} columns, "
                f"found {len(raw_row)}."
            )
        if max_batch_size is not None and len(candidates) >= max_batch_size:
            raise CsvSizeLimitError(
                f"CSV candidate row count exceeds maximum allowed batch size of {max_batch_size}.",
                limit_type="batch_size",
            )

        candidates.append(
            CandidateInput(
                compound_id=_resolve_identifier(
                    raw_row,
                    compound_id_idx=compound_id_idx,
                    id_idx=id_idx,
                    chembl_id_idx=chembl_id_idx,
                ),
                smiles=raw_row[smiles_idx],
                input_index=len(candidates),
            )
        )

    return candidates


def format_predictions_csv(
    predictions: Union[BatchPredictionResult, Sequence[RankedCandidatePrediction]],
) -> str:
    """
    Serialize ranked candidate predictions (both SUCCESS and FAILED) to CSV.

    Applies export-only spreadsheet formula-injection sanitization to untrusted
    text columns without modifying in-memory/JSON objects.
    """
    rows = (
        predictions.results
        if isinstance(predictions, BatchPredictionResult)
        else list(predictions)
    )

    buf = io.StringIO()
    writer = csv.writer(buf, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
    writer.writerow(EXPORT_CSV_COLUMNS)

    for row in rows:
        is_failed = row.status == "FAILED"
        writer.writerow(
            [
                row.input_index,
                "" if is_failed else _format_optional_value(row.rank),
                _sanitize_csv_cell(row.compound_id),
                row.status,
                _sanitize_csv_cell(row.original_smiles),
                "" if is_failed else _sanitize_csv_cell(row.canonical_smiles),
                "" if is_failed else _sanitize_csv_cell(row.standardized_smiles),
                "" if is_failed else _format_optional_value(row.predicted_pIC50),
                "" if is_failed else _format_optional_value(row.estimated_ic50_nM),
                row.is_experimental_measurement,
                "" if is_failed else _format_optional_value(row.tanimoto_similarity_to_reference),
                "" if is_failed else _sanitize_csv_cell(row.reference_smiles),
                "" if is_failed else _format_optional_value(row.ad_distance),
                "" if is_failed else _sanitize_csv_cell(row.ad_status),
                "" if is_failed else _format_optional_value(row.ensemble_disagreement),
                row.model_artifact_sha256,
                row.manifest_sha256,
                _sanitize_csv_cell(row.error_message),
            ]
        )

    return buf.getvalue()


def predict_csv_in_chunks(
    source: Union[Path, bytes, str],
    service: CandidatePredictionService,
    *,
    target_id: str = "egfr",
    reference_smiles: Optional[str] = None,
    sort_by: SortByField = "predicted_pIC50",
    chunk_size: Optional[int] = None,
) -> BatchPredictionResult:
    """
    Process a multi-thousand-row CSV dataset (such as the 5,568-record T001
    EGFR CSV) in internal chunks of <= service.max_batch_size without modifying
    Plan 5.1 limits or source files.

    Preserves every original row, restores global input_index, performs global
    ranking across all SUCCESS candidates (1..N_success) followed by FAILED rows
    in original global input_index order, and computes a single global summary.
    """
    effective_chunk_size = (
        service.max_batch_size if chunk_size is None else int(chunk_size)
    )
    if effective_chunk_size < 1 or effective_chunk_size > service.max_batch_size:
        raise ValueError(
            f"chunk_size must be between 1 and service.max_batch_size ({service.max_batch_size})."
        )

    raw_content: Union[bytes, str] = (
        source.read_bytes() if isinstance(source, Path) else source
    )
    candidates = parse_candidate_csv(
        raw_content,
        max_file_size_bytes=None,
        max_batch_size=None,
    )

    if not candidates:
        return service.predict_and_rank(
            [],
            target_id=target_id,
            reference_smiles=reference_smiles,
            sort_by=sort_by,
        )

    all_succeeded: List[RankedCandidatePrediction] = []
    all_failed: List[RankedCandidatePrediction] = []
    model_sha = ""
    manifest_sha = ""
    sort_direction: SortDirection = SORT_DIRECTIONS.get(sort_by, "descending")
    reference_supplied = reference_smiles is not None

    for offset in range(0, len(candidates), effective_chunk_size):
        chunk = candidates[offset : offset + effective_chunk_size]
        chunk_result = service.predict_and_rank(
            chunk,
            target_id=target_id,
            reference_smiles=reference_smiles,
            sort_by=sort_by,
        )
        model_sha = chunk_result.summary.model_artifact_sha256
        manifest_sha = chunk_result.summary.manifest_sha256
        sort_direction = chunk_result.summary.sort_direction
        reference_supplied = chunk_result.summary.reference_supplied

        for row in chunk_result.results:
            global_row = row.model_copy(
                update={"input_index": offset + row.input_index}
            )
            if global_row.status == "SUCCESS":
                all_succeeded.append(global_row)
            else:
                all_failed.append(global_row)

    all_succeeded.sort(key=lambda r: _sort_key(r, sort_by))
    ranked_succeeded = [
        row.model_copy(update={"rank": rank_idx})
        for rank_idx, row in enumerate(all_succeeded, start=1)
    ]

    all_failed.sort(key=lambda r: r.input_index)

    in_domain = sum(
        1 for r in ranked_succeeded if r.ad_status == ApplicabilityDomainStatus.IN_DOMAIN.value
    )
    borderline = sum(
        1 for r in ranked_succeeded if r.ad_status == ApplicabilityDomainStatus.BORDERLINE.value
    )
    out_of_domain = sum(
        1 for r in ranked_succeeded if r.ad_status == ApplicabilityDomainStatus.OUT_OF_DOMAIN.value
    )

    global_summary = BatchPredictionSummary(
        total_submitted=len(candidates),
        succeeded=len(ranked_succeeded),
        failed=len(all_failed),
        in_domain=in_domain,
        borderline=borderline,
        out_of_domain=out_of_domain,
        sort_by=sort_by,
        sort_direction=sort_direction,
        reference_supplied=reference_supplied,
        model_artifact_sha256=model_sha,
        manifest_sha256=manifest_sha,
    )

    return BatchPredictionResult(
        summary=global_summary,
        results=ranked_succeeded + all_failed,
    )
