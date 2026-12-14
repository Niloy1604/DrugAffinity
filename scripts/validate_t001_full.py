"""
Separately Runnable Extended T001 EGFR Dataset Validation Script (Plan 5.4).

Processes all 5,568 records from data/raw/egfr/EGFR_compounds.csv through
Plan 5.2's `predict_csv_in_chunks` (using Plan 5.1's `CandidatePredictionService`
with max_batch_size=1_000), verifies global indexing, global ranking, failed-row
ordering, consolidated CSV output, repeatability, and read-only immutability of
all 15 frozen Phase 4.4 / T001 artifacts before and after execution.

Usage:
    .\.venv\Scripts\python.exe scripts/validate_t001_full.py
"""

import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.ml.inference import (  # noqa: E402
    APPROVED_MANIFEST_SHA256,
    APPROVED_MODEL_SHA256,
    BioactivityInferenceService,
)
from backend.prediction import CandidatePredictionService  # noqa: E402
from backend.prediction.export import (  # noqa: E402
    format_predictions_csv,
    predict_csv_in_chunks,
)

PHASE_4_4_EXTRA_HASHES = {
    "models/final_rf_model.joblib": APPROVED_MODEL_SHA256,
    "models/final_rf_model.meta.json": "c88fa6e58e85b67c5962b75ba73d0c961a5a0a95bff4fb6f84f8a0fd6abdf259",
    "data/predictions/egfr/outer_test_predictions.csv": "093aadfa2944fec7324cbe8ec4ad4dc4f4fe2f98c735fd362ffbfc43da8070ec",
    "data/predictions/egfr/outer_test_evaluation_report.json": "0119dcae1347fe097c06e0eb4156ce570f056c0018c040574bbc33a5084a0b50",
    "data/predictions/egfr/outer_test_evaluation_provenance.json": "6e43dca755f2228af3fdb71910e043df47e84afe407d4e586b16b0e4f71955bb",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().lower()


def verify_all_15_frozen_artifacts(stage: str) -> None:
    manifest_rel = "data/ml/egfr/pre_test_freeze_manifest_py313_17.json"
    manifest_path = REPO_ROOT / manifest_rel
    actual_manifest_sha = sha256_file(manifest_path)
    assert actual_manifest_sha == APPROVED_MANIFEST_SHA256, (
        f"[{stage}] Manifest SHA-256 mismatch: {actual_manifest_sha}"
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel_path, expected_sha in manifest["artifact_checksums"].items():
        actual = sha256_file(REPO_ROOT / rel_path)
        assert actual == expected_sha.lower(), f"[{stage}] Mismatch on {rel_path}: {actual}"

    for rel_path, expected_sha in PHASE_4_4_EXTRA_HASHES.items():
        actual = sha256_file(REPO_ROOT / rel_path)
        assert actual == expected_sha.lower(), f"[{stage}] Mismatch on {rel_path}: {actual}"

    print(f"[{stage}] All 15 frozen artifacts verified against approved SHA-256 hashes.")


def main() -> int:
    t0 = time.perf_counter()
    verify_all_15_frozen_artifacts("BEFORE")

    t001_path = REPO_ROOT / "data" / "raw" / "egfr" / "EGFR_compounds.csv"
    inf_service = BioactivityInferenceService(workspace_root=REPO_ROOT)
    pred_service = CandidatePredictionService(
        inference_service=inf_service,
        max_batch_size=1_000,
    )

    run_1 = predict_csv_in_chunks(t001_path, pred_service, target_id="egfr", chunk_size=1_000)
    run_2 = predict_csv_in_chunks(t001_path, pred_service, target_id="egfr", chunk_size=1_000)

    # 1. Complete 5,568-row coverage
    assert run_1.summary.total_submitted == 5568
    assert run_1.summary.succeeded + run_1.summary.failed == 5568
    assert len(run_1.results) == 5568
    assert all(r.status in {"SUCCESS", "FAILED"} for r in run_1.results)

    # 2. Contiguous global input_index 0..5567
    input_indexes = [r.input_index for r in run_1.results]
    assert sorted(input_indexes) == list(range(5568))

    # 3. Global ranking & failed-row ordering
    succeeded = [r for r in run_1.results if r.status == "SUCCESS"]
    failed = [r for r in run_1.results if r.status == "FAILED"]
    assert len(succeeded) == run_1.summary.succeeded
    assert len(failed) == run_1.summary.failed
    assert run_1.results == succeeded + failed
    assert [r.rank for r in succeeded] == list(range(1, len(succeeded) + 1))
    assert all(r.rank is None for r in failed)
    assert [r.input_index for r in failed] == sorted(r.input_index for r in failed)

    # 4. Consolidated CSV & repeatability
    csv_1 = format_predictions_csv(run_1)
    csv_2 = format_predictions_csv(run_2)
    assert run_1.summary == run_2.summary
    assert csv_1 == csv_2
    parsed_csv = list(csv.reader(io.StringIO(csv_1)))
    assert len(parsed_csv) == 1 + 5568

    verify_all_15_frozen_artifacts("AFTER")
    elapsed = time.perf_counter() - t0
    print(
        f"EXTENDED T001 VALIDATION PASS: total={run_1.summary.total_submitted}, "
        f"succeeded={run_1.summary.succeeded}, failed={run_1.summary.failed}, "
        f"in_domain={run_1.summary.in_domain}, borderline={run_1.summary.borderline}, "
        f"out_of_domain={run_1.summary.out_of_domain}, elapsed={elapsed:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
