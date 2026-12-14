"""
Unit and service tests for Candidate Compound Prediction Service & Ranker (Plan 5.1).

Uses real frozen BioactivityInferenceService for scientific parity checks and
isolated temporary files for fail-closed integrity tests. Never calls .fit() and
never modifies frozen Phase 4.4 artifacts.
"""

from pathlib import Path
import csv
import io
import shutil
import pytest

from backend.ml.inference import (
    APPROVED_MANIFEST_SHA256,
    APPROVED_MODEL_SHA256,
    BioactivityInferenceService,
    ModelIntegrityError,
    UnsupportedTargetError,
)
from backend.prediction import (
    BatchSizeLimitExceededError,
    CandidatePredictionService,
    InvalidReferenceSmilesError,
    InvalidSortFieldError,
    MissingReferenceForSortError,
)
from backend.prediction.export import (
    EXPORT_CSV_COLUMNS,
    CsvSizeLimitError,
    CsvValidationError,
    format_predictions_csv,
    parse_candidate_csv,
    predict_csv_in_chunks,
)

# Diverse valid SMILES (including known EGFR-like scaffold, aspirin, benzene)
ERLOTINIB_SMILES = "COCCOC1=C(C=C2C(=C1)C(=NC=N2)NC3=CC=CC(=C3)C#C)OCCOC"
ASPIRIN_SMILES = "CC(=O)OC1=CC=CC=C1C(=O)O"
BENZENE_SMILES = "c1ccccc1"
SALTY_ASPIRIN_SMILES = "CC(=O)OC1=CC=CC=C1C(=O)[O-].[Na+]"


@pytest.fixture(scope="module")
def inference_service() -> BioactivityInferenceService:
    return BioactivityInferenceService()


@pytest.fixture(scope="module")
def prediction_service(
    inference_service: BioactivityInferenceService,
) -> CandidatePredictionService:
    return CandidatePredictionService(inference_service=inference_service, max_batch_size=10)


def test_automatic_ranking_directions_all_three_modes(
    prediction_service: CandidatePredictionService,
) -> None:
    candidates = [
        {"compound_id": "CMPD_BENZENE", "smiles": BENZENE_SMILES},
        {"compound_id": "CMPD_ERLOTINIB", "smiles": ERLOTINIB_SMILES},
        {"compound_id": "CMPD_ASPIRIN", "smiles": ASPIRIN_SMILES},
    ]

    # 1. predicted_pIC50: descending
    res_pic50 = prediction_service.predict_and_rank(
        candidates,
        reference_smiles=ERLOTINIB_SMILES,
        sort_by="predicted_pIC50",
    )
    assert res_pic50.summary.sort_direction == "descending"
    p_vals = [r.predicted_pIC50 for r in res_pic50.results]
    assert p_vals == sorted(p_vals, reverse=True)
    assert [r.rank for r in res_pic50.results] == [1, 2, 3]

    # 2. tanimoto_similarity: descending
    res_sim = prediction_service.predict_and_rank(
        candidates,
        reference_smiles=ERLOTINIB_SMILES,
        sort_by="tanimoto_similarity",
    )
    assert res_sim.summary.sort_direction == "descending"
    s_vals = [r.tanimoto_similarity_to_reference for r in res_sim.results]
    assert s_vals == sorted(s_vals, reverse=True)
    assert res_sim.results[0].compound_id == "CMPD_ERLOTINIB"
    assert res_sim.results[0].tanimoto_similarity_to_reference == pytest.approx(1.0)

    # 3. ad_distance: ascending
    res_ad = prediction_service.predict_and_rank(
        candidates,
        reference_smiles=ERLOTINIB_SMILES,
        sort_by="ad_distance",
    )
    assert res_ad.summary.sort_direction == "ascending"
    d_vals = [r.ad_distance for r in res_ad.results]
    assert d_vals == sorted(d_vals)


@pytest.mark.parametrize("sort_by", ["predicted_pIC50", "tanimoto_similarity", "ad_distance"])
def test_mixed_direction_tie_breaking_all_modes(
    prediction_service: CandidatePredictionService,
    sort_by: str,
) -> None:
    """
    Identical standardized molecules produce identical predicted_pIC50,
    tanimoto_similarity, and ad_distance. Ties must ALWAYS sort by
    compound_id ascending, then input_index ascending, regardless of primary direction.
    """
    candidates = [
        {"compound_id": "CID_B", "smiles": ASPIRIN_SMILES},         # input_index 0
        {"compound_id": "CID_A", "smiles": SALTY_ASPIRIN_SMILES},   # input_index 1 (same parent)
        {"compound_id": "CID_A", "smiles": ASPIRIN_SMILES},         # input_index 2
        {"compound_id": None, "smiles": ASPIRIN_SMILES},            # input_index 3 ("" < "CID_A")
    ]
    res = prediction_service.predict_and_rank(
        candidates,
        reference_smiles=ERLOTINIB_SMILES,
        sort_by=sort_by,  # type: ignore[arg-type]
    )
    ordered_pairs = [(r.compound_id, r.input_index) for r in res.results]
    assert ordered_pairs == [
        (None, 3),
        ("CID_A", 1),
        ("CID_A", 2),
        ("CID_B", 0),
    ]
    assert [r.rank for r in res.results] == [1, 2, 3, 4]


def test_input_index_generated_internally_and_ignores_client_value(
    prediction_service: CandidatePredictionService,
) -> None:
    candidates = [
        {"compound_id": "FIRST", "smiles": BENZENE_SMILES, "input_index": 999},
        {"compound_id": "SECOND", "smiles": ASPIRIN_SMILES, "input_index": 0},
    ]
    res = prediction_service.predict_and_rank(candidates, sort_by="predicted_pIC50")
    by_id = {r.compound_id: r.input_index for r in res.results}
    assert by_id == {"FIRST": 0, "SECOND": 1}


def test_mixed_valid_invalid_batch_excludes_failed_from_ranking(
    prediction_service: CandidatePredictionService,
) -> None:
    candidates = [
        {"compound_id": "BAD_1", "smiles": "not_a_smiles"},
        {"compound_id": "GOOD_1", "smiles": ERLOTINIB_SMILES},
        {"compound_id": "BAD_2", "smiles": "   "},
        {"compound_id": "GOOD_2", "smiles": BENZENE_SMILES},
    ]
    res = prediction_service.predict_and_rank(
        candidates,
        reference_smiles=ERLOTINIB_SMILES,
        sort_by="predicted_pIC50",
    )
    assert res.summary.total_submitted == 4
    assert res.summary.succeeded == 2
    assert res.summary.failed == 2

    succeeded = [r for r in res.results if r.status == "SUCCESS"]
    failed = [r for r in res.results if r.status == "FAILED"]
    assert [r.rank for r in succeeded] == [1, 2]
    assert [r.input_index for r in failed] == [0, 2]
    assert [r.original_smiles for r in failed] == ["not_a_smiles", "   "]

    for row in failed:
        assert row.rank is None
        assert row.predicted_pIC50 is None
        assert row.estimated_ic50_nM is None
        assert row.reference_smiles is None
        assert row.tanimoto_similarity_to_reference is None
        assert row.ad_distance is None
        assert row.ad_status is None
        assert row.ensemble_disagreement is None
        assert row.error_message


def test_reference_optionality_and_independence_from_predictions(
    prediction_service: CandidatePredictionService,
) -> None:
    candidates = [{"compound_id": "ASP", "smiles": ASPIRIN_SMILES}]

    no_ref = prediction_service.predict_and_rank(candidates, reference_smiles=None)
    assert no_ref.summary.reference_supplied is False
    assert no_ref.results[0].reference_smiles is None
    assert no_ref.results[0].tanimoto_similarity_to_reference is None

    ref_a = prediction_service.predict_and_rank(candidates, reference_smiles=ERLOTINIB_SMILES)
    ref_b = prediction_service.predict_and_rank(candidates, reference_smiles=ASPIRIN_SMILES)

    assert ref_a.results[0].tanimoto_similarity_to_reference != pytest.approx(
        ref_b.results[0].tanimoto_similarity_to_reference
    )
    assert ref_b.results[0].tanimoto_similarity_to_reference == pytest.approx(1.0)
    # Changing reference must NOT alter predicted pIC50, AD distance, or disagreement
    assert no_ref.results[0].predicted_pIC50 == pytest.approx(ref_a.results[0].predicted_pIC50)
    assert ref_a.results[0].predicted_pIC50 == pytest.approx(ref_b.results[0].predicted_pIC50)
    assert ref_a.results[0].ad_distance == pytest.approx(ref_b.results[0].ad_distance)
    assert ref_a.results[0].ensemble_disagreement == pytest.approx(
        ref_b.results[0].ensemble_disagreement
    )


def test_request_level_validation_and_batch_limit_before_prediction(
    inference_service: BioactivityInferenceService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    original_predict = inference_service.predict_smiles

    def tracked_predict(smiles: str, target_id: str = "egfr"):
        nonlocal calls
        calls += 1
        return original_predict(smiles, target_id=target_id)

    monkeypatch.setattr(inference_service, "predict_smiles", tracked_predict)
    svc = CandidatePredictionService(inference_service=inference_service, max_batch_size=3)

    # Above limit -> rejected before any predict_smiles call
    with pytest.raises(BatchSizeLimitExceededError):
        svc.predict_and_rank(
            [{"smiles": BENZENE_SMILES} for _ in range(4)],
        )
    assert calls == 0

    # Invalid reference_smiles -> rejected before any predict_smiles call
    with pytest.raises(InvalidReferenceSmilesError):
        svc.predict_and_rank(
            [{"smiles": BENZENE_SMILES}],
            reference_smiles="INVALID_REF",
        )
    assert calls == 0

    # sort_by="tanimoto_similarity" without reference_smiles -> rejected before prediction
    with pytest.raises(MissingReferenceForSortError):
        svc.predict_and_rank(
            [{"smiles": BENZENE_SMILES}],
            reference_smiles=None,
            sort_by="tanimoto_similarity",
        )
    assert calls == 0

    # Unsupported target & invalid sort field -> rejected before prediction
    with pytest.raises(UnsupportedTargetError):
        svc.predict_and_rank([{"smiles": BENZENE_SMILES}], target_id="cdk2")
    with pytest.raises(InvalidSortFieldError):
        svc.predict_and_rank([{"smiles": BENZENE_SMILES}], sort_by="bad_field")  # type: ignore[arg-type]
    assert calls == 0

    # At limit (3 == max_batch_size) -> succeeds
    ok = svc.predict_and_rank([{"smiles": BENZENE_SMILES} for _ in range(3)])
    assert ok.summary.total_submitted == 3
    assert ok.summary.succeeded == 3
    assert calls == 3


def test_scientific_safeguards_and_provenance(
    prediction_service: CandidatePredictionService,
) -> None:
    res = prediction_service.predict_and_rank(
        [{"compound_id": "ERL", "smiles": ERLOTINIB_SMILES}],
    )
    row = res.results[0]
    assert row.is_experimental_measurement is False
    assert row.model_artifact_sha256 == APPROVED_MODEL_SHA256
    assert row.manifest_sha256 == APPROVED_MANIFEST_SHA256
    assert row.disagreement_interpretation_note is not None
    assert "NOT calibrated" in row.disagreement_interpretation_note
    assert res.summary.model_artifact_sha256 == APPROVED_MODEL_SHA256
    assert res.summary.manifest_sha256 == APPROVED_MANIFEST_SHA256


def test_empty_batch_returns_zero_counts_and_empty_results(
    prediction_service: CandidatePredictionService,
) -> None:
    res = prediction_service.predict_and_rank(
        [],
        reference_smiles=ERLOTINIB_SMILES,
        sort_by="predicted_pIC50",
    )
    assert res.summary.total_submitted == 0
    assert res.summary.succeeded == 0
    assert res.summary.failed == 0
    assert res.summary.in_domain == 0
    assert res.summary.borderline == 0
    assert res.summary.out_of_domain == 0
    assert res.summary.reference_supplied is True
    assert res.results == []


def test_all_invalid_batch_preserves_order_and_fabricates_nothing(
    prediction_service: CandidatePredictionService,
) -> None:
    candidates = [
        {"compound_id": "Z_BAD", "smiles": "invalid_1"},
        {"compound_id": "A_BAD", "smiles": ""},
        {"compound_id": None, "smiles": "C1CCC"},
    ]
    res = prediction_service.predict_and_rank(
        candidates,
        reference_smiles=ERLOTINIB_SMILES,
        sort_by="predicted_pIC50",
    )
    assert res.summary.total_submitted == 3
    assert res.summary.succeeded == 0
    assert res.summary.failed == 3
    assert res.summary.in_domain == 0
    assert res.summary.borderline == 0
    assert res.summary.out_of_domain == 0
    assert len(res.results) == 3

    # Deterministic input_index order preserved (not re-sorted by compound_id)
    assert [r.input_index for r in res.results] == [0, 1, 2]
    assert [r.compound_id for r in res.results] == ["Z_BAD", "A_BAD", None]
    assert [r.original_smiles for r in res.results] == ["invalid_1", "", "C1CCC"]

    for row in res.results:
        assert row.status == "FAILED"
        assert row.rank is None
        assert row.canonical_smiles is None
        assert row.standardized_smiles is None
        assert row.predicted_pIC50 is None
        assert row.estimated_ic50_nM is None
        assert row.reference_smiles is None
        assert row.tanimoto_similarity_to_reference is None
        assert row.ad_distance is None
        assert row.ad_status is None
        assert row.ensemble_disagreement is None
        assert row.disagreement_interpretation_note is None
        assert row.error_message


def test_integrity_failure_fails_closed(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    tampered_model = tmp_path / "tampered_model.joblib"
    shutil.copy2(repo_root / "models" / "final_rf_model.joblib", tampered_model)
    with open(tampered_model, "ab") as f:
        f.write(b"\x00")

    with pytest.raises(ModelIntegrityError):
        bad_inf = BioactivityInferenceService(model_path=tampered_model)
        CandidatePredictionService(inference_service=bad_inf)


# ---------------------------------------------------------------------------
# Plan 5.2 — CSV Ingestion, Export Formatting & Chunked Dataset Execution
# ---------------------------------------------------------------------------


def test_parse_candidate_csv_validation_and_id_precedence() -> None:
    # Deterministic compound_id > id > molecule_chembl_id precedence + UTF-8-SIG BOM
    csv_bytes = (
        "\ufeffcompound_id,id,molecule_chembl_id,smiles\n"
        "CID_1,ID_1,CHEMBL1,c1ccccc1\n"
        " ,ID_2,CHEMBL2,CC(=O)O\n"
        ",,CHEMBL3,CCO\n"
        ",,,  c1ccccc1  \n"
    ).encode("utf-8")

    parsed = parse_candidate_csv(csv_bytes)
    assert len(parsed) == 4
    assert [c.compound_id for c in parsed] == ["CID_1", "ID_2", "CHEMBL3", None]
    assert [c.input_index for c in parsed] == [0, 1, 2, 3]
    # Exact original_smiles preserved (including leading/trailing whitespace)
    assert parsed[3].smiles == "  c1ccccc1  "

    # Empty, invalid UTF-8, missing smiles header, malformed CSV
    with pytest.raises(CsvValidationError):
        parse_candidate_csv(b"")
    with pytest.raises(CsvValidationError):
        parse_candidate_csv(b"   \n  ")
    with pytest.raises(CsvValidationError):
        parse_candidate_csv(b"\xff\xfe\x00\x00")
    with pytest.raises(CsvValidationError):
        parse_candidate_csv(b"compound_id,name\n1,aspirin\n")
    with pytest.raises(CsvValidationError):
        parse_candidate_csv(b"compound_id,smiles\n1,c1ccccc1,extra_col\n")

    # Size limits
    with pytest.raises(CsvSizeLimitError) as exc_file:
        parse_candidate_csv(b"smiles\nc1ccccc1\n", max_file_size_bytes=5)
    assert exc_file.value.limit_type == "file_size"

    with pytest.raises(CsvSizeLimitError) as exc_batch:
        parse_candidate_csv(b"smiles\nC\nCC\nCCC\n", max_batch_size=2)
    assert exc_batch.value.limit_type == "batch_size"


def test_format_predictions_csv_preserves_failures_and_sanitizes_export_only(
    prediction_service: CandidatePredictionService,
) -> None:
    dangerous_ref = "=CMD('calc')"
    # Note: invalid SMILES starting with formula triggers (=, +, -, @, \t, \r)
    candidates = [
        {"compound_id": "=SUM(A1:A2)", "smiles": ERLOTINIB_SMILES},
        {"compound_id": "+123", "smiles": "-INVALID_SMILES"},
        {"compound_id": "@evil", "smiles": "\tBAD"},
        {"compound_id": "NORMAL", "smiles": "\rBAD"},
    ]
    # First test with valid reference, then verify formula-injection on reference_smiles via model_copy
    res = prediction_service.predict_and_rank(
        candidates,
        reference_smiles=ERLOTINIB_SMILES,
        sort_by="predicted_pIC50",
    )
    # Inject a formula-prefixed reference_smiles on a copy to verify export-only sanitization
    patched_results = [
        r.model_copy(update={"reference_smiles": dangerous_ref}) if r.status == "SUCCESS" else r
        for r in res.results
    ]
    patched_batch = res.model_copy(update={"results": patched_results})

    csv_text = format_predictions_csv(patched_batch)
    parsed_rows = list(csv.reader(io.StringIO(csv_text)))
    assert parsed_rows[0] == EXPORT_CSV_COLUMNS
    assert len(parsed_rows) == 5  # 1 header + 1 SUCCESS + 3 FAILED

    col_idx = {name: i for i, name in enumerate(EXPORT_CSV_COLUMNS)}
    succ_row = parsed_rows[1]
    assert succ_row[col_idx["status"]] == "SUCCESS"
    assert succ_row[col_idx["rank"]] == "1"
    assert succ_row[col_idx["compound_id"]] == "'=SUM(A1:A2)"
    assert succ_row[col_idx["reference_smiles"]] == f"'{dangerous_ref}"

    for fail_row in parsed_rows[2:]:
        assert fail_row[col_idx["status"]] == "FAILED"
        assert fail_row[col_idx["rank"]] == ""
        assert fail_row[col_idx["predicted_pIC50"]] == ""
        assert fail_row[col_idx["estimated_ic50_nM"]] == ""
        assert fail_row[col_idx["ad_distance"]] == ""
        assert fail_row[col_idx["tanimoto_similarity_to_reference"]] == ""
        assert fail_row[col_idx["ensemble_disagreement"]] == ""
        assert fail_row[col_idx["error_message"]] != ""

    assert parsed_rows[2][col_idx["compound_id"]] == "'+123"
    assert parsed_rows[2][col_idx["original_smiles"]] == "'-INVALID_SMILES"
    assert parsed_rows[3][col_idx["compound_id"]] == "'@evil"
    assert parsed_rows[3][col_idx["original_smiles"]] == "'\tBAD"
    assert parsed_rows[4][col_idx["original_smiles"]] == "'\rBAD"

    # In-memory original_smiles remains string-for-string unchanged
    assert res.results[1].original_smiles == "-INVALID_SMILES"
    assert res.results[2].original_smiles == "\tBAD"
    assert res.results[3].original_smiles == "\rBAD"


@pytest.mark.parametrize("sort_by", ["predicted_pIC50", "tanimoto_similarity", "ad_distance"])
def test_predict_csv_in_chunks_matches_unchunked_global_ranking(
    inference_service: BioactivityInferenceService,
    sort_by: str,
) -> None:
    csv_payload = (
        "compound_id,smiles\n"
        f"CID_B,{ASPIRIN_SMILES}\n"          # index 0 (chunk 0)
        f"BAD_0,not_valid_0\n"              # index 1 (chunk 0)
        f"CID_A,{SALTY_ASPIRIN_SMILES}\n"    # index 2 (chunk 1 - ties with index 0 & 4)
        f"ERL,{ERLOTINIB_SMILES}\n"         # index 3 (chunk 1)
        f"CID_A,{ASPIRIN_SMILES}\n"          # index 4 (chunk 2)
        f"BAD_1,not_valid_1\n"              # index 5 (chunk 2)
        f"BENZ,{BENZENE_SMILES}\n"           # index 6 (chunk 3)
    )
    chunked_service = CandidatePredictionService(
        inference_service=inference_service,
        max_batch_size=3,
    )
    unchunked_service = CandidatePredictionService(
        inference_service=inference_service,
        max_batch_size=100,
    )

    chunked_res = predict_csv_in_chunks(
        csv_payload,
        chunked_service,
        reference_smiles=ERLOTINIB_SMILES,
        sort_by=sort_by,  # type: ignore[arg-type]
        chunk_size=2,
    )
    unchunked_candidates = parse_candidate_csv(csv_payload)
    unchunked_res = unchunked_service.predict_and_rank(
        unchunked_candidates,
        reference_smiles=ERLOTINIB_SMILES,
        sort_by=sort_by,  # type: ignore[arg-type]
    )

    assert chunked_res.summary == unchunked_res.summary
    assert len(chunked_res.results) == len(unchunked_res.results) == 7
    for c_row, u_row in zip(chunked_res.results, unchunked_res.results):
        assert c_row.rank == u_row.rank
        assert c_row.input_index == u_row.input_index
        assert c_row.compound_id == u_row.compound_id
        assert c_row.original_smiles == u_row.original_smiles
        assert c_row.status == u_row.status
        assert c_row.predicted_pIC50 == pytest.approx(u_row.predicted_pIC50)
        assert c_row.ad_distance == pytest.approx(u_row.ad_distance)
        assert c_row.tanimoto_similarity_to_reference == pytest.approx(
            u_row.tanimoto_similarity_to_reference
        )

    # Plan 5.1 max_batch_size=1_000 default remains unchanged
    assert CandidatePredictionService(inference_service=inference_service).max_batch_size == 1_000


def test_t001_egfr_csv_full_row_count_and_repeatable_chunked_execution(
    inference_service: BioactivityInferenceService,
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    t001_path = repo_root / "data" / "raw" / "egfr" / "EGFR_compounds.csv"

    # Full 5,568-row T001 CSV parses without silently dropping any rows
    all_rows = parse_candidate_csv(
        t001_path.read_bytes(),
        max_file_size_bytes=None,
        max_batch_size=None,
    )
    assert len(all_rows) == 5568
    assert all_rows[0].compound_id is not None

    # Take first 25 raw CSV lines (header + 24 records) to verify repeatable multi-chunk execution
    lines = t001_path.read_text(encoding="utf-8").splitlines()[:25]
    sample_csv = "\n".join(lines) + "\n"

    svc = CandidatePredictionService(inference_service=inference_service, max_batch_size=10)
    run_1 = predict_csv_in_chunks(sample_csv, svc, chunk_size=10)
    run_2 = predict_csv_in_chunks(sample_csv, svc, chunk_size=10)

    assert run_1.summary.total_submitted == 24
    assert run_1.summary == run_2.summary
    assert format_predictions_csv(run_1) == format_predictions_csv(run_2)
