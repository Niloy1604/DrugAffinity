"""
Unit and service tests for Candidate Compound Prediction Service & Ranker (Plan 5.1).

Uses real frozen BioactivityInferenceService for scientific parity checks and
isolated temporary files for fail-closed integrity tests. Never calls .fit() and
never modifies frozen Phase 4.4 artifacts.
"""

from pathlib import Path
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
