"""
Phase 1 Generative Molecular Design & Multi-Objective Pareto Service.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence

from pydantic import BaseModel, Field

from backend.assessment.safety_gate import MultiDimensionalAssessmentService
from backend.generative.generator import RdkitEvolutionaryGenerator
from backend.generative.pareto import ParetoObjectiveVector, assign_pareto_fronts
from backend.generative.smiles_rnn import NumpySmilesGRUSampler
from backend.ml.inference import BioactivityInferenceService
from backend.preprocessing.cleaner import MolecularCleaner, StandardizationStatus
from backend.screening.dataset_loader import EgfrDatasetLoader
from backend.screening.target_resolver import TargetResolver

GeneratorMode = Literal["auto", "neural_gru", "rdkit_evolutionary"]


class GeneratedCandidateResult(BaseModel):
    """Single generated candidate with novelty, multi-objective metrics, and Pareto front."""

    pareto_front: int
    pareto_front_label: str
    tradeoff_note: str
    source_generator: Literal["neural_gru", "rdkit_evolutionary"]
    standardized_smiles: str
    structure_hash: str
    novel_vs_t001: bool

    # Objective values
    predicted_pIC50: float
    estimated_ic50_nM: float
    ad_status: str
    ensemble_disagreement: float
    aqsoldb_logS: Optional[float] = None
    caco2_logPapp: Optional[float] = None
    herg_risk_probability: Optional[float] = None
    ames_risk_probability: Optional[float] = None
    qed: float
    toxicity_gate_status: str
    admet_developability_state: str

    # Governance
    prioritization_type: Literal["EXPLORATORY_PARETO_FRONTIER"] = "EXPLORATORY_PARETO_FRONTIER"
    preclinical_suitability_status: Literal["NOT_ESTIMABLE"] = "NOT_ESTIMABLE"
    preclinical_suitability_probability: None = None


class GenerativeDesignResult(BaseModel):
    """Complete Phase 1 generative design & Pareto prioritization response."""

    target_id: str
    target_chembl_id: str
    generator_used: Literal["neural_gru", "rdkit_evolutionary"]
    n_sampled_raw: int
    n_valid_unique: int
    n_novel_vs_t001: int
    pareto_front_counts: Dict[str, int] = Field(default_factory=dict)
    candidates: List[GeneratedCandidateResult] = Field(default_factory=list)
    prioritization_type: Literal["EXPLORATORY_PARETO_FRONTIER"] = "EXPLORATORY_PARETO_FRONTIER"
    preclinical_suitability_status: Literal["NOT_ESTIMABLE"] = "NOT_ESTIMABLE"
    preclinical_suitability_probability: None = None


class GenerativeDesignService:
    """Coordinates SMILES generation, T001 novelty filtering, assessment, and Pareto sorting."""

    def __init__(self, *, workspace_root: Optional[Path] = None) -> None:
        self._root = (workspace_root or Path(__file__).resolve().parent.parent.parent).resolve()
        self._resolver = TargetResolver()
        self._inference = BioactivityInferenceService(workspace_root=self._root)
        self._dataset_loader = EgfrDatasetLoader()
        self._assessment = MultiDimensionalAssessmentService(
            models_dir=self._root / "models" / "assessment"
        )
        self._cleaner = MolecularCleaner(
            strip_salts=True,
            neutralize_charges=True,
            preserve_stereochemistry=True,
        )
        self._evo_gen = RdkitEvolutionaryGenerator()

    def _neural_paths(self) -> tuple[Path, Path]:
        gen_dir = self._root / "models" / "generative"
        return gen_dir / "egfr_smiles_gru.npz", gen_dir / "egfr_smiles_vocab.json"

    def is_neural_model_available(self) -> bool:
        w_path, v_path = self._neural_paths()
        return w_path.exists() and v_path.exists()

    def design_candidates(
        self,
        *,
        target_name: str = "egfr",
        n_candidates: int = 20,
        mode: GeneratorMode = "auto",
        seed_smiles: Optional[Sequence[str]] = None,
        scaffold_smiles: Optional[str] = None,
        novel_only: bool = True,
        temperature: float = 0.9,
        seed: int = 42,
    ) -> GenerativeDesignResult:
        model_status = self._inference.get_model_status()
        target_meta = self._resolver.resolve(
            target_name,
            model_artifact_sha256=model_status["model_artifact_sha256"],
            manifest_sha256=model_status["manifest_sha256"],
        )

        use_neural = mode == "neural_gru" or (mode == "auto" and self.is_neural_model_available())
        if use_neural:
            w_path, v_path = self._neural_paths()
            if not (w_path.exists() and v_path.exists()):
                raise FileNotFoundError(
                    "Kaggle-trained neural generative model not found at models/generative/egfr_smiles_gru.npz"
                )
            sampler = NumpySmilesGRUSampler(w_path, v_path)
            raw_smiles = sampler.sample(
                n_samples=max(n_candidates * 3, 30),
                temperature=temperature,
                seed=seed,
                prefix_smiles=scaffold_smiles,
            )
            used_mode: Literal["neural_gru", "rdkit_evolutionary"] = "neural_gru"
        else:
            raw_smiles = self._evo_gen.generate(
                n_candidates=max(n_candidates * 2, 24),
                seed_smiles=seed_smiles,
                scaffold_smiles=scaffold_smiles,
                seed=seed,
            )
            used_mode = "rdkit_evolutionary"

        historical_hashes = self._dataset_loader.all_historical_hashes
        seen_hashes: set[str] = set()
        accepted: List[dict] = []

        for raw in raw_smiles:
            cleaned = self._cleaner.clean_smiles(raw)
            if (
                cleaned.status
                in (
                    StandardizationStatus.FAILED_INVALID_SMILES,
                    StandardizationStatus.FAILED_VALENCE_ERROR,
                )
                or not cleaned.standardized_smiles
                or not cleaned.structure_hash
            ):
                continue
            sh = cleaned.structure_hash
            if sh in seen_hashes:
                continue
            seen_hashes.add(sh)

            is_novel = sh not in historical_hashes
            if novel_only and not is_novel:
                continue

            accepted.append(
                {
                    "smiles": cleaned.standardized_smiles,
                    "structure_hash": sh,
                    "novel_vs_t001": is_novel,
                }
            )
            if len(accepted) >= n_candidates:
                break

        pareto_vectors: List[ParetoObjectiveVector] = []
        enriched: List[dict] = []
        for item in accepted:
            smi = item["smiles"]
            sh = item["structure_hash"]
            pred = self._inference.predict_smiles(smi, target_id=target_meta.target_id)
            assess = self._assessment.assess_compound(standardized_smiles=smi, structure_hash=sh)

            aq_val: Optional[float] = None
            caco_val: Optional[float] = None
            herg_p: Optional[float] = None
            ames_p: Optional[float] = None

            for ep in assess.admet_developability.endpoints:
                if ep.endpoint_id == "AqSolDB_aqueous_solubility":
                    aq_val = ep.predicted_value
                elif ep.endpoint_id == "Caco2_permeability":
                    caco_val = ep.predicted_value
            for ep in assess.mandatory_toxicity:
                if ep.endpoint_id == "hERG_channel_blockade":
                    herg_p = ep.predicted_probability
                elif ep.endpoint_id == "Ames_mutagenicity":
                    ames_p = ep.predicted_probability

            pareto_vectors.append(
                ParetoObjectiveVector(
                    structure_hash=sh,
                    predicted_pIC50=float(pred.predicted_pIC50),
                    aqsoldb_logS=aq_val,
                    caco2_logPapp=caco_val,
                    herg_risk_probability=herg_p,
                    ames_risk_probability=ames_p,
                    qed=float(assess.molecular_properties.qed),
                )
            )
            enriched.append(
                {
                    **item,
                    "pred": pred,
                    "assess": assess,
                    "aq_val": aq_val,
                    "caco_val": caco_val,
                    "herg_p": herg_p,
                    "ames_p": ames_p,
                }
            )

        fronts = assign_pareto_fronts(pareto_vectors)
        results: List[GeneratedCandidateResult] = []
        front_counts: Dict[str, int] = {}

        for row in enriched:
            sh = row["structure_hash"]
            f_num, f_label, f_note = fronts[sh]
            front_counts[f_label] = front_counts.get(f_label, 0) + 1
            pred = row["pred"]
            assess = row["assess"]
            results.append(
                GeneratedCandidateResult(
                    pareto_front=f_num,
                    pareto_front_label=f_label,
                    tradeoff_note=f_note,
                    source_generator=used_mode,
                    standardized_smiles=row["smiles"],
                    structure_hash=sh,
                    novel_vs_t001=row["novel_vs_t001"],
                    predicted_pIC50=float(pred.predicted_pIC50),
                    estimated_ic50_nM=float(pred.estimated_ic50_nM),
                    ad_status=pred.ad_status,
                    ensemble_disagreement=float(pred.ensemble_disagreement),
                    aqsoldb_logS=row["aq_val"],
                    caco2_logPapp=row["caco_val"],
                    herg_risk_probability=row["herg_p"],
                    ames_risk_probability=row["ames_p"],
                    qed=float(assess.molecular_properties.qed),
                    toxicity_gate_status=assess.toxicity_gate_status,
                    admet_developability_state=assess.admet_developability.developability_state,
                )
            )

        results.sort(key=lambda r: (r.pareto_front, -r.predicted_pIC50, r.structure_hash))
        return GenerativeDesignResult(
            target_id=target_meta.target_id,
            target_chembl_id=target_meta.chembl_id,
            generator_used=used_mode,
            n_sampled_raw=len(raw_smiles),
            n_valid_unique=len(accepted),
            n_novel_vs_t001=sum(1 for r in results if r.novel_vs_t001),
            pareto_front_counts=front_counts,
            candidates=results,
        )
