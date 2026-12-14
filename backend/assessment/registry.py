"""Endpoint Registry for Plan 6.3 v2.0.8 (21 Curated External Endpoints + EGFR Classifier)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple

EndpointCategory = Literal[
    "TOXICITY_MANDATORY",
    "TOXICITY_TOX21",
    "ADMET_DEVELOPABILITY",
    "EGFR_BIOACTIVITY",
]
TaskType = Literal["binary", "regression"]
OperationalStatus = Literal[
    "RETAIN_PROMOTED",
    "INFORMATIONAL_REVIEW_ONLY",
    "EXPERIMENTAL_LOOKUP_ONLY",
]


@dataclass(frozen=True)
class EndpointSpec:
    """Authoritative specification and per-split sample-size gates for a single endpoint."""

    endpoint_id: str
    dataset_name: str
    curated_filename: Optional[str]
    category: EndpointCategory
    task_type: TaskType
    units: str
    label_definition: str
    species_filter: Optional[str] = None
    biological_note: str = ""
    min_train_total: int = 300
    min_train_minority: Optional[int] = 30
    min_cal_total: int = 100
    min_cal_minority: Optional[int] = 15
    min_test_total: int = 100
    min_test_minority: Optional[int] = 15


_TOX21_NOTE = (
    "In vitro pathway perturbation / cellular stress-response assay only. "
    "An active label must NOT be interpreted as confirmed in vivo toxicity, "
    "clinical harm, or automatic safety exclusion."
)

_TOX21_ASSAYS: Tuple[Tuple[str, str], ...] = (
    ("Tox21_NR-AR", "Androgen receptor (full-length) in vitro pathway assay"),
    ("Tox21_NR-AR-LBD", "Androgen receptor ligand-binding domain in vitro assay"),
    ("Tox21_NR-AhR", "Aryl hydrocarbon receptor in vitro pathway assay"),
    ("Tox21_NR-Aromatase", "Aromatase inhibition in vitro pathway assay"),
    ("Tox21_NR-ER", "Estrogen receptor (full-length) in vitro pathway assay"),
    ("Tox21_NR-ER-LBD", "Estrogen receptor ligand-binding domain in vitro assay"),
    ("Tox21_NR-PPAR-gamma", "PPAR-gamma nuclear receptor in vitro pathway assay"),
    ("Tox21_SR-ARE", "Antioxidant response element oxidative stress in vitro assay"),
    ("Tox21_SR-ATAD5", "ATAD5 genotoxic stress-response in vitro assay"),
    ("Tox21_SR-HSE", "Heat-shock response element cellular stress in vitro assay"),
    ("Tox21_SR-MMP", "Mitochondrial membrane potential disruption in vitro assay"),
    ("Tox21_SR-p53", "p53 DNA-damage stress-response in vitro assay"),
)


def _build_registry() -> Dict[str, EndpointSpec]:
    specs: list[EndpointSpec] = [
        # 4 Mandatory Preclinical Safety Endpoints
        EndpointSpec(
            endpoint_id="hERG_channel_blockade",
            dataset_name="herg_karim",
            curated_filename="herg_karim_curated.csv",
            category="TOXICITY_MANDATORY",
            task_type="binary",
            units="binary_label",
            label_definition="1=blocker (IC50<=10uM), 0=non-blocker",
            biological_note="Cardiac hERG potassium channel blockade liability.",
        ),
        EndpointSpec(
            endpoint_id="Ames_mutagenicity",
            dataset_name="ames",
            curated_filename="ames_curated.csv",
            category="TOXICITY_MANDATORY",
            task_type="binary",
            units="binary_label",
            label_definition="1=mutagenic, 0=non-mutagenic",
            biological_note="Bacterial reverse-mutation (Ames) mutagenicity.",
        ),
        EndpointSpec(
            endpoint_id="DILI_hepatotoxicity",
            dataset_name="dili",
            curated_filename="dili_curated.csv",
            category="TOXICITY_MANDATORY",
            task_type="binary",
            units="binary_label",
            label_definition="1=DILI positive, 0=DILI negative",
            biological_note=(
                "Drug-induced liver injury. Dataset contains 474 unique structures (<500 min "
                "across 3-way split); model promotion is infeasible under v2.0.8 gates."
            ),
        ),
        EndpointSpec(
            endpoint_id="ClinTox_CT_TOX",
            dataset_name="clintox",
            curated_filename="clintox_curated.csv",
            category="TOXICITY_MANDATORY",
            task_type="binary",
            units="binary_label",
            label_definition="1=clinical trial toxicity failure, 0=no CT toxicity",
            biological_note=(
                "Clinical trial toxicity failure (imbalanced ~7.6% positive). Promotion depends on "
                "clean unique positive counts >=30 / >=15 / >=15 across train / cal / test splits."
            ),
        ),
        # 5 ADMET Developability Endpoints
        EndpointSpec(
            endpoint_id="AqSolDB_aqueous_solubility",
            dataset_name="solubility_aqsoldb",
            curated_filename="solubility_aqsoldb_curated.csv",
            category="ADMET_DEVELOPABILITY",
            task_type="regression",
            units="logS (log mol/L)",
            label_definition="continuous aqueous solubility",
            min_train_minority=None,
            min_cal_minority=None,
            min_test_minority=None,
        ),
        EndpointSpec(
            endpoint_id="Caco2_permeability",
            dataset_name="caco2_wang",
            curated_filename="caco2_wang_curated.csv",
            category="ADMET_DEVELOPABILITY",
            task_type="regression",
            units="logPapp (cm/s)",
            label_definition="continuous Caco-2 permeability",
            min_train_minority=None,
            min_cal_minority=None,
            min_test_minority=None,
        ),
        EndpointSpec(
            endpoint_id="PPBR_plasma_protein_binding",
            dataset_name="ppbr_az",
            curated_filename="ppbr_az_curated.csv",
            category="ADMET_DEVELOPABILITY",
            task_type="regression",
            units="% bound",
            label_definition="continuous % plasma protein binding",
            species_filter="Species=Homo sapiens",
            biological_note=(
                "Human-only subset (Species=Homo sapiens) used for human modeling; "
                "non-human animal observations preserved separately in experimental lookups."
            ),
            min_train_minority=None,
            min_cal_minority=None,
            min_test_minority=None,
        ),
        EndpointSpec(
            endpoint_id="Clearance_hepatocyte",
            dataset_name="clearance_hepatocyte_az",
            curated_filename="clearance_hepatocyte_az_curated.csv",
            category="ADMET_DEVELOPABILITY",
            task_type="regression",
            units="uL/min/10^6 cells",
            label_definition="continuous hepatocyte intrinsic clearance",
            biological_note="AstraZeneca human hepatocyte intrinsic clearance benchmark.",
            min_train_minority=None,
            min_cal_minority=None,
            min_test_minority=None,
        ),
        EndpointSpec(
            endpoint_id="Clearance_microsome",
            dataset_name="clearance_microsome_az",
            curated_filename="clearance_microsome_az_curated.csv",
            category="ADMET_DEVELOPABILITY",
            task_type="regression",
            units="uL/min/mg",
            label_definition="continuous microsomal intrinsic clearance",
            biological_note="AstraZeneca human liver microsome intrinsic clearance benchmark.",
            min_train_minority=None,
            min_cal_minority=None,
            min_test_minority=None,
        ),
        # Optional EGFR Operational Activity Classifier (OUTER_TRAIN only)
        EndpointSpec(
            endpoint_id="EGFR_bioactivity_pIC50_ge_6",
            dataset_name="egfr_t001_outer_train",
            curated_filename=None,
            category="EGFR_BIOACTIVITY",
            task_type="binary",
            units="binary_label",
            label_definition="1=(pIC50 >= 6.0, IC50 <= 1 uM), 0=(pIC50 < 6.0)",
            biological_note=(
                "Operational EGFR activity threshold classifier trained and calibrated strictly "
                "within OUTER_TRAIN; evaluated independently on OUTER_TEST."
            ),
        ),
    ]

    for ep_id, desc in _TOX21_ASSAYS:
        specs.append(
            EndpointSpec(
                endpoint_id=ep_id,
                dataset_name="tox21",
                curated_filename="tox21_curated.csv",
                category="TOXICITY_TOX21",
                task_type="binary",
                units="binary_label",
                label_definition="1=active, 0=inactive",
                biological_note=f"{desc}. {_TOX21_NOTE}",
            )
        )

    return {s.endpoint_id: s for s in specs}


ENDPOINT_REGISTRY: Dict[str, EndpointSpec] = _build_registry()

MANDATORY_TOXICITY_ENDPOINTS: Tuple[str, ...] = (
    "hERG_channel_blockade",
    "Ames_mutagenicity",
    "DILI_hepatotoxicity",
    "ClinTox_CT_TOX",
)

ADMET_DEVELOPABILITY_ENDPOINTS: Tuple[str, ...] = (
    "AqSolDB_aqueous_solubility",
    "Caco2_permeability",
    "PPBR_plasma_protein_binding",
    "Clearance_hepatocyte",
    "Clearance_microsome",
)


def get_endpoint_spec(endpoint_id: str) -> EndpointSpec:
    """Return EndpointSpec or raise KeyError for unsupported endpoints."""
    if endpoint_id not in ENDPOINT_REGISTRY:
        raise KeyError(f"Unsupported endpoint '{endpoint_id}'.")
    return ENDPOINT_REGISTRY[endpoint_id]


def list_endpoint_specs() -> Tuple[EndpointSpec, ...]:
    """Return all registered EndpointSpec entries in deterministic order."""
    return tuple(ENDPOINT_REGISTRY.values())


ENDPOINT_OPERATIONAL_STATUS: Dict[str, OperationalStatus] = {
    # RETAIN_PROMOTED (9)
    "hERG_channel_blockade": "RETAIN_PROMOTED",
    "Ames_mutagenicity": "RETAIN_PROMOTED",
    "EGFR_bioactivity_pIC50_ge_6": "RETAIN_PROMOTED",
    "AqSolDB_aqueous_solubility": "RETAIN_PROMOTED",
    "Caco2_permeability": "RETAIN_PROMOTED",
    "Tox21_NR-AhR": "RETAIN_PROMOTED",
    "Tox21_SR-MMP": "RETAIN_PROMOTED",
    "Tox21_NR-AR": "RETAIN_PROMOTED",
    "Tox21_SR-ARE": "RETAIN_PROMOTED",
    # INFORMATIONAL_REVIEW_ONLY (7)
    "Tox21_NR-ER": "INFORMATIONAL_REVIEW_ONLY",
    "Tox21_NR-ER-LBD": "INFORMATIONAL_REVIEW_ONLY",
    "Tox21_NR-Aromatase": "INFORMATIONAL_REVIEW_ONLY",
    "Tox21_NR-PPAR-gamma": "INFORMATIONAL_REVIEW_ONLY",
    "Tox21_SR-ATAD5": "INFORMATIONAL_REVIEW_ONLY",
    "Tox21_SR-HSE": "INFORMATIONAL_REVIEW_ONLY",
    "Tox21_SR-p53": "INFORMATIONAL_REVIEW_ONLY",
    # DOWNGRADE_TO_LOOKUP_ONLY / EXPERIMENTAL_LOOKUP_ONLY (6)
    "Tox21_NR-AR-LBD": "EXPERIMENTAL_LOOKUP_ONLY",
    "DILI_hepatotoxicity": "EXPERIMENTAL_LOOKUP_ONLY",
    "ClinTox_CT_TOX": "EXPERIMENTAL_LOOKUP_ONLY",
    "PPBR_plasma_protein_binding": "EXPERIMENTAL_LOOKUP_ONLY",
    "Clearance_hepatocyte": "EXPERIMENTAL_LOOKUP_ONLY",
    "Clearance_microsome": "EXPERIMENTAL_LOOKUP_ONLY",
}


def get_operational_status(endpoint_id: str) -> OperationalStatus:
    """Return the approved operational status for a registered endpoint."""
    if endpoint_id not in ENDPOINT_OPERATIONAL_STATUS:
        raise KeyError(f"Unsupported endpoint '{endpoint_id}'.")
    return ENDPOINT_OPERATIONAL_STATUS[endpoint_id]
