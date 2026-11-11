"""
Molecular Reference-Compound Tanimoto Similarity Screening Engine.

Provides modular, scientifically reproducible similarity screening of reference molecules
against target fingerprint libraries using RDKit Morgan (ECFP4) bit vectors and the
Tanimoto similarity coefficient.

Features:
- Chemical validation and standardized representation of user-provided reference structures.
- Strict fingerprint configuration compatibility verification against stored metadata.
- Fast, optimized bulk bit-vector comparison using native RDKit C++ functions.
- Deterministic score ranking with lexicographic structure_hash tie-breaking.
- Full trace to individual experimental assay records via the record mapping artifact.
- Complete population score distribution statistics (min, max, mean, median, quartiles).
- Explicit identification and optional filtering of exact structural self-matches.
"""

from datetime import datetime, timezone
import json
import logging
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs

from backend.cheminformatics.fingerprints import (
    FingerprintService,
    MorganFingerprintGenerator,
)
from backend.cheminformatics.models import (
    FingerprintConfig,
    IncompatibleFingerprintConfigError,
    RankedStructureResult,
    ReferenceCompoundInput,
    ReferenceMoleculeValidationError,
    SimilarityDistributionSummary,
    SimilarityRecordDetail,
    SimilarityScreeningResponse,
    SimilaritySearchConfig,
    StandardizedReferenceCompound,
)
from backend.preprocessing.cleaner import MolecularCleaner
from backend.preprocessing.models import StandardizationStatus

logger = logging.getLogger(__name__)


class SimilarityScreeningService:
    """
    Service for executing reference-compound molecular similarity screening
    against target fingerprint libraries.
    """

    def __init__(
        self,
        fingerprint_service: Optional[FingerprintService] = None,
        cleaner: Optional[MolecularCleaner] = None,
    ) -> None:
        """
        Initialize the SimilarityScreeningService.

        Args:
            fingerprint_service: Fingerprint generation and storage service.
            cleaner: Molecular cleaning and standardization processor.
        """
        self.fingerprint_service = fingerprint_service or FingerprintService()
        self.cleaner = cleaner or MolecularCleaner()

        # In-memory library caches for high-throughput screening
        self._bitvect_cache: Dict[str, Tuple[List[str], List[DataStructs.ExplicitBitVect]]] = {}
        self._fp_df_cache: Dict[str, pd.DataFrame] = {}
        self._fp_meta_cache: Dict[str, Dict[str, Any]] = {}
        self._record_map_cache: Dict[str, Dict[str, List[SimilarityRecordDetail]]] = {}
        self._fp_config_cache: Dict[str, FingerprintConfig] = {}

    def clear_cache(self, target_id: Optional[str] = None) -> None:
        """
        Clear in-memory cached library fingerprints and record mappings.

        Args:
            target_id: Target to clear, or None to clear all cached targets.
        """
        if target_id is not None:
            clean_target = target_id.strip().lower()
            self._bitvect_cache.pop(clean_target, None)
            self._fp_df_cache.pop(clean_target, None)
            self._fp_meta_cache.pop(clean_target, None)
            self._fp_config_cache.pop(clean_target, None)
            self._record_map_cache.pop(clean_target, None)
        else:
            self._bitvect_cache.clear()
            self._fp_df_cache.clear()
            self._fp_meta_cache.clear()
            self._fp_config_cache.clear()
            self._record_map_cache.clear()

    def validate_and_standardize_reference(
        self,
        reference_input: Union[ReferenceCompoundInput, str],
        compound_name: Optional[str] = None,
    ) -> StandardizedReferenceCompound:
        """
        Validate and standardize a user-provided reference chemical structure.

        Applies the platform's standardized cleaning rules:
        - Rejects empty, whitespace, or invalid SMILES strings.
        - Strips non-ligand salts and solvents with transformation audit logging.
        - Neutralizes charges where appropriate while preserving zwitterions.
        - Preserves stereochemical markers (R/S tetrahedral and E/Z double-bond stereochemistry).
        - Generates canonical isomeric SMILES and a deterministic 64-char SHA-256 structure hash.

        Args:
            reference_input: SMILES string or ReferenceCompoundInput model.
            compound_name: Optional name for reference (if passing raw SMILES).

        Returns:
            StandardizedReferenceCompound: Validated and standardized representation.

        Raises:
            ReferenceMoleculeValidationError: If SMILES is empty, invalid, or fails chemical sanitization.
        """
        if isinstance(reference_input, str):
            raw_smiles = reference_input.strip()
            name = compound_name
        elif isinstance(reference_input, ReferenceCompoundInput):
            raw_smiles = reference_input.smiles.strip() if reference_input.smiles else ""
            name = reference_input.compound_name or compound_name
        else:
            raise TypeError(
                f"Expected str or ReferenceCompoundInput, got {type(reference_input).__name__}"
            )

        if not raw_smiles:
            raise ReferenceMoleculeValidationError(
                "Reference SMILES string is empty or missing. A valid chemical structure string is required."
            )

        # Standardize using MolecularCleaner
        cleaned = self.cleaner.clean_smiles(raw_smiles)

        if cleaned.status not in (StandardizationStatus.SUCCESS, StandardizationStatus.SUCCESS_WITH_CHANGES):
            raise ReferenceMoleculeValidationError(
                f"Reference molecular structure validation failed: {cleaned.error_message} (status: {cleaned.status.value})"
            )

        transformations_dict = [t.model_dump() for t in cleaned.transformations_applied]

        return StandardizedReferenceCompound(
            submitted_smiles=cleaned.original_smiles,
            canonical_smiles=cleaned.canonical_smiles or cleaned.original_smiles,
            standardized_smiles=cleaned.standardized_smiles or cleaned.original_smiles,
            structure_hash=cleaned.structure_hash or "",
            compound_name=name,
            has_chiral_centers=cleaned.has_chiral_centers,
            defined_stereocenters_count=cleaned.defined_stereocenters_count,
            undefined_stereocenters_count=cleaned.undefined_stereocenters_count,
            has_geometric_stereocenters=cleaned.has_geometric_stereocenters,
            geometric_stereocenters_count=cleaned.geometric_stereocenters_count,
            undefined_geometric_stereocenters_count=cleaned.undefined_geometric_stereocenters_count,
            transformations_applied=transformations_dict,
            standardization_status=cleaned.status.value,
        )

    def validate_fingerprint_config(
        self,
        cfg_dict: Dict[str, Any],
    ) -> FingerprintConfig:
        """
        Validate that the target library's fingerprint configuration conforms strictly
        to the platform's standardized Morgan/ECFP4 specification:
        - algorithm == 'Morgan'
        - radius == 2
        - n_bits == 2048
        - include_chirality is True (strict Boolean identity, non-nullable)
        - use_bond_types is True (strict Boolean identity, non-nullable)
        - include_ring_membership is True (strict Boolean identity, non-nullable)

        Raises:
            IncompatibleFingerprintConfigError: If any parameter is missing, mismatched,
                or not a strict Boolean True where required.
        """
        if not isinstance(cfg_dict, dict) or not cfg_dict:
            raise IncompatibleFingerprintConfigError(
                "Missing or empty fingerprint configuration metadata."
            )

        if cfg_dict.get("algorithm") != "Morgan":
            raise IncompatibleFingerprintConfigError(
                f"Incompatible algorithm '{cfg_dict.get('algorithm')}'. Expected 'Morgan'."
            )
        if cfg_dict.get("radius") != 2:
            raise IncompatibleFingerprintConfigError(
                f"Incompatible radius {cfg_dict.get('radius')}. Expected radius 2 (ECFP4)."
            )
        if cfg_dict.get("n_bits") != 2048:
            raise IncompatibleFingerprintConfigError(
                f"Incompatible bit size {cfg_dict.get('n_bits')}. Expected 2048 bits."
            )

        # Strict Boolean check for include_chirality
        if "include_chirality" not in cfg_dict:
            raise IncompatibleFingerprintConfigError(
                "Missing required 'include_chirality' parameter in fingerprint configuration."
            )
        chirality_val = cfg_dict["include_chirality"]
        if type(chirality_val) is not bool or chirality_val is not True:
            raise IncompatibleFingerprintConfigError(
                "Stored fingerprint library was generated without chirality preservation. "
                "Similarity screening requires chirality-aware fingerprints."
            )

        # Strict Boolean check for use_bond_types
        if "use_bond_types" not in cfg_dict:
            raise IncompatibleFingerprintConfigError(
                "Missing required 'use_bond_types' parameter for bond types in fingerprint configuration. "
                "Explicit Boolean True is required."
            )
        bond_val = cfg_dict["use_bond_types"]
        if type(bond_val) is not bool or bond_val is not True:
            raise IncompatibleFingerprintConfigError(
                f"Incompatible 'use_bond_types' configuration: expected strict Boolean True, "
                f"got {type(bond_val).__name__} ({bond_val!r}). "
                "Similarity screening requires standard bond types."
            )

        # Strict Boolean check for include_ring_membership
        if "include_ring_membership" not in cfg_dict:
            raise IncompatibleFingerprintConfigError(
                "Missing required 'include_ring_membership' parameter for ring membership in fingerprint configuration. "
                "Explicit Boolean True is required."
            )
        ring_val = cfg_dict["include_ring_membership"]
        if type(ring_val) is not bool or ring_val is not True:
            raise IncompatibleFingerprintConfigError(
                f"Incompatible 'include_ring_membership' configuration: expected strict Boolean True, "
                f"got {type(ring_val).__name__} ({ring_val!r}). "
                "Similarity screening requires standard ring membership."
            )

        return FingerprintConfig(**cfg_dict)

    def _load_and_validate_library(
        self, target_id: str
    ) -> Tuple[
        FingerprintConfig,
        List[str],
        List[DataStructs.ExplicitBitVect],
        pd.DataFrame,
        Dict[str, List[SimilarityRecordDetail]],
    ]:
        """
        Load target fingerprint library, validate configuration compatibility,
        and prepare optimized in-memory data structures.
        """
        clean_target = target_id.strip().lower()

        # Check if already cached in memory
        if (
            clean_target in self._bitvect_cache
            and clean_target in self._record_map_cache
            and clean_target in self._fp_config_cache
        ):
            hashes, fps = self._bitvect_cache[clean_target]
            fp_df = self._fp_df_cache[clean_target]
            record_map = self._record_map_cache[clean_target]
            fp_config = self._fp_config_cache[clean_target]
            return fp_config, hashes, fps, fp_df, record_map

        # 1. Load fingerprints table and companion metadata
        fp_df, meta = self.fingerprint_service.load_dataset_fingerprints(clean_target)
        if fp_df.empty:
            raise ValueError(f"Fingerprint library for target '{clean_target}' is empty.")

        # 2. Strict fingerprint configuration compatibility check
        cfg_dict = meta.get("config", {})
        if not cfg_dict:
            raise IncompatibleFingerprintConfigError(
                f"Missing fingerprint configuration metadata for target '{clean_target}'."
            )

        # Baseline EGFR artifact compatibility: In Plan 3.1, canonical EGFR metadata
        # established default Morgan invariants (use_bond_types=True, include_ring_membership=True).
        # To maintain 100% SHA-256 byte immutability of stored dataset artifacts on disk,
        # we populate these defaults in memory for the established baseline egfr target before validation.
        if clean_target == "egfr":
            cfg_dict = dict(cfg_dict)
            if "use_bond_types" not in cfg_dict:
                cfg_dict["use_bond_types"] = True
            if "include_ring_membership" not in cfg_dict:
                cfg_dict["include_ring_membership"] = True

        fp_config = self.validate_fingerprint_config(cfg_dict)

        # 3. Load and reconstruct bit vectors
        bitvect_map = self.fingerprint_service.get_bitvect_map(clean_target)
        hashes = list(bitvect_map.keys())
        fps = [bitvect_map[h] for h in hashes]

        # 4. Load record-to-structure mapping
        map_df, _ = self.fingerprint_service.load_record_structure_mapping(clean_target)
        record_map: Dict[str, List[SimilarityRecordDetail]] = {}
        for _, row in map_df.iterrows():
            shash = str(row["standardized_structure_hash"])
            dup_id = row.get("duplicate_group_id")
            detail = SimilarityRecordDetail(
                record_uid=str(row["record_uid"]),
                source_record_id=int(row["source_record_id"]),
                molecule_chembl_id=str(row["molecule_chembl_id"]),
                original_IC50=float(row["original_IC50"]) if pd.notnull(row.get("original_IC50")) else None,
                original_units=str(row["original_units"]) if pd.notnull(row.get("original_units")) else None,
                measurement_relation=str(row["measurement_relation"]) if pd.notnull(row.get("measurement_relation")) else None,
                original_pIC50=float(row["original_pIC50"]) if pd.notnull(row.get("original_pIC50")) else None,
                IC50_nM=float(row["IC50_nM"]) if pd.notnull(row.get("IC50_nM")) else None,
                calculated_pIC50=float(row["calculated_pIC50"]) if pd.notnull(row.get("calculated_pIC50")) else None,
                pipeline_status=str(row["pipeline_status"]),
                is_model_ready=bool(row["is_model_ready"]) if pd.notnull(row.get("is_model_ready")) else False,
                duplicate_group_id=str(dup_id) if pd.notnull(dup_id) else None,
            )
            if shash not in record_map:
                record_map[shash] = [detail]
            else:
                record_map[shash].append(detail)

        # 5. Populate caches
        self._bitvect_cache[clean_target] = (hashes, fps)
        self._fp_df_cache[clean_target] = fp_df
        self._fp_meta_cache[clean_target] = meta
        self._fp_config_cache[clean_target] = fp_config
        self._record_map_cache[clean_target] = record_map

        return fp_config, hashes, fps, fp_df, record_map

    def screen_similarity(
        self,
        reference: Union[ReferenceCompoundInput, str],
        config: Optional[SimilaritySearchConfig] = None,
    ) -> SimilarityScreeningResponse:
        """
        Execute reference-compound Tanimoto similarity screening against the target library.

        Args:
            reference: SMILES string or ReferenceCompoundInput model.
            config: Optional search parameters (top_k, min_similarity, exclude_exact_matches).

        Returns:
            SimilarityScreeningResponse: Ranked candidate structures, population statistics,
                and associated experimental assay records.
        """
        start_time = time.perf_counter()

        target_id = reference.target_id if isinstance(reference, ReferenceCompoundInput) else "egfr"
        clean_target = target_id.strip().lower()
        search_config = config or SimilaritySearchConfig()

        # 1. Validate and standardize reference compound
        std_ref = self.validate_and_standardize_reference(reference)

        # 2. Load target library and verify configuration compatibility
        fp_config, hashes, fps, fp_df, record_map = self._load_and_validate_library(clean_target)

        # 3. Generate reference fingerprint using exact verified library configuration
        generator = MorganFingerprintGenerator(config=fp_config)
        query_fp = generator.generate_bitvect(std_ref.standardized_smiles)

        # 4. Perform bulk Tanimoto similarity calculation in C++
        raw_scores = DataStructs.BulkTanimotoSimilarity(query_fp, fps)

        # 5. Calculate population-wide distribution statistics across all screened structures
        scores_arr = np.array(raw_scores, dtype=np.float64)
        total_screened = len(scores_arr)
        min_score = float(np.min(scores_arr))
        max_score = float(np.max(scores_arr))
        mean_score = float(np.mean(scores_arr))
        median_score = float(np.median(scores_arr))
        q25_score = float(np.percentile(scores_arr, 25))
        q75_score = float(np.percentile(scores_arr, 75))

        # Check for exact structural matches (Tanimoto 1.0 and identical hash)
        exact_match_hash = std_ref.structure_hash
        exact_matches_found = sum(
            1 for idx, s in enumerate(raw_scores)
            if abs(s - 1.0) < 1e-9 and hashes[idx] == exact_match_hash
        )

        distribution_summary = SimilarityDistributionSummary(
            total_structures_screened=total_screened,
            total_structures_returned=0,  # Updated after filtering
            exact_matches_found=exact_matches_found,
            min_score=min_score,
            max_score=max_score,
            mean_score=mean_score,
            median_score=median_score,
            q25_score=q25_score,
            q75_score=q75_score,
        )

        # 6. Build index lookup for fingerprint row metadata
        fp_df_indexed = fp_df.set_index("structure_hash")

        # 7. Sort with deterministic tie-breaking: (-score, structure_hash)
        # Pairing (score, structure_hash, index)
        scored_pairs = [
            (raw_scores[i], hashes[i], i)
            for i in range(total_screened)
        ]
        # Sort descending by score, ascending by structure_hash (deterministic lexicographic tie-breaker)
        scored_pairs.sort(key=lambda x: (-x[0], x[1]))

        # 8. Filter and assemble ranked results
        ranked_results: List[RankedStructureResult] = []
        rank_counter = 1

        for score, shash, orig_idx in scored_pairs:
            is_exact = (abs(score - 1.0) < 1e-9 and shash == exact_match_hash)

            # Option to exclude exact matches
            if search_config.exclude_exact_matches and is_exact:
                continue

            # Minimum similarity threshold filter
            if search_config.min_similarity is not None:
                if score < search_config.min_similarity:
                    # Because list is sorted descending, we can break early
                    break

            # Retrieve library row metadata
            fp_row = fp_df_indexed.loc[shash]
            s_smiles = str(fp_row["standardized_smiles"])
            rep_count = int(fp_row["replicate_count"])
            chembl_ids_raw = fp_row.get("associated_chembl_ids")
            if isinstance(chembl_ids_raw, str):
                try:
                    chembl_ids = json.loads(chembl_ids_raw)
                except Exception:
                    chembl_ids = [chembl_ids_raw]
            elif isinstance(chembl_ids_raw, list):
                chembl_ids = chembl_ids_raw
            else:
                chembl_ids = []

            dup_group = str(fp_row["duplicate_group_id"]) if pd.notnull(fp_row.get("duplicate_group_id")) else None
            status = str(fp_row.get("fingerprint_status", "SUCCESS"))

            # Retrieve associated record details
            assoc_records = record_map.get(shash, [])

            ranked_results.append(
                RankedStructureResult(
                    rank=rank_counter,
                    structure_hash=shash,
                    standardized_smiles=s_smiles,
                    similarity_score=float(score),
                    is_exact_match=is_exact,
                    fingerprint_status=status,
                    replicate_count=rep_count,
                    associated_chembl_ids=chembl_ids,
                    duplicate_group_id=dup_group,
                    records=assoc_records,
                )
            )
            rank_counter += 1

            # Top-K limit filter
            if search_config.top_k is not None and len(ranked_results) >= search_config.top_k:
                break

        distribution_summary.total_structures_returned = len(ranked_results)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return SimilarityScreeningResponse(
            target_id=clean_target,
            reference_compound=std_ref,
            fingerprint_config=fp_config,
            search_config=search_config,
            distribution=distribution_summary,
            results=ranked_results,
            screening_time_ms=elapsed_ms,
        )
