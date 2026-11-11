"""
Unit tests for DrugAffinity Target Registry Module (backend/targets/).
Verifies:
- Default EGFR registration (P00533, CHEMBL203)
- Valid target creation and field normalization
- Invalid target data rejection via Pydantic validators
- Duplicate target registration prevention
- Target lookup (case-insensitivity & missing targets)
- Listing active and all targets
"""

import pytest
from pydantic import ValidationError

from backend.targets.models import Target
from backend.targets.registry import (
    DuplicateTargetError,
    TargetNotFoundError,
    TargetRegistry,
)


@pytest.fixture
def empty_registry() -> TargetRegistry:
    """Registry without default targets for isolated testing."""
    return TargetRegistry(load_defaults=False)


@pytest.fixture
def default_registry() -> TargetRegistry:
    """Registry with default EGFR pre-loaded."""
    return TargetRegistry(load_defaults=True)


class TestTargetModel:
    def test_valid_target_instantiation(self):
        """Target with valid fields initializes and normalizes correctly."""
        target = Target(
            target_id="egfr",
            name="Epidermal Growth Factor Receptor",
            organism="Homo sapiens",
            uniprot_id="p00533",  # Lowercase should be auto-uppercased
            chembl_id="chembl203",  # Lowercase should be auto-uppercased
            gene_symbol="EGFR",
        )
        assert target.target_id == "egfr"
        assert target.uniprot_id == "P00533"
        assert target.chembl_id == "CHEMBL203"
        assert target.is_active is True

    def test_invalid_target_id_format(self):
        """target_id with spaces or special characters must fail validation."""
        with pytest.raises(ValidationError):
            Target(
                target_id="invalid target id!",
                name="Test Receptor",
                uniprot_id="P12345",
                chembl_id="CHEMBL100",
            )

    def test_invalid_chembl_id_format(self):
        """chembl_id not matching 'CHEMBL<digits>' must fail validation."""
        for invalid_chembl in ["CHEMBL_203", "INVALID", "203", "CHEMBL"]:
            with pytest.raises(ValidationError):
                Target(
                    target_id="test",
                    name="Test Target",
                    uniprot_id="P12345",
                    chembl_id=invalid_chembl,
                )

    def test_invalid_uniprot_id_format(self):
        """uniprot_id not matching standard alphanumeric accession must fail."""
        for invalid_uniprot in ["P", "TOO_LONG_ACCESSION_STRING_12345", "P-00533"]:
            with pytest.raises(ValidationError):
                Target(
                    target_id="test",
                    name="Test Target",
                    uniprot_id=invalid_uniprot,
                    chembl_id="CHEMBL203",
                )

    def test_empty_name_or_organism_rejected(self):
        """Empty or whitespace-only name/organism must be rejected."""
        with pytest.raises(ValidationError):
            Target(
                target_id="test",
                name="   ",
                uniprot_id="P00533",
                chembl_id="CHEMBL203",
            )


class TestTargetRegistry:
    def test_default_registry_contains_human_egfr(self, default_registry: TargetRegistry):
        """Default registry must contain human EGFR with verified IDs."""
        assert default_registry.target_exists("egfr")
        egfr = default_registry.get_target("egfr")

        assert egfr.target_id == "egfr"
        assert egfr.name == "Epidermal Growth Factor Receptor"
        assert egfr.organism == "Homo sapiens"
        assert egfr.uniprot_id == "P00533"
        assert egfr.chembl_id == "CHEMBL203"
        assert egfr.gene_symbol == "EGFR"
        assert egfr.is_active is True

    def test_target_lookup_case_insensitivity(self, default_registry: TargetRegistry):
        """Target lookup must handle uppercase and whitespace seamlessly."""
        assert default_registry.get_target("EGFR").target_id == "egfr"
        assert default_registry.get_target("  egfr  ").target_id == "egfr"

    def test_target_not_found_raises_error(self, default_registry: TargetRegistry):
        """Querying a non-existent target must raise TargetNotFoundError with available targets."""
        with pytest.raises(TargetNotFoundError) as exc_info:
            default_registry.get_target("unknown_target")
        assert "not found" in str(exc_info.value)
        assert "egfr" in str(exc_info.value)

    def test_register_additional_target(self, default_registry: TargetRegistry):
        """Registry must allow registering additional targets (e.g. BRAF) without altering existing ones."""
        braf = Target(
            target_id="braf",
            name="Serine/threonine-protein kinase B-raf",
            organism="Homo sapiens",
            uniprot_id="P15056",
            chembl_id="CHEMBL5145",
            gene_symbol="BRAF",
        )
        default_registry.register_target(braf)

        assert default_registry.target_exists("braf")
        retrieved = default_registry.get_target("braf")
        assert retrieved.name == "Serine/threonine-protein kinase B-raf"
        assert len(default_registry.list_targets()) == 2

    def test_duplicate_target_registration_rejected(self, default_registry: TargetRegistry):
        """Attempting to register an already existing target_id must raise DuplicateTargetError."""
        duplicate_egfr = Target(
            target_id="egfr",
            name="Duplicate EGFR",
            uniprot_id="P00533",
            chembl_id="CHEMBL203",
        )
        with pytest.raises(DuplicateTargetError) as exc_info:
            default_registry.register_target(duplicate_egfr)
        assert "already registered" in str(exc_info.value)

    def test_list_targets_active_filter(self, empty_registry: TargetRegistry):
        """list_targets can filter by active status."""
        t1 = Target(target_id="t1", name="Target 1", uniprot_id="P11111", chembl_id="CHEMBL1", is_active=True)
        t2 = Target(target_id="t2", name="Target 2", uniprot_id="P22222", chembl_id="CHEMBL2", is_active=False)

        empty_registry.register_target(t1)
        empty_registry.register_target(t2)

        active_targets = empty_registry.list_targets(active_only=True)
        assert len(active_targets) == 1
        assert active_targets[0].target_id == "t1"

        all_targets = empty_registry.list_targets(active_only=False)
        assert len(all_targets) == 2

    def test_unregister_and_clear_targets(self, default_registry: TargetRegistry):
        """Unregistering a target removes it; clearing empties registry."""
        assert default_registry.unregister_target("egfr") is True
        assert not default_registry.target_exists("egfr")
        assert default_registry.unregister_target("egfr") is False

        # Clear
        default_registry.clear()
        assert len(default_registry.list_targets(active_only=False)) == 0
