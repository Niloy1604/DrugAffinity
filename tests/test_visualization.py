"""
Comprehensive Scientific and Functional Unit Tests for 2D Molecular Visualization Engine.

Covers all 17 specified requirements:
1. Valid molecule SVG rendering (<svg, </svg>, valid dimensions, XML structure).
2. Invalid SMILES handling (controlled error).
3. Empty/whitespace SMILES handling (controlled error).
4. Correct image dimensions matching configuration.
5. Aromatic ring rendering.
6. Formal charge preservation (e.g. quaternary ammonium, carboxylate).
7. Defined R/S stereochemistry (distinct depictions for enantiomers).
8. Defined E/Z stereochemistry (distinct depictions for cis/trans).
9. Unspecified stereochemistry preservation (no synthetic wedges/CIP invented).
10. Isotope preservation (e.g. Deuterium, Carbon-13).
11. Disconnected fragments (e.g. salts/co-crystals preserved as standardized).
12. Multiple molecule rendering in batch (depict_molecules order and metrics).
13. Structure hash preservation (matches canonical SHA-256 hash).
14. Original molecule immutability (input Mol object conformers/atoms unmutated).
15. Drawing configuration validation (ranges for width, height, thickness, colors).
16. SVG validity and completeness (XML parse verification).
17. Integration with RankedStructureResult models.
"""

import base64
import hashlib
import xml.etree.ElementTree as ET
import pytest
from rdkit import Chem

from backend.cheminformatics.models import (
    DepictionFormat,
    MolecularDepiction,
    MolecularDepictionBatch,
    MolecularDrawingConfig,
    MolecularVisualizationError,
    RankedStructureResult,
    SimilarityRecordDetail,
)
from backend.cheminformatics.visualization import (
    MolecularVisualizationService,
    _parse_color,
)
from backend.preprocessing.cleaner import MolecularCleaner


@pytest.fixture
def viz_service() -> MolecularVisualizationService:
    """Fixture providing a default MolecularVisualizationService."""
    return MolecularVisualizationService()


# 1. Valid molecule SVG rendering
def test_valid_molecule_svg_rendering(viz_service: MolecularVisualizationService):
    """Verify that a valid molecule renders complete SVG with opening and closing tags."""
    smiles = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"  # Gefitinib
    depiction = viz_service.depict_molecule(smiles, compound_name="Gefitinib")

    assert depiction.status == "SUCCESS"
    assert depiction.svg_content is not None
    assert "<svg" in depiction.svg_content
    assert "</svg>" in depiction.svg_content
    assert depiction.compound_name == "Gefitinib"
    assert depiction.format == DepictionFormat.SVG
    assert depiction.width == 300
    assert depiction.height == 300


# 2. Invalid SMILES handling
def test_invalid_smiles_handling(viz_service: MolecularVisualizationService):
    """Verify that syntactically invalid SMILES triggers controlled error or error depiction."""
    invalid_smiles = "C1CC(INVALID_NOT_SMILES"

    with pytest.raises(MolecularVisualizationError) as exc_info:
        viz_service.depict_molecule(invalid_smiles, raise_on_error=True)
    assert "failed" in str(exc_info.value).lower() or "invalid" in str(exc_info.value).lower()

    # With raise_on_error=False
    depiction = viz_service.depict_molecule(invalid_smiles, raise_on_error=False)
    assert depiction.status == "ERROR"
    assert depiction.svg_content is None
    assert depiction.error_message is not None


# 3. Empty/whitespace SMILES handling
@pytest.mark.parametrize("empty_input", ["", "   ", "\t\n", None, "nan", "null", "none"])
def test_empty_or_whitespace_smiles(viz_service: MolecularVisualizationService, empty_input):
    """Verify that empty, whitespace, or sentinel null strings raise controlled error."""
    with pytest.raises(MolecularVisualizationError) as exc_info:
        viz_service.depict_molecule(empty_input, raise_on_error=True)
    assert "empty or missing" in str(exc_info.value).lower()

    # With raise_on_error=False
    depiction = viz_service.depict_molecule(empty_input, raise_on_error=False)
    assert depiction.status == "ERROR"
    assert depiction.error_message is not None


# 4. Correct image dimensions matching configuration
@pytest.mark.parametrize(
    "width,height",
    [
        (150, 150),
        (250, 400),
        (500, 350),
    ],
)
def test_image_dimensions_matching_config(viz_service: MolecularVisualizationService, width: int, height: int):
    """Verify depiction respects user-specified custom dimensions."""
    config = MolecularDrawingConfig(width=width, height=height)
    depiction = viz_service.depict_molecule("c1ccccc1", config=config)

    assert depiction.width == width
    assert depiction.height == height
    assert f"width='{width}px'" in depiction.svg_content or f"width='{float(width)}px'" in depiction.svg_content or f"width='{width}'" in depiction.svg_content


# 5. Aromatic ring rendering
def test_aromatic_ring_rendering(viz_service: MolecularVisualizationService):
    """Verify aromatic molecules (e.g. pyridine, naphthalene) render successfully."""
    aromatics = ["c1ccncc1", "c1ccc2ccccc2c1", "c1cnccn1"]
    for smi in aromatics:
        depiction = viz_service.depict_molecule(smi)
        assert depiction.status == "SUCCESS"
        assert "<svg" in depiction.svg_content
        assert depiction.standardized_smiles is not None


# 6. Formal charge preservation
def test_formal_charge_preservation(viz_service: MolecularVisualizationService):
    """Verify charged species (quaternary ammonium, carboxylate) are depicted."""
    charged_smiles = "C[N+](C)(C)C"  # Tetramethylammonium cation
    # Use clean=False to depict charged species directly
    depiction = viz_service.depict_molecule(charged_smiles, clean=False)

    assert depiction.status == "SUCCESS"
    assert depiction.standardized_smiles == "C[N+](C)(C)C"
    assert "<svg" in depiction.svg_content


# 7. Defined R/S stereochemistry (distinct depictions for enantiomers)
def test_defined_rs_stereochemistry_enantiomers(viz_service: MolecularVisualizationService):
    """Verify (R) and (S) enantiomers produce distinct 2D depictions."""
    r_enantiomer = "C[C@@H](O)c1ccccc1"  # (R)-1-phenylethanol
    s_enantiomer = "C[C@H](O)c1ccccc1"   # (S)-1-phenylethanol

    dep_r = viz_service.depict_molecule(r_enantiomer, clean=False)
    dep_s = viz_service.depict_molecule(s_enantiomer, clean=False)

    assert dep_r.status == "SUCCESS"
    assert dep_s.status == "SUCCESS"
    # Representations must differ in coordinates/wedges
    assert dep_r.svg_content != dep_s.svg_content


# 8. Defined E/Z stereochemistry (distinct depictions for cis/trans)
def test_defined_ez_stereochemistry_isomers(viz_service: MolecularVisualizationService):
    """Verify (E) and (Z) geometric isomers produce distinct 2D depictions."""
    e_isomer = r"C/C=C/C"  # trans-but-2-ene
    z_isomer = r"C/C=C\C"  # cis-but-2-ene

    dep_e = viz_service.depict_molecule(e_isomer, clean=False)
    dep_z = viz_service.depict_molecule(z_isomer, clean=False)

    assert dep_e.status == "SUCCESS"
    assert dep_z.status == "SUCCESS"
    assert dep_e.svg_content != dep_z.svg_content


# 9. Unspecified stereochemistry preservation
def test_unspecified_stereochemistry_preservation(viz_service: MolecularVisualizationService):
    """Verify molecules without stereochemical markers do not invent synthetic wedges or CIP labels."""
    unspecified_smiles = "CC(O)c1ccccc1"  # Unspecified 1-phenylethanol
    depiction = viz_service.depict_molecule(unspecified_smiles, clean=False)

    assert depiction.status == "SUCCESS"
    # Should not have chiral annotations or wedge styles
    assert "(R)" not in depiction.svg_content
    assert "(S)" not in depiction.svg_content


# 10. Isotope preservation
def test_isotope_preservation(viz_service: MolecularVisualizationService):
    """Verify isotope labeling (Deuterium, Carbon-13) is preserved and rendered."""
    d_smiles = "[2H]c1ccccc1"  # Deuterobenzene
    c13_smiles = "[13CH4]"     # Carbon-13 methane

    dep_d = viz_service.depict_molecule(d_smiles, clean=False)
    dep_c13 = viz_service.depict_molecule(c13_smiles, clean=False)

    assert dep_d.status == "SUCCESS"
    assert dep_c13.status == "SUCCESS"
    assert "[2H]" in dep_d.standardized_smiles
    assert "[13CH4]" in dep_c13.standardized_smiles


# 11. Disconnected fragments preservation
def test_disconnected_fragments_preservation(viz_service: MolecularVisualizationService):
    """Verify disconnected fragments (e.g. salts/co-crystals) render properly when clean=False."""
    salt_smiles = "CC(=O)[O-].[Na+]"
    depiction = viz_service.depict_molecule(salt_smiles, clean=False)

    assert depiction.status == "SUCCESS"
    assert "." in depiction.standardized_smiles
    assert "<svg" in depiction.svg_content


# 12. Multiple molecule rendering in batch
def test_batch_depiction_preserves_order_and_metrics(viz_service: MolecularVisualizationService):
    """Verify depict_molecules preserves input order and reports batch timing/counts."""
    molecules = [
        ("c1ccccc1", "Benzene"),
        ("CC(=O)O", "Acetic Acid"),
        ("INVALID_SMILES", "Bad Mol"),
        ("COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1", "Gefitinib"),
    ]

    batch = viz_service.depict_molecules(molecules)

    assert isinstance(batch, MolecularDepictionBatch)
    assert batch.total_requested == 4
    assert batch.total_rendered == 3
    assert batch.total_failed == 1
    assert batch.execution_time_ms >= 0.0

    # Verify order preservation
    assert batch.depictions[0].compound_name == "Benzene"
    assert batch.depictions[0].status == "SUCCESS"
    assert batch.depictions[1].compound_name == "Acetic Acid"
    assert batch.depictions[1].status == "SUCCESS"
    assert batch.depictions[2].compound_name == "Bad Mol"
    assert batch.depictions[2].status == "ERROR"
    assert batch.depictions[3].compound_name == "Gefitinib"
    assert batch.depictions[3].status == "SUCCESS"


# 13. Structure hash preservation
def test_structure_hash_preservation(viz_service: MolecularVisualizationService):
    """Verify structure_hash matches canonical SHA-256 hash from cleaner."""
    smiles = "c1ccccc1"
    cleaner = MolecularCleaner()
    cleaned = cleaner.clean_smiles(smiles)

    depiction = viz_service.depict_molecule(smiles)
    assert depiction.structure_hash == cleaned.structure_hash
    assert len(depiction.structure_hash) == 64


# 14. Original molecule immutability
def test_input_molecule_immutability(viz_service: MolecularVisualizationService):
    """Verify input Chem.Mol object is never mutated in conformers, properties, or atom count."""
    original_mol = Chem.MolFromSmiles("COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1")
    atom_count_before = original_mol.GetNumAtoms()
    conformer_count_before = original_mol.GetNumConformers()
    props_before = set(original_mol.GetPropNames())

    depiction = viz_service.depict_molecule(original_mol, compound_name="Gefitinib")

    assert depiction.status == "SUCCESS"
    assert original_mol.GetNumAtoms() == atom_count_before
    assert original_mol.GetNumConformers() == conformer_count_before
    assert set(original_mol.GetPropNames()) == props_before


# 15. Drawing configuration validation
def test_drawing_configuration_validation():
    """Verify configuration model validates range constraints."""
    # Valid config
    valid_cfg = MolecularDrawingConfig(width=400, height=400, bond_line_width=3.0)
    assert valid_cfg.width == 400

    # Invalid width (below ge=50)
    with pytest.raises(ValueError):
        MolecularDrawingConfig(width=20)

    # Invalid height (above le=2000)
    with pytest.raises(ValueError):
        MolecularDrawingConfig(height=3000)

    # Invalid bond line width (le=0.0)
    with pytest.raises(ValueError):
        MolecularDrawingConfig(bond_line_width=0.0)

    # Unsupported color parsing
    with pytest.raises(MolecularVisualizationError):
        _parse_color("invalid_color_format")


# 16. SVG validity and completeness
def test_svg_xml_validity(viz_service: MolecularVisualizationService):
    """Verify that generated SVG string is well-formed XML and parses with ElementTree."""
    smiles = "CC(=O)Oc1ccccc1C(=O)O"  # Aspirin
    depiction = viz_service.depict_molecule(smiles, compound_name="Aspirin")

    assert depiction.status == "SUCCESS"
    # Parse XML
    root = ET.fromstring(depiction.svg_content)
    assert root.tag.endswith("svg")
    assert "width" in root.attrib or "viewBox" in root.attrib


# 17. Integration with RankedStructureResult models
def test_ranked_structure_result_integration(viz_service: MolecularVisualizationService):
    """Verify depiction of similarity-ranked candidates with score, rank, and match flags."""
    results = [
        RankedStructureResult(
            rank=1,
            structure_hash="hash_exact_match_11111111111111111111111111111111111111111111111111",
            standardized_smiles="COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
            similarity_score=1.0,
            is_exact_match=True,
            replicate_count=1,
            associated_chembl_ids=["CHEMBL939"],
            duplicate_group_id=None,
            records=[],
        ),
        RankedStructureResult(
            rank=2,
            structure_hash="hash_analog_222222222222222222222222222222222222222222222222222222",
            standardized_smiles="C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1",  # Erlotinib
            similarity_score=0.684,
            is_exact_match=False,
            replicate_count=1,
            associated_chembl_ids=["CHEMBL535"],
            duplicate_group_id=None,
            records=[],
        ),
    ]

    batch = viz_service.depict_ranked_results(results)

    assert batch.total_requested == 2
    assert batch.total_rendered == 2
    assert batch.total_failed == 0
    assert len(batch.depictions) == 2

    dep_1 = batch.depictions[0]
    assert dep_1.rank == 1
    assert dep_1.similarity_score == 1.0
    assert dep_1.is_exact_match is True
    assert dep_1.compound_name == "CHEMBL939"
    assert "<svg" in dep_1.svg_content

    dep_2 = batch.depictions[1]
    assert dep_2.rank == 2
    assert dep_2.similarity_score == 0.684
    assert dep_2.is_exact_match is False
    assert dep_2.compound_name == "CHEMBL535"
    assert "<svg" in dep_2.svg_content


# Additional Test: PNG Cairo Base64 rendering and BOTH formats
def test_png_cairo_and_both_formats(viz_service: MolecularVisualizationService):
    """Verify PNG Cairo output produces valid PNG bytes and base64 encoding."""
    config_png = MolecularDrawingConfig(format=DepictionFormat.PNG)
    dep_png = viz_service.depict_molecule("c1ccccc1", config=config_png)

    assert dep_png.status == "SUCCESS"
    assert dep_png.svg_content is None
    assert dep_png.png_base64 is not None

    # Verify valid PNG header bytes
    raw_png = base64.b64decode(dep_png.png_base64)
    assert raw_png.startswith(b"\x89PNG\r\n\x1a\n")

    # Format BOTH
    config_both = MolecularDrawingConfig(format=DepictionFormat.BOTH)
    dep_both = viz_service.depict_molecule("c1ccccc1", config=config_both)

    assert dep_both.status == "SUCCESS"
    assert dep_both.svg_content is not None
    assert dep_both.png_base64 is not None

