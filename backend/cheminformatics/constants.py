"""
Cheminformatics Constants and Target Integrity Manifest.

Maintains registered canonical artifact SHA-256 baseline hashes for verified biological targets.
"""

from typing import Dict, Optional

# Canonical SHA-256 baseline hashes for verified targets.
# Decoupled from runtime file hash computation to enable strict empirical integrity verification.
TARGET_ARTIFACT_INTEGRITY_MANIFEST: Dict[str, Dict[str, str]] = {
    "egfr": {
        "fingerprints_csv": "7e012c0cb5938ffc6a5d589892399e11134e0dc0e0cd4ef302912380eadbc702",
        "record_map_csv": "3c15e1e4634273ecc016f97ff81047a4f69704eadf5b52cf194ba51b82e8d402",
        "standardized_source_csv": "e90468a7f56d3ad31b94dc0b3fc95cd5351766ff65449682949651915df01792",
    }
}


def get_target_expected_hashes(target_id: str) -> Optional[Dict[str, str]]:
    """
    Retrieve registered expected artifact hashes for a target, if configured.

    Args:
        target_id: Biological target identifier (e.g. 'egfr').

    Returns:
        Optional dictionary of expected artifact hashes, or None if target has no registered baseline.
    """
    clean_target = target_id.strip().lower()
    return TARGET_ARTIFACT_INTEGRITY_MANIFEST.get(clean_target)

