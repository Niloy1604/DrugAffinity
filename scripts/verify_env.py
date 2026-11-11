"""
Diagnostic script to verify all core dependencies and chemistry engines for DrugAffinity.
Usage:
    .\\.venv\\Scripts\\python scripts\\verify_env.py
"""

import sys
import platform

def verify_all() -> bool:
    print("=" * 65)
    print(" DrugAffinity Platform — Environment & Chemistry Verification")
    print("=" * 65)
    print(f"Python Executable : {sys.executable}")
    print(f"Python Version    : {platform.python_version()}")
    print(f"Operating System  : {platform.system()} {platform.release()} ({platform.machine()})")
    print("-" * 65)

    all_passed = True

    # 1. Foundation & Data Processing
    try:
        import numpy as np
        import pandas as pd
        import pydantic
        import pydantic_settings
        print(f"[PASS] Group 1 (Foundation):")
        print(f"       - numpy            : v{np.__version__}")
        print(f"       - pandas           : v{pd.__version__}")
        print(f"       - pydantic         : v{pydantic.__version__}")
        print(f"       - pydantic-settings: v{pydantic_settings.__version__}")
    except Exception as e:
        print(f"[FAIL] Group 1 (Foundation): {e}")
        all_passed = False

    # 2. Cheminformatics (RDKit) & Computer Vision (OpenCV)
    try:
        import rdkit
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        import cv2

        # RDKit Chemical Structure Test: Parse Benzene
        benzene_smiles = "c1ccccc1"
        mol = Chem.MolFromSmiles(benzene_smiles)
        if mol is None:
            raise ValueError("RDKit failed to parse benzene SMILES!")
        
        num_atoms = mol.GetNumAtoms()
        mol_weight = Descriptors.MolWt(mol)
        canonical_smiles = Chem.MolToSmiles(mol)

        print(f"[PASS] Group 2 (Cheminformatics & Vision):")
        print(f"       - rdkit            : v{rdkit.__version__}")
        print(f"       - opencv-python    : v{cv2.__version__}")
        print(f"       - RDKit Benzene Validation:")
        print(f"           Input SMILES   : {benzene_smiles}")
        print(f"           Canonical SMILES: {canonical_smiles}")
        print(f"           Atom Count     : {num_atoms} (expected 6)")
        print(f"           Molecular Wt   : {mol_weight:.2f} g/mol")
        if num_atoms != 6:
            raise ValueError(f"Expected 6 atoms in benzene, got {num_atoms}")
    except Exception as e:
        print(f"[FAIL] Group 2 (Cheminformatics & Vision): {e}")
        all_passed = False

    # 3. Machine Learning & Visualization
    try:
        import sklearn
        from sklearn.ensemble import RandomForestRegressor
        import scipy
        import matplotlib
        import plotly

        # Quick Scikit-learn test: Instantiate Random Forest
        rf = RandomForestRegressor(n_estimators=10, random_state=42)
        print(f"[PASS] Group 3 (ML & Visualization):")
        print(f"       - scikit-learn     : v{sklearn.__version__}")
        print(f"       - scipy            : v{scipy.__version__}")
        print(f"       - matplotlib       : v{matplotlib.__version__}")
        print(f"       - plotly           : v{plotly.__version__}")
        print(f"       - RF Baseline Model: Instantiated successfully ({rf.__class__.__name__})")
    except Exception as e:
        print(f"[FAIL] Group 3 (ML & Visualization): {e}")
        all_passed = False

    # 4. API & Testing Framework
    try:
        import fastapi
        import uvicorn
        import httpx
        import pytest
        print(f"[PASS] Group 4 (API & Testing):")
        print(f"       - fastapi          : v{fastapi.__version__}")
        print(f"       - uvicorn          : v{uvicorn.__version__}")
        print(f"       - httpx            : v{httpx.__version__}")
        print(f"       - pytest           : v{pytest.__version__}")
    except Exception as e:
        print(f"[FAIL] Group 4 (API & Testing): {e}")
        all_passed = False

    print("=" * 65)
    if all_passed:
        print(">> ALL DEPENDENCY & CHEMISTRY CHECKS PASSED SUCCESSFULLY <<")
    else:
        print(">> SOME CHECKS FAILED. PLEASE REVIEW THE LOGS ABOVE. <<")
    print("=" * 65)

    return all_passed

if __name__ == "__main__":
    success = verify_all()
    sys.exit(0 if success else 1)

