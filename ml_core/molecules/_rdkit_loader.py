"""Typed runtime loader for local RDKit modules.

Uses ``importlib.import_module`` so ``mypy`` does not attempt to parse upstream
``rdkit-stubs/Chem/rdMolDescriptors.pyi`` (which ships a Boost.Python syntax bug
in ``rdkit==2026.9.3``). Runtime behavior is identical to standard RDKit imports.
"""

from __future__ import annotations

import importlib
from typing import Any

RDKitMol = Any

Chem: Any = importlib.import_module("rdkit.Chem")
DataStructs: Any = importlib.import_module("rdkit.DataStructs")
RDConfig: Any = importlib.import_module("rdkit.RDConfig")
RDLogger: Any = importlib.import_module("rdkit.RDLogger")

BRICS: Any = importlib.import_module("rdkit.Chem.BRICS")
Crippen: Any = importlib.import_module("rdkit.Chem.Crippen")
Descriptors: Any = importlib.import_module("rdkit.Chem.Descriptors")
FilterCatalog: Any = importlib.import_module("rdkit.Chem.FilterCatalog")
Lipinski: Any = importlib.import_module("rdkit.Chem.Lipinski")
QED: Any = importlib.import_module("rdkit.Chem.QED")
rdChemReactions: Any = importlib.import_module("rdkit.Chem.rdChemReactions")
rdDepictor: Any = importlib.import_module("rdkit.Chem.rdDepictor")
rdFingerprintGenerator: Any = importlib.import_module("rdkit.Chem.rdFingerprintGenerator")
rdMolDescriptors: Any = importlib.import_module("rdkit.Chem.rdMolDescriptors")
rdMolDraw2D: Any = importlib.import_module("rdkit.Chem.Draw.rdMolDraw2D")

__all__ = [
    "BRICS",
    "Chem",
    "Crippen",
    "DataStructs",
    "Descriptors",
    "FilterCatalog",
    "Lipinski",
    "QED",
    "RDConfig",
    "RDKitMol",
    "RDLogger",
    "rdChemReactions",
    "rdDepictor",
    "rdFingerprintGenerator",
    "rdMolDescriptors",
    "rdMolDraw2D",
]
