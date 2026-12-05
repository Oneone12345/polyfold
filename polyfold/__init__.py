"""PolyFold: a periodic graph neural network for polymers.

A negative-results-driven study of whether AlphaFold2's methodology transfers
to polymer property prediction.
"""

from .chem import Graph, polymer_from_smiles
from .model import PolyFold

__all__ = ["Graph", "PolyFold", "polymer_from_smiles"]
__version__ = "0.5.0"
