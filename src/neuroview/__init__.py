"""NeuroView: a scientific desktop workstation for neuroimaging data.

The public package deliberately stays small.  Subpackages are imported
explicitly by callers so that the domain layer can be used without pulling in
optional GUI or rendering dependencies.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
