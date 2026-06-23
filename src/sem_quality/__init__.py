"""SEM quality regression package.

This package contains a cleaned implementation of the multi-scale CNN used for
SEM-based material quality estimation in dry-coated LFP cathode granulate.

TensorFlow-dependent objects are intentionally not imported at package import
time. This keeps data utilities and lightweight tests usable in environments
where TensorFlow is not installed yet.
"""

__version__ = "0.1.0"
