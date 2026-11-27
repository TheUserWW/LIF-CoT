"""LIF-CoT: Layerwise Injection and Feedback for continuous reasoning."""
from .models.hybrid import HybridReasoner as LIFCoT

__version__ = '0.1.0'
__all__ = ['LIFCoT', '__version__']
