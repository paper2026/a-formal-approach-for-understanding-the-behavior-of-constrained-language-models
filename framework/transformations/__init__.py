"""
Language Model Transformations Library

A comprehensive library of transformation functions and classes that can be applied
to any LanguageModel instance. Organized by category for easy discovery and use.

Categories:
- Core: Basic mathematical transformations (exp, log, normalize, softmax)
- Filtering: Top-k, nucleus, threshold filtering
- Masking: Additive and multiplicative masking operations  
- Sampling: Various sampling strategies and utilities
- Conditioning: Prompt-based and context-aware transformations
- Composition: Utilities for chaining and combining transformations
- Analysis: Inspection and debugging transformations
- Translate: Transformation functions for mapping outputs to specific token sets
"""

from .core import *
from .filtering import *
from .masking import *
from .conditioning import *
from .translate import *
from .probabilistic import *

__version__ = "1.0.0"
__all__ = [
    # Core transformations
    "exp_transform",
    "log_transform", 
    "normalize_transform",
    "softmax_transform",
    
    # Filtering transformations
    "topk_transform",
    "nucleus_transform",
    "threshold_transform",
    "truncate_transform",
    
    # Masking transformations
    "additive_mask_transform",
    "multiplicative_mask_transform",
    "custom_mask_transform",
    
    # Sampling transformations
    "temperature_sample",
    "greedy_sample",
    "beam_sample",
    
    # Conditioning transformations
    "prompt_transform",
    "context_transform",
    
    # Composition utilities
    "chain_transforms",
    "parallel_transforms",
    "conditional_transform",
    
    # Analysis transformations
    "inspect_transform",
    "debug_transform",
    "profile_transform",

    # Translation transformations
    "project_transform",

    # Probabilistic transformations
    "zero_absorbing_transform",
    "zero_one_transform",
]