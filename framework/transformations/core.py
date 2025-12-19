"""
Core mathematical transformations for language models.

This module provides fundamental mathematical operations that can be applied
to language model outputs: exponential, logarithmic, normalization, and softmax.
"""

import numpy as np
from typing import List, Optional, Callable
from interface import LanguageModelInterface
from vocab.token import Token


class ExpTransform(LanguageModelInterface):
    """Apply exponential transformation with optional temperature scaling."""
    
    def __init__(self, base_lm: LanguageModelInterface, temperature: Optional[Callable] = None):
        super().__init__(vocab=base_lm.vocab)
        self.base_lm = base_lm
        self.temperature = temperature or (lambda x: 1.0)
    
    def eval(self, text: List[Token], **kwargs) -> Optional[np.ndarray]:
        """Apply exponential transformation with temperature scaling."""
        logits = self.base_lm.eval(text, **kwargs)
        if logits is None:
            return None
        
        temp = self.temperature(text)
        if temp <= 0:
            return None  # Invalid temperature
        
        scaled_logits = logits / temp
        result = np.exp(scaled_logits)
        
        # Check for overflow (inf values) and return None if found
        if np.any(np.isinf(result)):
            return None
        
        return result


class LogTransform(LanguageModelInterface):
    """Apply logarithmic transformation with optional temperature scaling - inverse of exp transform."""
    
    def __init__(self, base_lm: LanguageModelInterface, temperature: Optional[Callable] = None, epsilon: float = 1e-10):
        super().__init__(vocab=base_lm.vocab)
        self.base_lm = base_lm
        self.temperature = temperature or (lambda x: 1.0)
        self.epsilon = epsilon
    
    def eval(self, text: List[Token], **kwargs) -> Optional[np.ndarray]:
        """Apply logarithmic transformation with temperature scaling - inverse of ExpTransform."""
        values = self.base_lm.eval(text, **kwargs)
        if values is None:
            return None
        
        # Ensure all values are positive
        if np.any(values <= 0):
            return None  # Cannot take log of non-positive values
        
        temp = self.temperature(text)
        if temp <= 0:
            return None  # Invalid temperature
        
        try:
            # Take log first, then multiply by temperature (inverse of exp(logits/temp))
            return np.log(values + self.epsilon) * temp
        except (ValueError, RuntimeWarning):
            return None


class NormalizeTransform(LanguageModelInterface):
    """Apply normalization (L1 or L2) to the model output."""
    
    def __init__(self, base_lm: LanguageModelInterface, norm: str = "l1", epsilon: float = 1e-10):
        super().__init__(vocab=base_lm.vocab)
        self.base_lm = base_lm
        self.norm = norm.lower()
        self.epsilon = epsilon
        if self.norm not in ["l1", "l2"]:
            raise ValueError("norm must be 'l1' or 'l2'")
    
    def eval(self, text: List[Token], **kwargs) -> Optional[np.ndarray]:
        """Apply normalization transformation."""
        values = self.base_lm.eval(text, **kwargs) 
        if values is None:
            return None
        
        if self.norm == "l1":
            norm_val = np.sum(np.abs(values))
        else:  # l2
            norm_val = np.sqrt(np.sum(values ** 2))
        
        if norm_val < self.epsilon:
            return None  # Cannot normalize zero vector
        
        return values / norm_val


class SoftmaxTransform(LanguageModelInterface):
    """Apply softmax transformation with optional temperature scaling."""
    
    def __init__(self, base_lm: LanguageModelInterface, temperature: Optional[Callable] = None):
        super().__init__(vocab=base_lm.vocab)
        self.base_lm = base_lm
        self.temperature = temperature or (lambda x: 1.0)
    
    def eval(self, text: List[Token], **kwargs) -> Optional[np.ndarray]:
        """Apply softmax transformation with temperature scaling."""
        logits = self.base_lm.eval(text, **kwargs)
        if logits is None:
            return None
        
        temp = self.temperature(text)
        if temp <= 0:
            return None
        
        # Apply temperature scaling
        scaled_logits = logits / temp
        
        # Numerical stability: subtract max to prevent overflow
        max_logit = np.max(scaled_logits)
        if not np.isfinite(max_logit):
            # Handle case where all values are -inf
            finite_mask = np.isfinite(scaled_logits)
            if np.any(finite_mask):
                max_logit = np.max(scaled_logits[finite_mask])
            else:
                # All values are -inf, return None
                return None
        
        stable_logits = scaled_logits - max_logit
        exp_logits = np.exp(stable_logits)
        
        # Handle -inf values (should become 0 in softmax)
        exp_logits[~np.isfinite(scaled_logits)] = 0.0
        
        total = np.sum(exp_logits)
        if total <= 0:
            return None
        
        return exp_logits / total


# Convenience functions for functional-style usage
def exp_transform(base_lm: LanguageModelInterface, temperature: Optional[Callable] = None) -> ExpTransform:
    """Create an exponential transformation."""
    from .chainable import make_chainable
    return make_chainable(ExpTransform(base_lm, temperature))

def log_transform(base_lm: LanguageModelInterface, temperature: Optional[Callable] = None, epsilon: float = 1e-10) -> LogTransform:
    """Create a logarithmic transformation - inverse of exp_transform."""
    from .chainable import make_chainable
    return make_chainable(LogTransform(base_lm, temperature, epsilon))

def normalize_transform(base_lm: LanguageModelInterface, norm: str = "l1", epsilon: float = 1e-10) -> NormalizeTransform:
    """Create a normalization transformation."""
    from .chainable import make_chainable
    return make_chainable(NormalizeTransform(base_lm, norm, epsilon))

def softmax_transform(base_lm: LanguageModelInterface, temperature: Optional[Callable] = None) -> SoftmaxTransform:
    """Create a softmax transformation."""
    from .chainable import make_chainable
    return make_chainable(SoftmaxTransform(base_lm, temperature))


__all__ = [
    "ExpTransform",
    "LogTransform", 
    "NormalizeTransform",
    "SoftmaxTransform",
    "exp_transform",
    "log_transform",
    "normalize_transform", 
    "softmax_transform",
]