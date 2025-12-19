"""
Filtering transformations for language models.

This module provides various filtering strategies including top-k, nucleus (top-p),
threshold filtering, and truncation operations.
"""

import numpy as np
from typing import List, Optional, Callable, Union
from interface import LanguageModelInterface
from vocab.token import Token


class TopKTransform(LanguageModelInterface):
    """Top-k filtering with both additive and multiplicative modes."""
    
    def __init__(self, base_lm: LanguageModelInterface, k: Union[int, Callable], mode: str = "additive"):
        super().__init__(vocab=base_lm.vocab)
        self.base_lm = base_lm
        self.k = k if callable(k) else (lambda x: k)
        self.mode = mode.lower()
        if self.mode not in ["additive", "multiplicative"]:
            raise ValueError("mode must be 'additive' or 'multiplicative'")
    
    def eval(self, text: List[Token], **kwargs) -> Optional[np.ndarray]:
        """Apply top-k filtering."""
        logits = self.base_lm.eval(text, **kwargs)
        if logits is None:
            return None
        
        k_val = self.k(text)
        k_val = max(1, min(k_val, len(logits)))
        
        if self.mode == "additive":
            return self._additive_topk(logits, k_val)
        else:
            return self._multiplicative_topk(logits, k_val)
    
    def _additive_topk(self, logits: np.ndarray, k: int) -> np.ndarray:
        """Apply additive top-k filtering (set non-top-k to -inf)."""
        result = np.full_like(logits, -np.inf)
        
        # Only consider finite values for top-k selection
        finite_mask = np.isfinite(logits)
        finite_indices = np.where(finite_mask)[0]
        
        if len(finite_indices) == 0:
            return result  # All -inf
        
        effective_k = min(k, len(finite_indices))
        finite_values = logits[finite_indices]
        
        # Get top-k indices among finite values
        top_k_relative = np.argpartition(finite_values, -effective_k)[-effective_k:]
        top_k_indices = finite_indices[top_k_relative]
        
        # Set top-k positions to their original values
        result[top_k_indices] = logits[top_k_indices]
        
        return result
    
    def _multiplicative_topk(self, logits: np.ndarray, k: int) -> np.ndarray:
        """Apply multiplicative top-k filtering (set non-top-k to 0)."""
        result = np.zeros_like(logits)
        
        # Get top-k indices from all values (including -inf)
        top_k_indices = np.argpartition(logits.flatten(), -k)[-k:]
        
        # Set top-k positions to their original values
        result.flat[top_k_indices] = logits.flat[top_k_indices]
        
        return result


class NucleusTransform(LanguageModelInterface):
    """Nucleus (top-p) filtering transformation."""
    
    def __init__(self, base_lm: LanguageModelInterface, p: Union[float, Callable]):
        super().__init__(vocab=base_lm.vocab)
        self.base_lm = base_lm
        self.p = p if callable(p) else (lambda x: p)
    
    def eval(self, text: List[Token], **kwargs) -> Optional[np.ndarray]:
        """Apply nucleus (top-p) filtering."""
        probs = self.base_lm.eval(text, **kwargs)
        if probs is None:
            return None
        
        p_val = self.p(text)
        if not (0.0 <= p_val <= 1.0):
            return None  # Invalid p value
        
        # Ensure we have a probability distribution
        if not np.allclose(np.sum(probs), 1.0, atol=1e-6):
            # Not a probability distribution, normalize
            if np.any(probs < 0):
                return None  # Cannot normalize negative values
            total = np.sum(probs)
            if total <= 0:
                return None
            probs = probs / total
        
        # Sort probabilities in descending order
        sorted_indices = np.argsort(probs)[::-1]
        sorted_probs = probs[sorted_indices]
        
        # Find cumulative probabilities
        cumsum_probs = np.cumsum(sorted_probs)
        
        # Find cutoff index
        cutoff_idx = np.searchsorted(cumsum_probs, p_val) + 1
        cutoff_idx = min(cutoff_idx, len(probs))
        
        # Create result with only top-p tokens
        result = np.zeros_like(probs)
        if cutoff_idx > 0:
            selected_indices = sorted_indices[:cutoff_idx]
            result[selected_indices] = probs[selected_indices]
            
            # Renormalize
            total = np.sum(result)
            if total > 0:
                result = result / total
        
        return result


class ThresholdTransform(LanguageModelInterface):
    """Threshold filtering transformation."""
    
    def __init__(self, base_lm: LanguageModelInterface, threshold: Union[float, Callable], mode: str = "absolute"):
        super().__init__(vocab=base_lm.vocab)
        self.base_lm = base_lm
        self.threshold = threshold if callable(threshold) else (lambda x: threshold)
        self.mode = mode.lower()
        if self.mode not in ["absolute", "relative"]:
            raise ValueError("mode must be 'absolute' or 'relative'")
    
    def eval(self, text: List[Token], **kwargs) -> Optional[np.ndarray]:
        """Apply threshold filtering."""
        values = self.base_lm.eval(text, **kwargs)
        if values is None:
            return None
        
        thresh = self.threshold(text)
        
        if self.mode == "absolute":
            mask = values >= thresh
        else:  # relative
            max_val = np.max(values)
            mask = values >= (max_val * thresh)
        
        result = np.zeros_like(values)
        result[mask] = values[mask]
        
        return result


class TruncateTransform(LanguageModelInterface):
    """Truncate transformation (keep only top-n values, zero the rest)."""
    
    def __init__(self, base_lm: LanguageModelInterface, n: Union[int, Callable]):
        super().__init__(vocab=base_lm.vocab)
        self.base_lm = base_lm
        self.n = n if callable(n) else (lambda x: n)
    
    def eval(self, text: List[Token], **kwargs) -> Optional[np.ndarray]:
        """Apply truncation."""
        values = self.base_lm.eval(text, **kwargs)
        if values is None:
            return None
        
        n_val = self.n(text)
        n_val = max(0, min(n_val, len(values)))
        
        if n_val == 0:
            return np.zeros_like(values)
        
        # Get top-n indices
        top_n_indices = np.argpartition(values, -n_val)[-n_val:]
        
        result = np.zeros_like(values)
        result[top_n_indices] = values[top_n_indices]
        
        return result


# Convenience functions
def topk_transform(base_lm: LanguageModelInterface, k: Union[int, Callable], mode: str = "additive") -> TopKTransform:
    """Create a top-k filtering transformation."""
    from .chainable import make_chainable
    return make_chainable(TopKTransform(base_lm, k, mode))

def nucleus_transform(base_lm: LanguageModelInterface, p: Union[float, Callable]) -> NucleusTransform:
    """Create a nucleus filtering transformation.""" 
    from .chainable import make_chainable
    return make_chainable(NucleusTransform(base_lm, p))

def threshold_transform(base_lm: LanguageModelInterface, threshold: Union[float, Callable], mode: str = "absolute") -> ThresholdTransform:
    """Create a threshold filtering transformation."""
    from .chainable import make_chainable
    return make_chainable(ThresholdTransform(base_lm, threshold, mode))

def truncate_transform(base_lm: LanguageModelInterface, n: Union[int, Callable]) -> TruncateTransform:
    """Create a truncation transformation."""
    from .chainable import make_chainable
    return make_chainable(TruncateTransform(base_lm, n))


__all__ = [
    "TopKTransform",
    "NucleusTransform", 
    "ThresholdTransform",
    "TruncateTransform",
    "topk_transform",
    "nucleus_transform",
    "threshold_transform",
    "truncate_transform",
]