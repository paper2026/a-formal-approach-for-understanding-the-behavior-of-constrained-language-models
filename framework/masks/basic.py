#!/usr/bin/env python3
"""
Basic mask classes and creation functions.
Provides mask generation functionality for various filtering operations.
"""

import numpy as np
from typing import List
from vocab import Token
from interface import LanguageModelInterface


class Mask(LanguageModelInterface):
    """Base class for all mask implementations."""
    
    def __init__(self, lm: LanguageModelInterface) -> None:
        super().__init__()
        self.lm = lm


class _TopKAdditiveMask(Mask):
    """A mask that creates a top-k mask for additive operations (0 for top-k values, -inf elsewhere)."""
    
    def __init__(self, lm: LanguageModelInterface, k: callable) -> None:
        super().__init__(lm)
        self.k = k or self._default_k
    
    def _default_k(self, text: List[Token]) -> int:
        """Default k value."""
        return 1
    
    def eval(self, text: List[Token], **kwargs) -> np.ndarray | None:
        """Create a top-k mask with 0s for top-k positions and -inf elsewhere."""
        output = self.lm.eval(text, **kwargs)
        if output is None:
            return None
        k_value = self.k(text)
        
        # Flatten output for easier processing
        flat_output = output.flatten()
        
        # Only consider finite values for top-k selection
        finite_mask = np.isfinite(flat_output)
        finite_indices = np.where(finite_mask)[0]
        finite_count = len(finite_indices)
        
        # Adjust k to not exceed the number of finite values
        effective_k = max(1, min(k_value, finite_count))
        
        # Create a mask with -inf everywhere
        mask = np.full_like(flat_output, -np.inf)
        
        if finite_count > 0:
            if effective_k >= finite_count:
                # All finite values are in top-k
                mask[finite_indices] = 0
            else:
                # Select top-k from finite values only
                finite_values = flat_output[finite_indices]
                top_k_relative = np.argpartition(finite_values, -effective_k)[-effective_k:]
                top_k_indices = finite_indices[top_k_relative]
                mask[top_k_indices] = 0
        
        # Reshape back to original shape
        return mask.reshape(output.shape)


class _TopKMultiplicativeMask(Mask):
    """A mask that creates a top-k mask for multiplicative operations (1 for top-k values, 0 elsewhere)."""
    
    def __init__(self, lm: LanguageModelInterface, k: callable) -> None:
        super().__init__(lm)
        self.k = k or self._default_k
    
    def _default_k(self, text: List[Token]) -> int:
        """Default k value."""
        return 1
    
    def eval(self, text: List[Token], **kwargs) -> np.ndarray | None:
        """Create a top-k mask with 1s for top-k positions and 0s elsewhere."""
        output = self.lm.eval(text, **kwargs)
        if output is None:
            return None
        k_value = self.k(text)
        
        # Ensure k is valid (between 1 and array size)
        array_size = output.size
        k_value = max(1, min(k_value, array_size))
        
        # Get the indices of the top-k values
        top_k_indices = np.argpartition(output.flatten(), -k_value)[-k_value:]
        
        # Create a mask with zeros everywhere except top-k positions
        mask = np.zeros_like(output.flatten())
        mask[top_k_indices] = 1
        
        # Reshape back to original shape
        return mask.reshape(output.shape)


class _NucleusMask(Mask):
    """A mask that creates a nucleus (top-p) mask for multiplicative operations (1 for nucleus values, 0 elsewhere)."""
    
    def __init__(self, lm: LanguageModelInterface, p: callable) -> None:
        super().__init__(lm)
        self.p = p or self._default_p
    
    def _default_p(self, text: List[Token]) -> float:
        """Default p value."""
        return 0.9
    
    def eval(self, text: List[Token], **kwargs) -> np.ndarray | None:
        """Create a nucleus mask with 1s for values in the top-p cumulative probability and 0s elsewhere.
        
        Assumes the language model already provides softmax probabilities.
        """
        output = self.lm.eval(text, **kwargs)
        if output is None:
            return None
        p_value = self.p(text)
        
        # Flatten the output for processing (already probabilities)
        flat_probabilities = output.flatten()
        
        # Sort indices by descending probabilities
        sorted_indices = np.argsort(-flat_probabilities)
        sorted_probabilities = flat_probabilities[sorted_indices]
        
        # Calculate cumulative probabilities
        cumulative_probs = np.cumsum(sorted_probabilities)
        
        # Find indices where cumulative probability is within p
        nucleus_mask_sorted = cumulative_probs <= p_value
        
        # Create mask with zeros everywhere except nucleus positions
        mask = np.zeros_like(flat_probabilities)
        mask[sorted_indices[nucleus_mask_sorted]] = 1
        
        # Reshape back to original shape
        return mask.reshape(output.shape)


# Mask creation functions (public API)

def topk_additive_mask(lm: LanguageModelInterface, k: callable = None) -> Mask:
    """Create a top-k mask for additive operations (0 for top-k values, -inf elsewhere).
    
    Args:
        lm: The language model to wrap
        k: Function that returns k value given input tokens
        
    Returns:
        Mask instance that generates top-k additive masks
    """
    return _TopKAdditiveMask(lm, k)


def topk_multiplicative_mask(lm: LanguageModelInterface, k: callable = None) -> Mask:
    """Create a top-k mask for multiplicative operations (1 for top-k values, 0 elsewhere).
    
    Args:
        lm: The language model to wrap
        k: Function that returns k value given input tokens
        
    Returns:
        Mask instance that generates top-k multiplicative masks
    """
    return _TopKMultiplicativeMask(lm, k)


def nucleus_mask(lm: LanguageModelInterface, p: callable = None) -> Mask:
    """Create a nucleus (top-p) mask for multiplicative operations (1 for nucleus values, 0 elsewhere).
    
    Args:
        lm: The language model to wrap
        p: Function that returns p value given input tokens
        
    Returns:
        Mask instance that generates nucleus masks
    """
    return _NucleusMask(lm, p)