"""
Masking transformations for language models.

This module provides various masking strategies including additive, multiplicative,
and custom masking operations with utility functions for common masking patterns.
"""

import numpy as np
from typing import List, Optional, Callable, Union
from interface import LanguageModelInterface
from vocab.token import Token


class AdditiveMaskTransform(LanguageModelInterface):
    """Apply additive masking (add mask values to logits)."""
    
    def __init__(self, base_lm: LanguageModelInterface, mask: Union[LanguageModelInterface, Callable, np.ndarray]):
        super().__init__(vocab=base_lm.vocab)
        self.base_lm = base_lm
        self.mask = mask
    
    def eval(self, text: List[Token], **kwargs) -> Optional[np.ndarray]:
        """Apply additive masking."""
        logits = self.base_lm.eval(text, **kwargs)
        if logits is None:
            return None
        
        mask_values = self._get_mask_values(text, **kwargs)
        if mask_values is None:
            return None
        
        if mask_values.shape != logits.shape:
            return None  # Shape mismatch
        
        return logits + mask_values
    
    def _get_mask_values(self, text: List[Token], **kwargs) -> Optional[np.ndarray]:
        """Get mask values from various mask types."""
        if isinstance(self.mask, LanguageModelInterface):
            return self.mask.eval(text, **kwargs)
        elif callable(self.mask):
            return self.mask(text)
        elif isinstance(self.mask, np.ndarray):
            return self.mask
        else:
            return None


class MultiplicativeMaskTransform(LanguageModelInterface):
    """Apply multiplicative masking (multiply logits by mask values)."""
    
    def __init__(self, base_lm: LanguageModelInterface, mask: Union[LanguageModelInterface, Callable, np.ndarray]):
        super().__init__(vocab=base_lm.vocab)
        self.base_lm = base_lm
        self.mask = mask
    
    def eval(self, text: List[Token], **kwargs) -> Optional[np.ndarray]:
        """Apply multiplicative masking safely."""
        logits = self.base_lm.eval(text, **kwargs)
        if logits is None:
            return None
        
        mask_values = self._get_mask_values(text, **kwargs)
        if mask_values is None:
            return None
        
        if mask_values.shape != logits.shape:
            return None  # Shape mismatch
        
        # Safe multiplicative masking to avoid -inf * 0 = NaN
        result = np.zeros_like(logits)
        valid_mask = mask_values != 0
        result[valid_mask] = logits[valid_mask] * mask_values[valid_mask]
        
        return result
    
    def _get_mask_values(self, text: List[Token], **kwargs) -> Optional[np.ndarray]:
        """Get mask values from various mask types."""
        if isinstance(self.mask, LanguageModelInterface):
            return self.mask.eval(text, **kwargs)
        elif callable(self.mask):
            return self.mask(text)
        elif isinstance(self.mask, np.ndarray):
            return self.mask
        else:
            return None


class CustomMaskTransform(LanguageModelInterface):
    """Apply custom masking with user-defined combination function."""
    
    def __init__(self, base_lm: LanguageModelInterface, mask: Union[LanguageModelInterface, Callable, np.ndarray],
                 combiner: Callable[[np.ndarray, np.ndarray], np.ndarray]):
        super().__init__(vocab=base_lm.vocab)
        self.base_lm = base_lm
        self.mask = mask
        self.combiner = combiner
    
    def eval(self, text: List[Token], **kwargs) -> Optional[np.ndarray]:
        """Apply custom masking."""
        logits = self.base_lm.eval(text, **kwargs)
        if logits is None:
            return None
        
        mask_values = self._get_mask_values(text, **kwargs)
        if mask_values is None:
            return None
        
        if mask_values.shape != logits.shape:
            return None
        
        try:
            return self.combiner(logits, mask_values)
        except Exception:
            return None
    
    def _get_mask_values(self, text: List[Token], **kwargs) -> Optional[np.ndarray]:
        """Get mask values from various mask types."""
        if isinstance(self.mask, LanguageModelInterface):
            return self.mask.eval(text, **kwargs)
        elif callable(self.mask):
            return self.mask(text)
        elif isinstance(self.mask, np.ndarray):
            return self.mask
        else:
            return None


# Utility mask generators
class VocabularyMask:
    """Generate masks based on vocabulary constraints."""
    
    @staticmethod
    def allow_tokens(allowed_tokens: List[int], vocab_size: int, mode: str = "additive") -> np.ndarray:
        """Create mask that allows only specified tokens."""
        if mode == "additive":
            mask = np.full(vocab_size, -np.inf)
            mask[allowed_tokens] = 0.0
        else:  # multiplicative
            mask = np.zeros(vocab_size)
            mask[allowed_tokens] = 1.0
        return mask
    
    @staticmethod
    def block_tokens(blocked_tokens: List[int], vocab_size: int, mode: str = "additive") -> np.ndarray:
        """Create mask that blocks specified tokens."""
        if mode == "additive":
            mask = np.zeros(vocab_size)
            mask[blocked_tokens] = -np.inf
        else:  # multiplicative
            mask = np.ones(vocab_size)
            mask[blocked_tokens] = 0.0
        return mask
    
    @staticmethod
    def allow_range(start: int, end: int, vocab_size: int, mode: str = "additive") -> np.ndarray:
        """Create mask that allows tokens in a range."""
        allowed = list(range(max(0, start), min(vocab_size, end)))
        return VocabularyMask.allow_tokens(allowed, vocab_size, mode)


class ContextualMask:
    """Generate context-dependent masks."""
    
    @staticmethod
    def length_based_mask(max_length: int, vocab_size: int, terminal_token: int, mode: str = "additive") -> Callable:
        """Create mask that forces terminal token after max_length."""
        def mask_fn(text: List[Token]) -> np.ndarray:
            if len(text) >= max_length:
                # Force terminal token
                return VocabularyMask.allow_tokens([terminal_token], vocab_size, mode)
            else:
                # Block terminal token
                return VocabularyMask.block_tokens([terminal_token], vocab_size, mode)
        return mask_fn
    
    @staticmethod
    def pattern_based_mask(pattern_checker: Callable[[List[Token]], List[int]], 
                          vocab_size: int, mode: str = "additive") -> Callable:
        """Create mask based on current pattern in text."""
        def mask_fn(text: List[Token]) -> np.ndarray:
            allowed_tokens = pattern_checker(text)
            return VocabularyMask.allow_tokens(allowed_tokens, vocab_size, mode)
        return mask_fn


# Convenience functions
def additive_mask_transform(base_lm: LanguageModelInterface, mask: Union[LanguageModelInterface, Callable, np.ndarray]) -> AdditiveMaskTransform:
    """Create an additive mask transformation."""
    from .chainable import make_chainable
    return make_chainable(AdditiveMaskTransform(base_lm, mask))

def multiplicative_mask_transform(base_lm: LanguageModelInterface, mask: Union[LanguageModelInterface, Callable, np.ndarray]) -> MultiplicativeMaskTransform:
    """Create a multiplicative mask transformation."""
    from .chainable import make_chainable
    return make_chainable(MultiplicativeMaskTransform(base_lm, mask))

def custom_mask_transform(base_lm: LanguageModelInterface, mask: Union[LanguageModelInterface, Callable, np.ndarray],
                         combiner: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> CustomMaskTransform:
    """Create a custom mask transformation."""
    from .chainable import make_chainable
    return make_chainable(CustomMaskTransform(base_lm, mask, combiner))


__all__ = [
    "AdditiveMaskTransform",
    "MultiplicativeMaskTransform",
    "CustomMaskTransform", 
    "VocabularyMask",
    "ContextualMask",
    "additive_mask_transform",
    "multiplicative_mask_transform",
    "custom_mask_transform",
]