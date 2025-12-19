"""
Probabilistic models transformations.

This module provides transformations for probabilistic language models."""

from pydoc import text
import numpy as np
from typing import List, Optional
from interface import LanguageModelInterface
from vocab.token import Token

class ZeroAbsorbingTransform(LanguageModelInterface):
    """A language model that absorbs probabilities from another model."""
    
    def __init__(self, base_model: LanguageModelInterface):
        super().__init__(base_model.vocab)
        self.base_model = base_model

    def eval(self, text: List[Token], **kwargs) -> Optional[np.ndarray]:
        """Evaluate the probability of the given text using the base model."""

        if self.base_model.is_defined(text, **kwargs):
            return self.base_model.eval(text, **kwargs)
        else:
            return None
        
    def samples(self, max_length: int, N: int, **kwargs) -> dict:
        """Generate text using the base model. Prop: lang(L) = lang(absorbent(L))"""
        return self.base_model.samples(max_length=max_length, N=N, **kwargs)
    
class ZeroOneTransform(LanguageModelInterface):
    """A language model into a 0-1 error probabilistic language model."""
    
    def __init__(self, base_model: LanguageModelInterface):
        super().__init__(base_model.vocab)
        self.base_model = base_model

    def eval(self, text: List[Token], **kwargs) -> Optional[np.ndarray]:
        # get base model probabilities
        probs = self.base_model.eval(text, **kwargs)
        # apply 0-1 mask no nonterminal tokens
        for token in self.vocab.get_nonterminal_tokens():
            token_probs = self.base_model.eval(text=text + [token], **kwargs)
            probs[token] *= 0.0 if token_probs is None else 1.0
        # normalize
        total = np.sum(probs)
        if total > 0:
            return probs / total
        else:
            return None


def zero_absorbing_transform(base_lm: LanguageModelInterface) -> ZeroAbsorbingTransform:
    from .chainable import make_chainable
    return make_chainable(ZeroAbsorbingTransform(base_lm))

def zero_one_transform(base_lm: LanguageModelInterface) -> ZeroOneTransform:
    from .chainable import make_chainable
    return make_chainable(ZeroOneTransform(base_lm))

__all__ = [
    "ZeroAbsorbingTransform",
    "ZeroOneTransform",
    "zero_absorbing_transform",
    "zero_one_transform",
]
