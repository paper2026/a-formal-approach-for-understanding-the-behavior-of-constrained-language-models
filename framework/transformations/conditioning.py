"""
Conditioning transformations for language models.

This module provides transformations that condition model behavior on prompts,
context, or other input-dependent factors.
"""

import numpy as np
from typing import List, Optional, Callable, Dict, Any
from interface import LanguageModelInterface
from vocab.token import Token


class PromptTransform(LanguageModelInterface):
    """Add a fixed prompt prefix to all evaluations."""
    
    def __init__(self, base_lm: LanguageModelInterface, prompt_prefix: List[Token]):
        super().__init__(vocab=base_lm.vocab)
        self.base_lm = base_lm
        self.prompt_prefix = prompt_prefix
    
    def eval(self, text: List[Token], **kwargs) -> Optional[np.ndarray]:
        """Evaluate with prompt prefix added."""
        full_text = self.prompt_prefix + text
        return self.base_lm.eval(full_text, **kwargs)


class ContextTransform(LanguageModelInterface):
    """Apply context-dependent transformations."""
    
    def __init__(self, base_lm: LanguageModelInterface, context_handler: Callable[[List[Token]], Dict[str, Any]]):
        super().__init__(vocab=base_lm.vocab)
        self.base_lm = base_lm
        self.context_handler = context_handler
    
    def eval(self, text: List[Token], **kwargs) -> Optional[np.ndarray]:
        """Evaluate with context-dependent modifications."""
        context = self.context_handler(text)
        updated_kwargs = {**kwargs, **context}
        return self.base_lm.eval(text, **updated_kwargs)


# Convenience functions
def prompt_transform(base_lm: LanguageModelInterface, prompt_prefix: List[Token]) -> PromptTransform:
    """Create a prompt conditioning transformation."""
    from .chainable import make_chainable
    return make_chainable(PromptTransform(base_lm, prompt_prefix))

def context_transform(base_lm: LanguageModelInterface, context_handler: Callable[[List[Token]], Dict[str, Any]]) -> ContextTransform:
    """Create a context-dependent transformation."""
    from .chainable import make_chainable
    return make_chainable(ContextTransform(base_lm, context_handler))


__all__ = [
    "PromptTransform",
    "ContextTransform",
    "prompt_transform", 
    "context_transform",
]