"""
Translate transformations for language models.

This module provides functions to translate text from one language to another.
"""

import numpy as np
from typing import List, Optional
from interface import LanguageModelInterface
from vocab.token import Token, Vocabulary

class ProjectTransform(LanguageModelInterface):
    """Apply projection transformation to the model output."""
    
    # Inner vocabulary class for projection

    class InnerVocabulary(Vocabulary):
        def __init__(self, base_vocab: Vocabulary, target_tokens: List[Token]):

            if not target_tokens:
                raise ValueError("InnerVocabulary: target_tokens must not be empty.")

            # Check if terminal symbol is in target tokens
            if base_vocab.get_terminal_token() not in target_tokens:
                target_tokens.append(base_vocab.get_terminal_token())

            # Create inner vocabulary
            super().__init__()

            self.TOKENS = {}
            token_id = 0
            for token in sorted(target_tokens):
                try:
                    token_name = base_vocab.token_to_char(token)
                except KeyError:
                    raise ValueError(f"InnerVocabulary: token {token} not found in base vocabulary.")
                self.TOKENS[token_name] = token_id
                token_id += 1
            self.VOCAB_SIZE = len(self.TOKENS)
            self.TERMINAL = base_vocab.TERMINAL

    # ProjectTransform methods

    def __init__(self, base_lm: LanguageModelInterface, target_tokens: List[Token]):
        self.base_lm = base_lm
        super().__init__(vocab=self.InnerVocabulary(base_lm.vocab, target_tokens))
    
    def eval(self, text: List[Token], **kwargs) -> Optional[np.ndarray]:
        """Apply projection transformation."""

        # Map tokens from target vocabulary to base vocabulary
        base_text = []    
        for token in text:
            try:
                name = self.vocab.token_to_char(token)
            except KeyError:
                raise ValueError(f"ProjectTransform: token {token} not found in target vocabulary.")
            try:
                base_token = self.base_lm.vocab.char_to_token(name)
            except KeyError:
                raise ValueError(f"ProjectTransform: token {name} not found in base vocabulary.")
            base_text.append(base_token)

        values = self.base_lm.eval(text=base_text, **kwargs)

        if values is None:
            return None
        
        # Map values back to target vocabulary
        result = np.full(self.vocab.get_vocab_size(), -np.inf)
        for token in range(self.vocab.get_vocab_size()):
            token_name = self.vocab.token_to_char(token)
            try:
                base_token = self.base_lm.vocab.char_to_token(token_name)
            except KeyError:
                raise ValueError(f"ProjectTransform: token {token_name} not found in base vocabulary.") 
            result[token] = values[base_token]
        return result


def project_transform(base_lm: LanguageModelInterface, target_tokens: List[Token]) -> ProjectTransform:
    from .chainable import make_chainable
    return make_chainable(ProjectTransform(base_lm, target_tokens))

__all__ = [
    "ProjectTransform",
    "project_transform",
]