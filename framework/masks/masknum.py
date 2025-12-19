import re
from typing import List
import numpy as np
from lm import LanguageModel
from vocab.token import Token, Vocabulary


class MaskNumLanguageModel(LanguageModel):
    """A LanguageModel that masks numerical sequences."""

    def __init__(self, vocab: Vocabulary):
        """Initialize the MaskNumLanguageModel."""
        super().__init__(vocab=vocab)
    
    def eval(self, text: List[Token], **kwargs) -> np.ndarray | None:
        """Evaluate the language model on the given text."""
        vocab_size = self.vocab.get_vocab_size()
        TOKENS = self.vocab.TOKENS
        result = np.full(vocab_size, -np.inf)
        # Handle empty text case
        if not text:
            result[TOKENS['0']] = 0.0
        # Handle text == [0] case
        elif text == [TOKENS['0']]:
            result[TOKENS['.']] = 0.0
        # Handle text starting with "0." case
        elif len(text) == 2 and text[0] == TOKENS['0'] and text[1] == TOKENS['.']:
            for digit in '0123456789':
                result[TOKENS[digit]] = 0.0
        # Handle text starting with "0.x"
        elif len(text) > 2:
            text_string = self.vocab.tokens_to_string(text)
            if re.fullmatch(r"0\.[0-9]+", text_string) is not None:
                for digit in '0123456789':
                    result[TOKENS[digit]] = 0.0
                result[self.vocab.get_terminal_token()] = 0.0
        return result