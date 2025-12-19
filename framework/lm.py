from typing import List
import numpy as np
from transformations.probabilistic import zero_absorbing_transform
from vocab import Token, Vocabulary
from interface import LanguageModelInterface

# Import transformation functions
from transformations import (
    exp_transform, log_transform, softmax_transform, normalize_transform,
    topk_transform, nucleus_transform, additive_mask_transform, 
    multiplicative_mask_transform, prompt_transform, project_transform,
    zero_absorbing_transform, zero_one_transform
)

# Import mask creation functions
from masks import (
    Mask,
    topk_additive_mask,
    topk_multiplicative_mask,
    nucleus_mask
)

# Set numpy error handling to ignore invalid and divide errors globally
np.seterr(invalid='ignore', divide='ignore')


class LanguageModel(LanguageModelInterface):

    def __init__(self, vocab: Vocabulary) -> None:
        super().__init__(vocab=vocab)

    # Transformation methods

    def prompt(self, prompt: List[Token], **kwargs) -> 'LanguageModel':
        """Return a new LanguageModel instance with the prompt set."""
        return prompt_transform(self, prompt)
    
    def exp(self, temperature: callable = None, **kwargs) -> 'LanguageModel':
        """Return a new LanguageModel instance with exponential transformation."""
        return exp_transform(self, temperature)
    
    def log(self, temperature: callable = None, **kwargs) -> 'LanguageModel':
        """Return a new LanguageModel instance with logarithmic transformation."""
        return log_transform(self, temperature)
    
    def additive_masking(self, mask_lm: 'LanguageModel', **kwargs) -> 'LanguageModel':
        """Return a new LanguageModel instance with additive masking."""
        return additive_mask_transform(self, mask_lm)
    
    def multiplicative_masking(self, mask_lm: 'LanguageModel', **kwargs) -> 'LanguageModel':
        """Return a new LanguageModel instance with multiplicative masking."""
        return multiplicative_mask_transform(self, mask_lm)
    
    def topk_additive(self, k: callable = None, **kwargs) -> 'LanguageModel':
        """Return a new LanguageModel instance that applies top-k filtering using additive masking."""
        return topk_transform(self, k, mode="additive")
    
    def topk_multiplicative(self, k: callable = None, **kwargs) -> 'LanguageModel':
        """Return a new LanguageModel instance that applies top-k filtering using multiplicative masking."""
        return topk_transform(self, k, mode="multiplicative")
    
    def nucleus(self, p: callable = None, **kwargs) -> 'LanguageModel':
        """Return a new LanguageModel instance that applies nucleus (top-p) filtering using multiplicative masking."""
        return nucleus_transform(self, p)
    
    def normalize(self, **kwargs) -> 'LanguageModel':
        """Return a new LanguageModel instance that normalizes the model output."""
        return normalize_transform(self)
    
    def softmax(self, temperature: callable = None, **kwargs) -> 'LanguageModel':
        """Return a new LanguageModel instance that applies softmax transformation with temperature scaling."""
        return softmax_transform(self, temperature)

    # Mask creation methods

    def topk_additive_mask(self, k: callable = None, **kwargs) -> 'Mask':
        """Return a new Mask instance that creates a top-k mask for additive operations."""
        return topk_additive_mask(self, k)
    
    def topk_multiplicative_mask(self, k: callable = None, **kwargs) -> 'Mask':
        """Return a new Mask instance that creates a top-k mask for multiplicative operations."""
        return topk_multiplicative_mask(self, k)
    
    def nucleus_mask(self, p: callable = None, **kwargs) -> 'Mask':
        """Return a new Mask instance that creates a nucleus (top-p) mask for multiplicative operations."""
        return nucleus_mask(self, p)
    
    # Translation methods

    def project(self, target_tokens: List[Token], **kwargs) -> 'LanguageModel':
        """Return a new LanguageModel instance that projects outputs onto the specified target tokens."""
        return project_transform(self, target_tokens)
    
    # Probabilistic methods

    def zero_absorbing(self, **kwargs) -> 'LanguageModel':
        """Return a new LanguageModel instance with zero-absorbing transformation."""
        return zero_absorbing_transform(self, **kwargs)

    def zero_one(self, **kwargs) -> 'LanguageModel':
        """Return a new LanguageModel instance with zero-one transformation."""
        return zero_one_transform(self, **kwargs)