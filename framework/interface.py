"""
Interface for language models.

This module provides the core LanguageModelInterface to avoid circular imports
between transformations and the main lm.py module.
"""

from typing import List
import numpy as np
from vocab import Token, Vocabulary


class LanguageModelInterface:
    """Interface for language models."""

    def __init__(self, vocab: Vocabulary) -> None:
        self.vocab = vocab
        if type(self).__name__ == "LanguageModelInterface":
            raise NotImplementedError("LanguageModelInterface is an abstract class.")

    # Evaluation method

    def eval(self, text: List[Token], **kwargs) -> np.ndarray | None:
        """Evaluate the model with the given text."""
        raise NotImplementedError("Subclasses must implement the eval method")
    
    # Generation method

    def gen(self, max_length: int = 1000, complete=True, **kwargs) -> List[Token] | None:
        """Generate tokens until terminal token or NaN is encountered.
        
        Args:
            max_length: Maximum length to prevent infinite loops
            **kwargs: Additional arguments passed to eval
        
        Returns:
            List[Token]: The generated tokens when terminal token is encountered, or None if NaN encountered
        """

        if self.vocab is None:
            raise ValueError("self.vocab must be set to use gen().")
        terminal_token = self.vocab.get_terminal_token()
        current_text = []
        for _ in range(max_length):
            # Get probability distribution
            probs = self.eval(current_text, **kwargs)
            # Check that it's a valid probability distribution
            if probs is not None and (np.any(probs < 0) or not np.isclose(np.sum(probs), 1.0, atol=1e-6)):
                raise ValueError(f"Invalid probability distribution {probs} for {current_text}. Probabilities must be non-negative and sum to 1.0. Gen requires the language model to be probabilistic.")
            # Check for None or NaN values
            if probs is None:
                return None
            if np.any(np.isnan(probs)):
                raise ValueError("NaN encountered in probability distribution during generation.")
            # Sample from the probability distribution (probs is already 1D)
            try:
                sampled_token = np.random.choice(len(probs), p=probs)
                # Check if terminal token was sampled
                if sampled_token == terminal_token:
                    return current_text
                # Add sampled token to current text
                current_text.append(sampled_token)
            except (ValueError, np.linalg.LinAlgError):
                # Invalid probability distribution
                return None
            
        # Max length reached without terminal
        if complete:
            return [Vocabulary.INVALID_TOKEN]
        else:
            return current_text
    
    # Language model lang
       
    def samples(self, max_length: int=None, N: int=None) -> dict:
        """Generate N samples of up to max_length tokens each."""
        if max_length is None or N is None:
            raise ValueError("Both max_length and N must be provided to lang().")
        
        samples = { 'none': [], 'inf': [], 'terminated': [] }
        for i in range(N):
            x = self.gen(max_length=max_length)
            if x is None:
                samples['none'].append(x)
            elif len(x) == 1 and x[0] == self.vocab.INVALID_TOKEN:
                samples['inf'].append(x)
            else:
                samples['terminated'].append(x)
        return samples
    
    def lang(self, max_length: int=None, N: int=None) -> dict:
        """Generate N samples of up to max_length tokens each."""
        samples = self.samples(max_length=max_length, N=N) 
        return samples['terminated'] 
      
    # Language model language distribution

    def stats(self, samples: dict, verbose: bool=True) -> dict:
        """Collect frequency statistics over samples."""
        if not samples:
            raise ValueError("Samples is empty.")

        none_count = 0
        inf_count = 0
        terminated_count = 0

        for key in samples:
            if key == 'none':
                none_count += len(samples[key])
            elif key == 'inf':
                inf_count += len(samples[key])
            elif key == 'terminated':
                terminated_count += len(samples[key])

        N = none_count + inf_count + terminated_count

        if verbose:
            print(f"\nResults after {N} samples:")
            print(f"  None returns (eval failures): {none_count} ({none_count/N*100:.1f}%)")
            print(f"  {self.vocab.INVALID_TOKEN_STR} returns (max length): {inf_count} ({inf_count/N*100:.1f}%)")
            print(f"  Terminated returns (success): {terminated_count} ({terminated_count/N*100:.1f}%)")
            print(f"  Total non-None: {inf_count + terminated_count} ({(inf_count + terminated_count)/N*100:.1f}%)")
            print(f"  True success rate (terminated): {terminated_count/N*100:.1f}%")

        return {
            'none_count': none_count,
            'inf_count': inf_count,
            'terminated_count': terminated_count,
            'N': N
        }

    # Prefix probabilities

    def prefix_probs(self, text: List[Token], **kwargs) -> dict:
        """Get prefix probabilities for the given text."""
        prefix_probabilities = {'prefix': 0.0, 'terminal': 0.0, 'invalid': False}
        prefix_proba = 1.0

        if text is None:
            raise ValueError("Text cannot be None.")
        
        # handle special case of invalid token
        if text == [self.vocab.INVALID_TOKEN]:
            prefix_probabilities['invalid'] = True
            return prefix_probabilities

        # compute prefix probabilities
        for i, token in enumerate(text):
            probs = self.eval(text[0:i], **kwargs)

            # check that it's a valid probability distribution
            if probs is not None and (np.any(probs < 0) or not np.isclose(np.sum(probs), 1.0, atol=1e-6)):
                raise ValueError(f"Invalid probability distribution {probs} for {text[0:i]}.")
            
            # check for None or NaN values
            if probs is None or np.any(np.isnan(probs)):
                return prefix_probabilities
            
            # otherwise, multiply in the probability of the current token
            prefix_proba *= probs[token]
        
        # store the prefix probability
        prefix_probabilities['prefix'] = prefix_proba

        # finally, get the terminal token probability
        probs = self.eval(text, **kwargs)
        if probs is None or np.any(np.isnan(probs)):
            return prefix_probabilities

        # store the terminal token probability
        prefix_probabilities['terminal'] = prefix_proba * probs[self.vocab.get_terminal_token()]

        return prefix_probabilities
    
    def is_defined(self, text: List[Token], **kwargs) -> bool:
        """Check if the model is defined for the given text."""
        prefix_probabilities = self.prefix_probs(text, **kwargs)
        return prefix_probabilities['prefix'] > 0.0
    
    def accept(self, text: List[Token], **kwargs) -> bool:
        """Check if the model accepts the given text."""
        prefix_probabilities = self.prefix_probs(text, **kwargs)
        return prefix_probabilities['terminal'] > 0.0