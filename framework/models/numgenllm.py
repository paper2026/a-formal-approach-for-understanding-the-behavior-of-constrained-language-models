from lm import LanguageModel
from typing import List
from vocab import Token
import numpy as np
from transformations.core import SoftmaxTransform
from transformations.conditioning import PromptTransform
from transformations.filtering import TopKTransform
from transformations.masking import AdditiveMaskTransform
from transformations.translate import ProjectTransform
from masks.masknum import MaskNumLanguageModel

class Base(LanguageModel):
    def __init__(self, llm: LanguageModel, prompt_str: str, k=lambda x: 1):
        super().__init__(vocab=llm.vocab)
        self.llm = llm
        self.prompt_prefix = llm.vocab.string_to_tokens(prompt_str)
        self.prompt_llm = PromptTransform(base_lm=llm, prompt_prefix=self.prompt_prefix)
        self.k = k
        self.lm = TopKTransform(base_lm=self.prompt_llm, k=self.k, mode="additive")

    def eval(self, text: List[Token], **kwargs) -> np.ndarray | None:
        """Evaluate the language model on the given text."""
        return self.lm.eval(text, **kwargs)
    

class Num(LanguageModel):
    """A LanguageModel that generates numerical sequences."""
    
    def __init__(self, base_model: Base):
        self.base_model = base_model
        vocab = base_model.vocab
        super().__init__(vocab=vocab)
        self.mask_model = MaskNumLanguageModel(vocab=vocab)
        self.num_lm = AdditiveMaskTransform(self.base_model, self.mask_model)
    
    def eval(self, text: List[Token], **kwargs) -> np.ndarray | None:
        """Evaluate the language model on the given text."""
        return self.num_lm.eval(text, **kwargs)


class NumGenLLM(LanguageModel):
    """A LanguageModel that combines a base LLM with numerical sequence generation."""
    
    def __init__(self, llm: LanguageModel, prompt_str: str, k=lambda x: 1, temperature=lambda x: 1):
        # Base LLM with prompt and top-k filtering
        self.base_llm = Base(llm=llm, prompt_str=prompt_str, k=k)

        # Store parameters for reference
        self.prompt_str = prompt_str
        self.k = k
        self.temperature = temperature

        # Numerical Language Model on top of the base LLM
        self.num_llm = Num(base_model=self.base_llm)

        # Softmax transformation with temperature scaling on top of the numerical LM
        self.num_plm = SoftmaxTransform(base_lm=self.num_llm, temperature=temperature)

        # Project transformation to constrain the vocabulary
        target_tokens = [self.num_plm.vocab.char_to_token(c) for c in '0123456789.']
        self.num_gen = ProjectTransform(base_lm=self.num_plm, target_tokens=target_tokens)

        # Set model vocabulary
        super().__init__(vocab=self.num_gen.vocab)

    
    def eval(self, text: List[Token], **kwargs) -> np.ndarray | None:
        """Evaluate the language model on the given text."""
        return self.num_gen.eval(text, **kwargs)