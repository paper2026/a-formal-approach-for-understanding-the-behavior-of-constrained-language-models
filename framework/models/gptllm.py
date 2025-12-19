from vocab.token import Token, Vocabulary
from typing import List
import numpy as np
from lm import LanguageModel
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

class LLMVocabulary(Vocabulary):
    """LLM vocabulary implementation compatible with the language models framework."""
    
    def __init__(self, tokenizer):

        # Call parent constructor
        super().__init__()

        # Set tokenizer
        self.tokenizer = tokenizer
        self.VOCAB_SIZE = len(tokenizer.vocab)
        
        # Create token mappings
        self.TOKENS = {}
        
        for token_str, token_id in tokenizer.vocab.items():
            self.TOKENS[token_str] = token_id
        
        # Set terminal token
        self.TERMINAL = tokenizer.eos_token if tokenizer.eos_token else "<|endoftext|>"
    
    def token_to_char(self, token: Token) -> str:
        """Convert token ID to string using the tokenizer."""
        if self.is_valid_token(token):
            return self.tokenizer.decode([token])
        if token == Vocabulary.INVALID_TOKEN:
            return Vocabulary.INVALID_TOKEN_STR
        else:
            return f"UNKNOWN({token})"
        
    def string_to_tokens(self, string):
        return self.tokenizer.encode(string)
    
    def tokens_to_string(self, tokens):
        return self.tokenizer.decode(tokens)
    
    def is_valid_token(self, token: Token) -> bool:
        """Check if token ID is valid."""
        return token in self.TOKENS.values()


class GptLLM(LanguageModel):
    def __init__(self, model_id="gpt2", device="cpu"):
        """Initialize GPT LLM with model and vocabulary."""
        
        # Initialize tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, 
                                            use_fast=True, 
                                            add_prefix_space=False, 
                                            local_files_only=True) 
        
        self.model = AutoModelForCausalLM.from_pretrained(model_id,
                                            return_dict_in_generate=True,
                                            pad_token_id=self.tokenizer.eos_token_id,
                                            local_files_only=True).to(device)
        
        self.device = device
        
        # Create LLM vocabulary
        self.llm_vocab = LLMVocabulary(self.tokenizer)
        
        # Initialize LanguageModel
        super().__init__(vocab=self.llm_vocab)
    
    def eval(self, text: List[Token], **kwargs) -> np.ndarray:
        """
        Evaluate the model on given token sequence and return logits.
        
        Args:
            text: List of token IDs
            
        Returns:
            numpy array of logits for next token prediction
        """
        # Convert token list to input tensor
        if len(text) == 0:
            # Handle empty input
            input_ids = torch.tensor([[self.tokenizer.eos_token_id]], device=self.device)
        else:
            input_ids = torch.tensor([[self.tokenizer.eos_token_id] + text], device=self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids)
            logits = outputs.logits[0, -1, :].cpu().numpy()  # Last token logits
            
        return logits
