from typing import List

# Type alias for token
Token = int

class Vocabulary:
    """A structured vocabulary management class for language models."""

    # Class constant for undefined/invalid values
    INVALID_TOKEN = -float('inf')
    INVALID_TOKEN_STR = "<INVALID>"

    def __init__(self):
        """
        Initialize the Vocabulary class.
        Subclasses must define:
            - self.TOKENS: dict mapping string to token ID
            - self.VOCAB_SIZE: int representing vocabulary size
            - self.TERMINAL: str representing the terminal symbol
        Attempting to instantiate Vocabulary directly will raise NotImplementedError.
        """
        self.TOKENS: dict[str, Token] = None
        self.VOCAB_SIZE: int = None
        self.TERMINAL: str = None
        if type(self).__name__ == "Vocabulary":
            raise NotImplementedError("Vocabulary is an abstract base class. Subclasses must define self.TOKENS, self.VOCAB_SIZE, and self.TERMINAL.")

    def is_valid_token(self, token: Token) -> bool:
        """Check if a token is valid. Generic implementation - override in specific vocabularies."""
        return isinstance(token, int) and token >= 0
    
    def char_to_token(self, char: str) -> Token:
        """Convert a character to its corresponding token."""
        try:
            return self.TOKENS[char]
        except KeyError:
            return Vocabulary.INVALID_TOKEN

    def token_to_char(self, token: Token) -> str:
        """Convert a token to its corresponding character."""
        for char, tok in self.TOKENS.items():
            if tok == token:
                return char
        if token == Vocabulary.INVALID_TOKEN:
            return Vocabulary.INVALID_TOKEN_STR
        else:
            return f"UNKNOWN({token})"

    def string_to_tokens(self, string: str) -> List[Token]:
        """Convert a string to a list of tokens."""
        return [self.char_to_token(char) for char in string]

    def tokens_to_string(self, tokens: List[Token] | None) -> str:
        """Convert a list of tokens to a string."""
        if tokens is None:
            return "NONE"
        return ''.join([self.token_to_char(token) for token in tokens])

    def get_vocab_size(self) -> int:
        """Get the vocabulary size."""
        return self.VOCAB_SIZE

    def get_terminal_token(self) -> Token:
        """Get the terminal token."""
        return self.TOKENS[self.TERMINAL]
    
    def get_all_tokens(self) -> List[Token]:
        """Get a list of all tokens in the vocabulary."""
        return list(self.TOKENS.values())
    
    def get_nonterminal_tokens(self) -> List[Token]:
        """Get a list of all non-terminal tokens in the vocabulary."""
        nonterminal_tokens = self.get_all_tokens()
        nonterminal_tokens.remove(self.get_terminal_token())
        return nonterminal_tokens
    
    def get_all_chars(self) -> List[str]:
        """Get a list of all characters in the vocabulary."""
        return list(self.TOKENS.keys())
    

