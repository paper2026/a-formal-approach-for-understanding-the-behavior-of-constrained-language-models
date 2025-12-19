# Language Models Framework

A composable framework for building, transforming, and analyzing probabilistic language models with support for masking, filtering, and constraint-based generation.

## Overview

This framework provides a flexible architecture for working with language models through a transformation-based approach. It enables seamless composition of operations like masking, filtering, prompting, and probabilistic transformations.

## Architecture

### Core Components

```
framework/
├── interface.py          # Base LanguageModelInterface
├── lm.py                 # Main LanguageModel class with transformation methods
├── vocab/                # Vocabulary and token definitions
├── transformations/      # Transformation operations
├── masks/                # Masking utilities
├── models/               # Pre-built model implementations
└── notebooks/            # Example notebooks
```

## Key Features

### 1. Composable Transformations

The framework uses a functional composition approach where transformations return new language model instances:

```python
# Chain multiple transformations
model = (base_model
    .prompt(prompt_tokens)
    .topk_additive(k=lambda x: 50)
    .softmax(temperature=lambda x: 0.8))
```

### 2. Masking Operations

**Additive Masking**: Add constraints to logits
```python
masked_model = model.additive_masking(mask_lm)
```

**Multiplicative Masking**: Multiply probabilities with masks
```python
masked_model = model.multiplicative_masking(mask_lm)
```

### 3. Filtering Strategies

- **Top-K Filtering**: Keep only the k most probable tokens
- **Nucleus (Top-P) Filtering**: Keep tokens in the top cumulative probability p
- **Custom Masks**: Define your own masking logic

### 4. Probabilistic Transformations

- **Softmax**: Convert logits to probabilities with temperature scaling
- **Log/Exp**: Transform between log-space and linear-space
- **Normalize**: Ensure probability distributions sum to 1
- **Zero-Absorbing**: Handle undefined states with absorption semantics

## Core Modules

### `lm.py` - Main LanguageModel Class

The `LanguageModel` class extends `LanguageModelInterface` and provides method chaining for transformations:

**Transformation Methods:**
- `.prompt(prompt)` - Add prompt prefix
- `.exp(temperature)` - Exponential transformation
- `.log(temperature)` - Logarithmic transformation
- `.softmax(temperature)` - Apply softmax with temperature
- `.normalize()` - Normalize probabilities
- `.topk_additive(k)` - Top-k filtering (additive)
- `.topk_multiplicative(k)` - Top-k filtering (multiplicative)
- `.nucleus(p)` - Nucleus (top-p) sampling
- `.additive_masking(mask_lm)` - Apply additive mask
- `.multiplicative_masking(mask_lm)` - Apply multiplicative mask
- `.project(target_tokens)` - Project onto token subset
- `.zero_absorbing()` - Zero-absorbing transformation
- `.zero_one()` - Zero-one error transformation

**Mask Creation Methods:**
- `.topk_additive_mask(k)` - Create top-k additive mask
- `.topk_multiplicative_mask(k)` - Create top-k multiplicative mask
- `.nucleus_mask(p)` - Create nucleus mask

### `interface.py` - Base Interface

Defines `LanguageModelInterface` with core methods:
- `eval(text)` - Evaluate model on token sequence
- `gen(max_length, complete)` - Generate token sequences
- `samples(max_length, N)` - Generate multiple samples
- `is_defined(text)` - Check if model is defined for sequence

### `vocab/` - Vocabulary System

**Classes:**
- `Token` - Token type definition
- `Vocabulary` - Base vocabulary class with token-string mapping

**Key Methods:**
- `string_to_tokens(string)` - Convert string to token list
- `tokens_to_string(tokens)` - Convert tokens to string
- `char_to_token(char)` - Single character to token
- `token_to_char(token)` - Token to character
- `get_terminal_token()` - Get terminal/EOS token
- `get_vocab_size()` - Get vocabulary size

### `transformations/` - Transformation Operations

#### `core.py`
- `exp_transform` - Exponential transformation with temperature
- `log_transform` - Logarithmic transformation
- `softmax_transform` - Softmax with temperature scaling
- `normalize_transform` - Probability normalization

#### `filtering.py`
- `topk_transform` - Top-k filtering (additive/multiplicative)
- `nucleus_transform` - Nucleus (top-p) filtering

#### `masking.py`
- `additive_mask_transform` - Add mask to logits
- `multiplicative_mask_transform` - Multiply probabilities with mask
- `VocabularyMask` - Static vocabulary-based masking
- `ContextualMask` - Context-dependent masking

#### `conditioning.py`
- `prompt_transform` - Prepend prompt to generation

#### `translate.py`
- `project_transform` - Project onto token subset

#### `probabilistic.py`
- `zero_absorbing_transform` - Handle absorption semantics
- `zero_one_transform` - Binary error model

### `masks/` - Masking Utilities

#### `basic.py`
- `topk_additive_mask` - Top-k additive masking
- `topk_multiplicative_mask` - Top-k multiplicative masking
- `nucleus_mask` - Nucleus (top-p) masking
- `Mask` - Base mask class

#### `masknum.py`
- `MaskNumLanguageModel` - Numerical constraint masking for valid number generation

### `models/` - Pre-built Models

#### `gptllm.py`
- `GptLLM` - GPT model wrapper compatible with framework
- `LLMVocabulary` - HuggingFace tokenizer integration

#### `numgenllm.py`
- `NumGenLLM` - Number generation model with constraints
- Combines prompting, filtering, and numerical masking

## Usage Examples

### Basic Model Usage

```python
from lm import LanguageModel
from vocab import Token

# Create base model
class MyModel(LanguageModel):
    def eval(self, text, **kwargs):
        # Return logits for next token
        return logits

model = MyModel(vocab)
```

### Composing Transformations

```python
# Build a constrained generation model
constrained_model = (model
    .prompt(prompt_tokens)                    # Add prompt
    .topk_additive(k=lambda x: 100)          # Keep top 100 tokens
    .additive_masking(numerical_mask)        # Apply numerical constraints
    .softmax(temperature=lambda x: 0.9))     # Convert to probabilities

# Generate
output = constrained_model.gen(max_length=10)
```

### Using Pre-built Models

```python
from models.gptllm import GptLLM
from models.numgenllm import NumGenLLM

# Load GPT-2
llm = GptLLM(model_id="gpt2", device="cpu")

# Create number generation model
numgen = NumGenLLM(
    llm=llm,
    prompt_str="An example of real number between 0 and 1 is:",
    k=lambda x: 500,
    temperature=lambda x: 0.9
)

# Generate valid numbers
output = numgen.gen(max_length=10)
```

### Masking Specific Tokens

```python
from transformations.masking import VocabularyMask, MultiplicativeMaskTransform

# Block specific tokens (e.g., '7' and '9')
blocked_tokens = vocab.string_to_tokens(['7', '9'])
mask = VocabularyMask.block_tokens(
    blocked_tokens=blocked_tokens,
    vocab_size=vocab.get_vocab_size(),
    mode='multiplicative'
)

masked_model = MultiplicativeMaskTransform(base_lm=model, mask=mask)
```

### Zero-Absorbing Models

```python
# Handle undefined states with absorption
absorbing_model = model.zero_absorbing()

# Returns None for undefined sequences
probs = absorbing_model.eval(invalid_sequence)  # Returns None
```

## Design Principles

### 1. Immutability
Transformations return new model instances rather than modifying existing ones:
```python
model2 = model1.softmax()  # model1 unchanged
```

### 2. Composability
Operations can be chained naturally:
```python
result = model.prompt(p).topk_additive(k=50).softmax()
```

### 3. Functional Parameters
Many parameters accept callables for dynamic behavior:
```python
# Temperature varies with sequence length
model.softmax(temperature=lambda text: 1.0 / (len(text) + 1))
```

### 4. Separation of Concerns
- **Interface**: Core protocol definition
- **Transformations**: Pure transformation functions
- **Models**: Concrete implementations
- **Masks**: Constraint specifications

## Installation & Setup

```bash
# Install dependencies
pip install torch transformers numpy

# Add framework to path
import sys
sys.path.append('/path/to/framework')
```

## Advanced Features

### Context-Dependent Masking

```python
from masks.masknum import MaskNumLanguageModel

# Mask based on current generation state
numerical_mask = MaskNumLanguageModel(vocab=vocab)

# Automatically enforces number format constraints
model_with_constraints = model.additive_masking(numerical_mask)
```

### Custom Transformations

```python
from interface import LanguageModelInterface

class CustomTransform(LanguageModelInterface):
    def __init__(self, base_model):
        super().__init__(base_model.vocab)
        self.base_model = base_model
    
    def eval(self, text, **kwargs):
        logits = self.base_model.eval(text, **kwargs)
        # Apply custom transformation
        return custom_transform(logits)
```

### Sampling Multiple Outputs

```python
# Generate N samples
samples = model.samples(max_length=20, N=100)

# Access terminated and max-length samples
terminated_samples = samples['terminated']
maxed_samples = samples['max_length']

# Analyze with built-in stats
model.stats(samples)
```

## Integration with HuggingFace Models

```python
from models.gptllm import GptLLM

# Load any HuggingFace causal LM
llm = GptLLM(
    model_id="gpt2",  # or "Qwen/Qwen2.5-0.5B", etc.
    device="cuda"     # or "cpu", "mps"
)

# Use with framework transformations
enhanced = llm.topk_additive(k=lambda x: 50).softmax()
```

## Error Handling

The framework uses `None` to represent undefined states:
- `eval()` returns `None` for undefined sequences
- `gen()` returns `None` when generation fails
- Use `.is_defined(text)` to check validity

## Performance Considerations

- **NumPy Operations**: Core transformations use NumPy for efficiency
- **Lazy Evaluation**: Transformations are composed lazily
- **Caching**: Consider caching `eval()` results for repeated queries
- **Device Management**: Use appropriate device (CPU/CUDA/MPS) for models

## Contributing

When adding new components:
1. Extend `LanguageModelInterface` for new model types
2. Add transformation functions to appropriate module in `transformations/`
3. Export in `__init__.py` for easy imports
4. Follow functional composition patterns
5. Document with examples

## License

This work is licensed under a [Creative Commons Attribution 4.0 International License](http://creativecommons.org/licenses/by/4.0/).

[![CC BY 4.0](https://i.creativecommons.org/l/by/4.0/88x31.png)](http://creativecommons.org/licenses/by/4.0/)

You are free to:
- **Share** — copy and redistribute the material in any medium or format
- **Adapt** — remix, transform, and build upon the material for any purpose, even commercially

Under the following terms:
- **Attribution** — You must give appropriate credit, provide a link to the license, and indicate if changes were made. You may do so in any reasonable manner, but not in any way that suggests the licensor endorses you or your use.

## Citation

If you use this framework in your research, please cite:

```bibtex
Submitted to ICGI 2026 - A formal approach for understanding the behavior of constrained language models
(https://github.com/paper2026/a-formal-approach-for-understanding-the-behavior-of-constrained-language-models)
```

## See Also

- Example notebooks in `notebooks/` directory
- Individual module documentation in source files
- Test cases for usage patterns
