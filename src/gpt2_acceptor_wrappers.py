from pythautomata.abstract.probabilistic_model import ProbabilisticModel
from pythautomata.base_types.symbol import SymbolStr, Symbol
from pythautomata.base_types.sequence import Sequence
from pythautomata.base_types.alphabet import Alphabet
from collections import OrderedDict
import torch


class GPT2AcceptorWrapper(ProbabilisticModel):

    def __init__(self, alphabet: Alphabet, device: str, model, tokenizer, prompt: Sequence = Sequence()):
        self.model = model
        self.device = device
        self.tokenizer = tokenizer
        self.device = device
        self._alphabet = alphabet
        self._prompt = prompt

    @property
    def name(self) -> str:
        return "GPT_2"

    @property
    def terminal_symbol(self) -> Symbol:
        return SymbolStr(self.tokenizer.eos_token)

    @property
    def alphabet(self) -> Alphabet:
        return self._alphabet

    @property
    def output_alphabet(self) -> Alphabet:
        return [True, False]

    def sequence_probability(self, sequence: Sequence) -> float:
        raise NotImplementedError

    def log_sequence_probability(self, sequence: Sequence) -> float:
        raise NotImplementedError

    def last_token_probability(self, sequence: Sequence, symbols=None) -> float:
        if symbols is None:
            symbols = set(self._alphabet.symbols)
            symbols.add(self.terminal_symbol)
        return self._get_probability(sequence, symbols)

    # TODO: Fix interface, this should be removed from the learners and pymodelextractor as a whole
    def get_last_token_weights(self, sequence, required_suffixes):
        weights = list()
        alphabet_symbols_weights = self.last_token_probability(sequence, required_suffixes)
        for suffix in required_suffixes:
            assert suffix in alphabet_symbols_weights
        return [alphabet_symbols_weights[suffix] for suffix in required_suffixes]

    def get_last_token_weights_batch(self, sequences, required_suffixes):
        results = []
        for seq in sequences:
            results.append(self.get_last_token_weights(seq, required_suffixes))
        return results

    def build_ids_sequence_from_tokens(self, sequence):
        bos_token_id = [
            self.tokenizer.bos_token_id,
        ]

        str_prompt = [self.tokenizer.tokenize(str(x)) for x in self._prompt]
        str_prompt = [item for tokens in str_prompt for item in tokens]

        prompt_ids = self.tokenizer.convert_tokens_to_ids(str_prompt)
        sequence_ids = self.tokenizer.convert_tokens_to_ids(sequence)
        return torch.tensor(bos_token_id + prompt_ids + sequence_ids).reshape(1, -1).to(self.device)

    def tokenize_empty(self):
        bos_token_id = [
            self.tokenizer.bos_token_id,
        ]

        str_prompt = [self.tokenizer.tokenize(str(x)) for x in self._prompt]
        str_prompt = [item for tokens in str_prompt for item in tokens]

        prompt_ids = self.tokenizer.convert_tokens_to_ids(str_prompt)
        return torch.tensor(bos_token_id + prompt_ids).reshape(1, -1).to(self.device)

    def _get_probability(self, sequence):
        # Build input_ids
        if len(sequence) == 0:
            input_ids = self.tokenize_empty()
        else:
            str_seq = [self.tokenizer.tokenize(str(x)) for x in sequence]
            str_seq = [item for tokens in str_seq for item in tokens]
            input_ids = self.build_ids_sequence_from_tokens(str_seq)

        with torch.no_grad():
            output = self.model(input_ids)
            logits = output.logits[:, -1, :]  # shape: (batch_size=1, vocab_size)
            probs = torch.softmax(logits, dim=-1)  # convert to probabilities

            # Get EOS token ID
            eos_token_id = self.tokenizer.eos_token_id

            # Get probability of EOS token
            eos_prob = probs[0, eos_token_id].item()  # extract scalar float

            # Return True if probability > 0
            return eos_prob > 0

    def process_query(self, sequence: Sequence):
        return self._get_probability(sequence)

    # TODO: We should make sure that we are calculating the probabilities for the correct words
    # Since the tokenizer splits words in different ways, we should check that the probabilities
    # make sense
    def _get_symbols_probabilities_dict(self, input_ids, probs, symbols):
        # Accounting for a batch of one element:
        input_ids = input_ids[0]
        probs = probs[0]

        symbols_probabilities = {}
        for symbol in symbols:
            # tokenizer.encode = tokenizer.tokenize + tokenizer.convert_tokens_to_ids
            tokens = self.tokenizer.tokenize(str(symbol))
            token_ids = self.tokenizer.convert_tokens_to_ids(tokens)
            symbol_prob = probs[token_ids[0]]
            if len(token_ids) > 1:
                input_ids_for_token = input_ids.clone().detach()
                # Extract probabilities for the specified word from the distribution of the next token
                for i, id in enumerate(token_ids[:-1]):
                    input_ids_for_token = torch.cat([input_ids_for_token, torch.tensor([id])])
                    with torch.no_grad():
                        output = self.model(input_ids_for_token.unsqueeze(0))
                        logits = output.logits[:, -1, :]
                        next_probs = torch.softmax(logits, dim=-1)[0]
                    symbol_prob *= next_probs[token_ids[i + 1]]
            symbols_probabilities[symbol] = symbol_prob
        # symbols_probabilities = OrderedDict(symbols_probabilities)
        return symbols_probabilities


class GPT2GuidedAcceptorWrapper:

    def __init__(self, guide, alphabet: Alphabet, device: str, model, tokenizer, prompt: Sequence = Sequence()):
        self.guide = guide
        self.model = model
        self.device = device
        self.tokenizer = tokenizer
        self.device = device
        self._alphabet = alphabet
        self._prompt = prompt

    @property
    def name(self) -> str:
        return "GPT_2"

    @property
    def terminal_symbol(self) -> Symbol:
        return SymbolStr(self.tokenizer.eos_token)

    @property
    def alphabet(self) -> Alphabet:
        return self._alphabet

    @property
    def output_alphabet(self) -> Alphabet:
        return [True, False]

    def build_ids_sequence_from_tokens(self, sequence):
        bos_token_id = [
            self.tokenizer.bos_token_id,
        ]

        str_prompt = [self.tokenizer.tokenize(str(x)) for x in self._prompt]
        str_prompt = [item for tokens in str_prompt for item in tokens]

        prompt_ids = self.tokenizer.convert_tokens_to_ids(str_prompt)
        sequence_ids = self.tokenizer.convert_tokens_to_ids(sequence)
        return torch.tensor(bos_token_id + prompt_ids + sequence_ids).reshape(1, -1).to(self.device)

    def tokenize_empty(self):
        bos_token_id = [
            self.tokenizer.bos_token_id,
        ]

        str_prompt = [self.tokenizer.tokenize(str(x)) for x in self._prompt]
        str_prompt = [item for tokens in str_prompt for item in tokens]

        prompt_ids = self.tokenizer.convert_tokens_to_ids(str_prompt)
        return torch.tensor(bos_token_id + prompt_ids).reshape(1, -1).to(self.device)

    def _get_probability(self, sequence):
        # Build input_ids
        if len(sequence) == 0:
            input_ids = self.tokenize_empty()
        else:
            str_seq = [self.tokenizer.tokenize(str(x)) for x in sequence]
            str_seq = [item for tokens in str_seq for item in tokens]
            input_ids = self.build_ids_sequence_from_tokens(str_seq)

        with torch.no_grad():
            output = self.model(input_ids)
            logits = output.logits[:, -1, :]  # shape: (batch_size=1, vocab_size)
            probs = torch.softmax(logits, dim=-1)  # convert to probabilities

            # Get EOS token ID
            eos_token_id = self.tokenizer.eos_token_id

            # Get probability of EOS token
            eos_prob = probs[0, eos_token_id].item()  # extract scalar float

            # Return True if probability > 0
            return eos_prob > 0

    def process_query(self, sequence: Sequence):
        if self.guide.process_query(sequence) == False:
            return False

        return self._get_probability(sequence)


class GPT2GuidedAcceptorWrapperTopK:

    def __init__(
        self, guide, alphabet: Alphabet, device: str, model, tokenizer, prompt: Sequence = Sequence(), topk=None
    ):
        self.guide = guide
        self.model = model
        self.device = device
        self.tokenizer = tokenizer
        self.device = device
        self._alphabet = alphabet
        self._prompt = prompt
        self._topk = topk

    @property
    def name(self) -> str:
        return "GPT_2"

    @property
    def terminal_symbol(self) -> Symbol:
        return SymbolStr(self.tokenizer.eos_token)

    @property
    def alphabet(self) -> Alphabet:
        return self._alphabet

    @property
    def output_alphabet(self) -> Alphabet:
        return [True, False]

    def build_ids_sequence_from_tokens(self, sequence):
        bos_token_id = [
            self.tokenizer.bos_token_id,
        ]

        str_prompt = [self.tokenizer.tokenize(str(x)) for x in self._prompt]
        str_prompt = [item for tokens in str_prompt for item in tokens]

        prompt_ids = self.tokenizer.convert_tokens_to_ids(str_prompt)
        sequence_ids = self.tokenizer.convert_tokens_to_ids(sequence)
        return torch.tensor(bos_token_id + prompt_ids + sequence_ids).reshape(1, -1).to(self.device)

    def tokenize_empty(self):
        bos_token_id = [
            self.tokenizer.bos_token_id,
        ]

        str_prompt = [self.tokenizer.tokenize(str(x)) for x in self._prompt]
        str_prompt = [item for tokens in str_prompt for item in tokens]

        prompt_ids = self.tokenizer.convert_tokens_to_ids(str_prompt)
        return torch.tensor(bos_token_id + prompt_ids).reshape(1, -1).to(self.device)

    def _get_probability(self, sequence):
        # Build input_ids
        if len(sequence) == 0:
            input_ids = self.tokenize_empty()
        else:
            str_seq = [self.tokenizer.tokenize(str(x)) for x in sequence]
            str_seq = [item for tokens in str_seq for item in tokens]
            input_ids = self.build_ids_sequence_from_tokens(str_seq)

        with torch.no_grad():
            output = self.model(input_ids)
            logits = output.logits[:, -1, :]  # shape: (batch_size=1, vocab_size)

            # --- Apply top-k filtering ---
            if self._topk is not None and self._topk > 0:
                topk_values, topk_indices = torch.topk(logits, self._topk, dim=-1)
                mask = torch.full_like(logits, float("-inf"))
                mask.scatter_(1, topk_indices, topk_values)
                logits = mask

            # Compute probabilities over the filtered logits
            probs = torch.softmax(logits, dim=-1)

            eos_token_id = self.tokenizer.eos_token_id
            eos_prob = probs[0, eos_token_id].item()

            # Return True if EOS token is still probable (and in top-k)
            return eos_prob > 0

    def process_query(self, sequence: Sequence):
        if self.guide.process_query(sequence) == False:
            return False

        return self._get_probability(sequence)


class GPT2ComplementedGuidedAcceptorWrapperTopK:

    def __init__(
        self, guide, alphabet: Alphabet, device: str, model, tokenizer, prompt: Sequence = Sequence(), topk=None
    ):
        self.guide = guide
        self.model = model
        self.device = device
        self.tokenizer = tokenizer
        self.device = device
        self._alphabet = alphabet
        self._prompt = prompt
        self._topk = topk

    @property
    def name(self) -> str:
        return "GPT_2"

    @property
    def terminal_symbol(self) -> Symbol:
        return SymbolStr(self.tokenizer.eos_token)

    @property
    def alphabet(self) -> Alphabet:
        return self._alphabet

    @property
    def output_alphabet(self) -> Alphabet:
        return [True, False]

    def build_ids_sequence_from_tokens(self, sequence):
        bos_token_id = [
            self.tokenizer.bos_token_id,
        ]

        str_prompt = [self.tokenizer.tokenize(str(x)) for x in self._prompt]
        str_prompt = [item for tokens in str_prompt for item in tokens]

        prompt_ids = self.tokenizer.convert_tokens_to_ids(str_prompt)
        sequence_ids = self.tokenizer.convert_tokens_to_ids(sequence)
        return torch.tensor(bos_token_id + prompt_ids + sequence_ids).reshape(1, -1).to(self.device)

    def tokenize_empty(self):
        bos_token_id = [
            self.tokenizer.bos_token_id,
        ]

        str_prompt = [self.tokenizer.tokenize(str(x)) for x in self._prompt]
        str_prompt = [item for tokens in str_prompt for item in tokens]

        prompt_ids = self.tokenizer.convert_tokens_to_ids(str_prompt)
        return torch.tensor(bos_token_id + prompt_ids).reshape(1, -1).to(self.device)

    def _get_probability(self, sequence):
        # Build input_ids
        if len(sequence) == 0:
            input_ids = self.tokenize_empty()
        else:
            str_seq = [self.tokenizer.tokenize(str(x)) for x in sequence]
            str_seq = [item for tokens in str_seq for item in tokens]
            input_ids = self.build_ids_sequence_from_tokens(str_seq)

        with torch.no_grad():
            output = self.model(input_ids)
            logits = output.logits[:, -1, :]  # shape: (batch_size=1, vocab_size)

            # --- Apply top-k filtering ---
            if self._topk is not None and self._topk > 0:
                topk_values, topk_indices = torch.topk(logits, self._topk, dim=-1)
                mask = torch.full_like(logits, float("-inf"))
                mask.scatter_(1, topk_indices, topk_values)
                logits = mask

            # Compute probabilities over the filtered logits
            probs = torch.softmax(logits, dim=-1)

            eos_token_id = self.tokenizer.eos_token_id
            eos_prob = probs[0, eos_token_id].item()

            # Return True if EOS token is still probable (and in top-k)
            return eos_prob > 0

    def process_query(self, sequence: Sequence):
        if self.guide.process_query(sequence) == False:
            return False

        return not self._get_probability(sequence)


# -------------------------------------------------------------------


class TeacherFilterGPT2GuidedAcceptorWrapperTopK:

    def __init__(
        self,
        guide,
        alphabet: Alphabet,
        device: str,
        model,
        tokenizer,
        prompt: Sequence = Sequence(),
        topk=None,
        check_is_defined=True,
    ):
        self.guide = guide
        self.model = model
        self.device = device
        self.tokenizer = tokenizer
        self.device = device
        self._alphabet = alphabet
        self._prompt = prompt
        self._topk = topk
        self._check_is_defined = check_is_defined

    @property
    def name(self) -> str:
        return "GPT_2"

    @property
    def terminal_symbol(self) -> Symbol:
        return SymbolStr(self.tokenizer.eos_token)

    @property
    def alphabet(self) -> Alphabet:
        return self._alphabet

    @property
    def output_alphabet(self) -> Alphabet:
        return [True, False]

    def build_ids_sequence_from_tokens(self, sequence):
        bos_token_id = [
            self.tokenizer.bos_token_id,
        ]

        str_prompt = [self.tokenizer.tokenize(str(x)) for x in self._prompt]
        str_prompt = [item for tokens in str_prompt for item in tokens]

        prompt_ids = self.tokenizer.convert_tokens_to_ids(str_prompt)
        sequence_ids = self.tokenizer.convert_tokens_to_ids(sequence)
        return torch.tensor(bos_token_id + prompt_ids + sequence_ids).reshape(1, -1).to(self.device)

    def tokenize_empty(self):
        bos_token_id = [
            self.tokenizer.bos_token_id,
        ]

        str_prompt = [self.tokenizer.tokenize(str(x)) for x in self._prompt]
        str_prompt = [item for tokens in str_prompt for item in tokens]

        prompt_ids = self.tokenizer.convert_tokens_to_ids(str_prompt)
        return torch.tensor(bos_token_id + prompt_ids).reshape(1, -1).to(self.device)

    def _get_probability(self, sequence):
        # Build input_ids
        if len(sequence) == 0:
            input_ids = self.tokenize_empty()
        else:
            str_seq = [self.tokenizer.tokenize(str(x)) for x in sequence]
            str_seq = [item for tokens in str_seq for item in tokens]
            input_ids = self.build_ids_sequence_from_tokens(str_seq)

        with torch.no_grad():
            output = self.model(input_ids)
            logits = output.logits[:, -1, :]  # shape: (1, vocab_size)

            # --- Apply top-k filtering ---
            if self._topk is not None and self._topk > 0:
                topk_values, topk_indices = torch.topk(logits, self._topk, dim=-1)
                mask = torch.full_like(logits, float("-inf"))
                mask.scatter_(1, topk_indices, topk_values)
                logits = mask

            # Return all probabilities
            return torch.softmax(logits, dim=-1)[0]

    def check_sequence_is_defined(self, sequence: Sequence) -> bool:
        """
        A sequence is defined iff for every prefix s[:i]
        the model does NOT assign zero probability to continuing
        (i.e., EOS prob > 0).
        """
        current_prefix = []

        for symbol in sequence.value:
            current_prefix.append(symbol)

            probs = self._get_probability(current_prefix)
            eos_prob = probs[self.tokenizer.eos_token_id].item()

            if eos_prob <= 0:
                return False

        return True

    def process_query(self, sequence: Sequence):
        if self.guide.process_query(sequence) == False:
            return False

        if self._check_is_defined:
            if not self.check_sequence_is_defined(sequence):
                return False

        probs = self._get_probability(sequence)
        eos_prob = probs[self.tokenizer.eos_token_id].item()
        return eos_prob > 0


class OptimizedTeacherFilterGPT2GuidedAcceptorWrapperTopK:  # Maybe length of this name is going out of hands
    def __init__(
        self,
        guide,
        alphabet: Alphabet,
        device: str,
        model,
        tokenizer,
        prompt: str,
        topk=None,
        check_is_defined=True,
        debug=False,
    ):
        self.guide = guide
        self.model = model
        self.device = device
        self.tokenizer = tokenizer
        self.device = device
        self._alphabet = alphabet
        self._prompt = prompt
        self._topk = topk
        self._check_is_defined = check_is_defined
        self._debug = debug

    @property
    def name(self) -> str:
        return "GPT_2"

    @property
    def terminal_symbol(self) -> Symbol:
        return SymbolStr(self.tokenizer.eos_token)

    @property
    def alphabet(self) -> Alphabet:
        return self._alphabet

    @property
    def output_alphabet(self) -> Alphabet:
        return [True, False]

    def build_ids_sequence_from_tokens(self, sequence):
        if self.tokenizer.bos_token_id is None:
            bos_token_id = []
        else:
            bos_token_id = [self.tokenizer.bos_token_id]

        if self._prompt is None: 
            prompt_ids = []
        else:
            prompt_ids = self.tokenizer.encode(self._prompt, add_special_tokens=False)
        
        sequence_ids = self.tokenizer.convert_tokens_to_ids(sequence)
        return torch.tensor(bos_token_id + prompt_ids + sequence_ids).reshape(1, -1).to(self.device)

    def tokenize_empty(self):
        if self.tokenizer.bos_token_id is None:
            bos_token_id = []
        else:
            bos_token_id = [self.tokenizer.bos_token_id]
            
        prompt_ids = self.tokenizer.encode(self._prompt, add_special_tokens=False)
        return torch.tensor(bos_token_id + prompt_ids).reshape(1, -1).to(self.device)

    def _get_probability(self, sequence):
        # Build input_ids
        if len(sequence) == 0:
            input_ids = self.tokenize_empty()
        else:
            str_seq = [self.tokenizer.tokenize(str(x)) for x in sequence]
            str_seq = [item for tokens in str_seq for item in tokens]
            input_ids = self.build_ids_sequence_from_tokens(str_seq)
            input_ids = input_ids.to(self.device)

        with torch.inference_mode():
            output = self.model(input_ids)
            logits = output.logits  # shape: (1, T, vocab)

            # --- OPTIMIZED CHECK (Vectorized) ---
            if self._check_is_defined:
                # 1. Shift logits and input_ids to align predictions with targets
                # logits: predict t based on 0..t-1
                # targets: token at t
                shift_logits = logits[:, :-1, :]  # Shape: (1, T-1, Vocab)
                shift_labels = input_ids[:, 1:]  # Shape: (1, T-1)

                # 2. If using Top-K, we need to see if the target token is in the Top-K allowed
                if self._topk and self._topk > 0:
                    # Get the value of the k-th highest logit for every step
                    # We don't need the indices, just the cutoff value
                    topk_values, _ = torch.topk(shift_logits, self._topk, dim=-1)  # (1, T-1, k)
                    cutoff_values = topk_values[:, :, -1].unsqueeze(-1)  # (1, T-1, 1)

                    # Get the logit score of the actual target token
                    target_logits = torch.gather(shift_logits, -1, shift_labels.unsqueeze(-1))  # (1, T-1, 1)

                    # 3. Check if any target logit is strictly smaller than the cutoff
                    # (Meaning it would have been masked to -inf)
                    invalid_mask = target_logits < cutoff_values

                    if invalid_mask.any():
                        if self._debug:
                            print(f"\n❌ Undefined sequence detected via vector check.")
                        return False

            # --- Final Probability Calculation ---
            last_token_logits = logits[:, -1, :]

            # Apply Top-K to last token
            if self._topk is not None and self._topk > 0:
                topk_values, topk_indices = torch.topk(last_token_logits, self._topk, dim=-1)
                mask = torch.full_like(last_token_logits, float("-inf"))
                mask.scatter_(1, topk_indices, topk_values)
                last_token_logits = mask

            probs = torch.softmax(last_token_logits, dim=-1)[0]
            eos_prob = probs[self.tokenizer.eos_token_id].item()
            return eos_prob > 0

    def process_query(self, sequence: Sequence):
        if self.guide.process_query(sequence) == False:
            return False

        return self._get_probability(sequence)
