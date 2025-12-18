from pythautomata.abstract.probabilistic_model import ProbabilisticModel
from pythautomata.base_types.symbol import SymbolStr, Symbol
from pythautomata.base_types.sequence import Sequence
from pythautomata.base_types.alphabet import Alphabet
from collections import OrderedDict
import torch

class GPT2MooreWrapper: 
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
        mask=None,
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
        self._mask = mask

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
        return [SymbolStr("1"), SymbolStr("0"), SymbolStr("⊥")]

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
                        return SymbolStr("0")

            # --- Final Probability Calculation ---
            last_token_logits = logits[:, -1, :]

            # Apply Top-K to last token
            if self._topk is not None and self._topk > 0:
                topk_values, topk_indices = torch.topk(last_token_logits, self._topk, dim=-1)
                mask = torch.full_like(last_token_logits, float("-inf"))
                mask.scatter_(1, topk_indices, topk_values)
                last_token_logits = mask

            probs = torch.softmax(last_token_logits, dim=-1)[0]
            
            # --- Alphabet zero-probability check ---
            alphabet_token_ids = [
                self.tokenizer.convert_tokens_to_ids(str(sym))
                for sym in self.get_allowed_symbols(sequence)
            ]
            if alphabet_token_ids:
                alphabet_probs = probs[alphabet_token_ids]

            
                if torch.all(alphabet_probs == 0):
                    print("None")
                    if self._debug:
                        print("❌ All alphabet token probabilities are zero → bottom")
                    return SymbolStr("⊥")
                print(alphabet_probs)
                

            eos_prob = probs[self.tokenizer.eos_token_id].item()
            if eos_prob > 0:
                return SymbolStr("1")
            else:
                return SymbolStr("0")
                

    def process_query(self, sequence: Sequence):
        if self.guide.process_query(sequence) == False:
            return SymbolStr("0")

        return self._get_probability(sequence)
    
    def get_allowed_symbols(self, sequence):
        #word = Sequence()
        first_state = list(filter(lambda x: x.initial_weight ==
                        1, self._mask.weighted_states))[0]
        symbols, weights, next_states = first_state.get_all_symbol_weights()
        #next_symbol = self._sort_valid_symbol(symbols, weights, only_accepted)
        
        for symbol in sequence:
            #word += symbol
            i = symbols.index(symbol)
            next_state = next_states[i]
            symbols, weights, next_states = next_state.get_all_symbol_weights()
            #next_symbol = self._sort_valid_symbol(symbols, weights, only_accepted)

        selected_symbols = []
        for i,w in enumerate(weights):
            if w>0:  
                selected_symbols.append(symbols[i])

        print(sequence, selected_symbols)

        return selected_symbols
