import pandas as pd
import os
from experiments.experiments_chem import get_gpt2, run_experiment_smiles_return_dfa_grid_search 
from pythautomata.base_types.sequence import Sequence
from pythautomata.base_types.symbol import SymbolStr

DATASET_PATH = 'SMILES_ordered_subset_1K.csv'
RESULT_PATH = './experiments/results_smiles_error'
TABLE_LOAD_PATH = './experiments/results_smiles_error/smiles_parser_experiment_20251216_195216/table_topk30000_states3000_run0.pkl'

def smiles_to_sequence(smiles_str: str, dfa_alphabet, max_seq_length: int) -> Sequence:
    symbols = []
    smiles_str = str(smiles_str) 
    for char in smiles_str:
        sym = SymbolStr(char)
        if sym in dfa_alphabet.symbols:
            symbols.append(sym)
        else:
            symbols.append(SymbolStr('*'))
    if len(symbols) > max_seq_length:
        symbols = symbols[:max_seq_length]
    return Sequence(symbols)



if __name__ == '__main__':
    experiment_name = 'smiles_parser_experiment'
    print(f'Running SMILES experiment: {experiment_name}')
    
    MAX_SEQ_LENGTH = 100
    TOP_K_VALUES = [25000]
    MAX_STATES_VALUES = [-1]
    MAX_TIME_VALUES = [-1]
    NUMBER_OF_EXECUTIONS = 1 

    model, tokenizer, device = get_gpt2()

    run_experiment_smiles_return_dfa_grid_search(
        device, 
        model, 
        tokenizer,
        dataset_path=DATASET_PATH,
        top_k_values=TOP_K_VALUES,
        max_states_values=MAX_STATES_VALUES,
        max_time_values=MAX_TIME_VALUES,
        number_of_executions=NUMBER_OF_EXECUTIONS,
        result_path=RESULT_PATH,
        experiment_name=experiment_name,
        valid_ratio=0.5,
        max_seq_length=MAX_SEQ_LENGTH,
        smiles_to_seq_func=smiles_to_sequence,
        
        use_table=False,      
        table_load_path=TABLE_LOAD_PATH   
    )
