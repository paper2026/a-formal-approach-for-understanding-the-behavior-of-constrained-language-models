from experiments.experiments_chem import get_gpt2, run_experiment_smiles
from src.parser_acceptor_wrapper import get_smiles_alphabet
import pandas as pd

if __name__ == '__main__':
    experiment_name = 'smiles_parser_experiment'
    print(f'Running SMILES experiment: {experiment_name}') 
    
    model, tokenizer, device = get_gpt2()
    
    run_experiment_smiles(
        device, 
        model, 
        tokenizer,
        dataset_path='SMILES_dataset_labeled.csv',
        top_k_values=[7000, 10000, 15000],
        epsilon_delta_values=[0.1, 0.01, 0.001, 0.0001], 
        number_of_executions=3, 
        result_path='./experiments/results_smiles',
        experiment_name=experiment_name,
        valid_ratio=0.5,
        max_seq_length=75
    )


    
