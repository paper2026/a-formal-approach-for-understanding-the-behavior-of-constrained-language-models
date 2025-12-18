from experiments.expriments_on_guiding_wfa_generator import get_torch_model, run_experiment
from src.wfa_notation_floating_point import get_scientific_notation_wfa, get_scientific_notation_alphabet

if __name__ == '__main__':
    # =========== GPT 2 ===========================
    # NOTE: GPT2 has 50257 vocab size
    experiment_name = 'rejecting_probs'
    print(f'Running experiment: {experiment_name}') 
    model, tokenizer, device = get_torch_model(model_id="gpt2")
    guide = get_scientific_notation_wfa(terminal_symbol=tokenizer.eos_token) # Used for sequences generation
    run_experiment(device, 
                   model, 
                   tokenizer, 
                   guide, 
                   reject_prob_values = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0], 
                   epsilon_delta_values = [0.1, 0.01, 0.001], 
                   number_of_executions = 3, 
                   result_path = './experiments/results_on_guiding_wfa_generator/gpt2', 
                   experiment_name=experiment_name,
                   top_k = 40000)
    print("Finished experiment")

    del model
    del tokenizer

    #================== QWEN3 1.7B ==============
    # NOTE: QWEN3 has 151669 vocab size, which means that probably the values of topk should be different in comparison to gpt2
    
    experiment_name = 'all_topk'
    print(f'Running experiment: {experiment_name}') 
    model, tokenizer, device = get_torch_model(model_id="Qwen/Qwen3-1.7B")
    guide = get_scientific_notation_wfa(terminal_symbol=tokenizer.eos_token) # Used for sequences generation
    run_experiment(
        device, 
        model, 
        tokenizer, 
        guide, 
        reject_prob_values = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0],
        epsilon_delta_values = [0.1, 0.01, 0.001], 
        number_of_executions = 3, 
        result_path = './experiments/results_on_guiding_wfa_generator/qwen3-1-7b', 
        experiment_name=experiment_name,
        top_k = 151669
    )
    print("Finished experiment")

    del model
    del tokenizer


    # ======================= QWEN3 0.6B ===============

    experiment_name = 'all_topk'
    print(f'Running experiment: {experiment_name}') 
    model, tokenizer, device = get_torch_model(model_id="Qwen/Qwen3-1.7B")
    guide = get_scientific_notation_wfa(terminal_symbol=tokenizer.eos_token) # Used for sequences generation
    run_experiment(device, 
                   model, 
                   tokenizer, 
                   guide, 
                   reject_prob_values = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0],
                   epsilon_delta_values = [0.1, 0.01, 0.001], 
                   number_of_executions = 3, 
                   result_path = './experiments/results_on_guiding_wfa_generator/qwen3-1-7b', 
                   experiment_name=experiment_name,
                   top_k = 151669)
    print("Finished experiment")

    del model
    del tokenizer
