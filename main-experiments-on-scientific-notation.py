from experiments.expriments_on_scientific_notation_wfa import get_torch_model, run_experiment
from src.wfa_notation_floating_point import get_scientific_notation_wfa, get_scientific_notation_alphabet

if __name__ == '__main__':

    # =========== GPT 2 ===========================
    # NOTE: GPT2 has 50257 vocab size
    experiment_name = 'all_topk'
    print(f'Running experiment: {experiment_name}') 
    model, tokenizer, device = get_torch_model(model_id="gpt2")
    guide = get_scientific_notation_wfa(terminal_symbol=tokenizer.eos_token) # Used for sequences generation
    run_experiment(device, 
                   model, 
                   tokenizer, 
                   guide, 
                   top_k_values = [10, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 30000, 40000], 
                   epsilon_delta_values = [0.1, 0.01, 0.001], 
                   number_of_executions = 3, 
                   result_path = './experiments/results_on_scientific_notation/gpt2', 
                   experiment_name=experiment_name)
    print("Finished experiment")

    del model
    del tokenizer


    experiment_name = 'all_topk_w_prompt'
    print(f'Running experiment: {experiment_name}') 
    model, tokenizer, device = get_torch_model(model_id="gpt2")
    guide = get_scientific_notation_wfa(terminal_symbol=tokenizer.eos_token) # Used for sequences generation
    run_experiment(device, 
                   model, 
                   tokenizer, 
                   guide, 
                   top_k_values = [10, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 30000, 40000], 
                   epsilon_delta_values = [0.001], 
                   number_of_executions = 3, 
                   result_path = './experiments/results_on_scientific_notation/gpt2', 
                   experiment_name=experiment_name,
                   prompt = "An example of a real number between 0 and 1 is")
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
        top_k_values = [40000, 60000, 80000, 100000, 120000, 140000, 150000, 151669], 
        epsilon_delta_values = [0.1, 0.01, 0.001], 
        number_of_executions = 3, 
        result_path = './experiments/results_on_scientific_notation/qwen3-1-7b', 
        experiment_name=experiment_name,
    )
    print("Finished experiment")

    del model
    del tokenizer

    
    experiment_name = 'all_topk_w_prompt'
    print(f'Running experiment: {experiment_name}') 
    model, tokenizer, device = get_torch_model(model_id="Qwen/Qwen3-1.7B")
    guide = get_scientific_notation_wfa(terminal_symbol=tokenizer.eos_token) # Used for sequences generation
    run_experiment(device, 
                   model, 
                   tokenizer, 
                   guide, 
                   top_k_values = [40000, 60000, 80000, 100000, 120000, 140000, 150000, 151669], 
                   epsilon_delta_values = [0.001], 
                   number_of_executions = 3, 
                   result_path = './experiments/results_on_scientific_notation/qwen3-1-7b', 
                   experiment_name=experiment_name,
                   prompt = "An example of a real number between 0 and 1 is")
    print("Finished experiment")

    del model
    del tokenizer

    # ======================= QWEN3 0.6B ===============

    print("QWEN3 0.6B")
    experiment_name = 'all_topk'
    print(f'Running experiment: {experiment_name}') 
    model, tokenizer, device = get_torch_model(model_id="Qwen/Qwen3-0.6B")
    guide = get_scientific_notation_wfa(terminal_symbol=tokenizer.eos_token) # Used for sequences generation
    run_experiment(device, 
                   model, 
                   tokenizer, 
                   guide, 
                   top_k_values = [40000, 60000, 80000, 100000, 120000, 140000, 150000, 151669], 
                   epsilon_delta_values = [0.1, 0.01, 0.001], 
                   number_of_executions = 3, 
                   result_path = './experiments/results_on_scientific_notation/qwen3-0-6b', 
                   experiment_name=experiment_name)
    print("Finished experiment")

    del model
    del tokenizer


    experiment_name = 'all_topk_w_prompt'
    print(f'Running experiment: {experiment_name}') 
    model, tokenizer, device = get_torch_model(model_id="Qwen/Qwen3-0.6B")
    guide = get_scientific_notation_wfa(terminal_symbol=tokenizer.eos_token) # Used for sequences generation
    run_experiment(device, 
                   model, 
                   tokenizer, 
                   guide, 
                   top_k_values = [40000, 60000, 80000, 100000, 120000, 140000, 150000, 151669], 
                   epsilon_delta_values = [0.001], 
                   number_of_executions = 3, 
                   result_path = './experiments/results_on_scientific_notation/qwen3-0-6b', 
                   experiment_name=experiment_name,
                   prompt = "An example of a real number between 0 and 1 is")
    print("Finished experiment")

    '''
    #================== QWEN2.5-0.5B-Instruct ==============
    # NOTE: QWEN2.5 has 151665 vocab size, which means that probably the values of topk should be different in comparison to gpt2
    
    experiment_name = 'all_topk'
    print(f'Running experiment: {experiment_name}') 
    model, tokenizer, device = get_torch_model(model_id="Qwen/Qwen2.5-0.5B-Instruct")
    guide = get_scientific_notation_wfa(terminal_symbol=tokenizer.eos_token) # Used for sequences generation
    run_experiment(
        device, 
        model, 
        tokenizer, 
        guide, 
        top_k_values = [40000, 60000, 80000, 100000, 120000, 140000, 150000, 151665], 
        epsilon_delta_values = [0.1, 0.01, 0.001], 
        number_of_executions = 3, 
        result_path = './experiments/results_on_scientific_notation/qwen2_5-0_5B-Instruct', 
        experiment_name=experiment_name,
    )
    print("Finished experiment")

    del model
    del tokenizer

    
    experiment_name = 'all_topk_w_prompt'
    print(f'Running experiment: {experiment_name}') 
    model, tokenizer, device = get_torch_model(model_id="Qwen/Qwen2.5-0.5B-Instruct")
    guide = get_scientific_notation_wfa(terminal_symbol=tokenizer.eos_token) # Used for sequences generation
    run_experiment(device, 
                   model, 
                   tokenizer, 
                   guide, 
                   top_k_values = [40000, 60000, 80000, 100000, 120000, 140000, 150000, 151665], 
                   epsilon_delta_values = [0.1, 0.01, 0.001], 
                   number_of_executions = 3, 
                   result_path = './experiments/results_on_scientific_notation/qwen2_5-0_5B-Instruct', 
                   experiment_name=experiment_name,
                   prompt = "An example of a real number between 0 and 1 is")
    print("Finished experiment")

    del model
    del tokenizer
    '''