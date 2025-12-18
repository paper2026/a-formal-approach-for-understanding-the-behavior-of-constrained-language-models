from src.gpt2_acceptor_wrappers import OptimizedTeacherFilterGPT2GuidedAcceptorWrapperTopK
from src.custom_pac import CustomPAC, CustomPACExact
from src.parser_acceptor_wrapper import ParserAcceptorWrapper, get_smiles_alphabet
from src.dataset_smiles_generator import DatasetSMILESGenerator

from pythautomata.base_types.sequence import Sequence
from pythautomata.base_types.symbol import SymbolStr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pymodelextractor.teachers.general_teacher import GeneralTeacher
from pymodelextractor.factories.lstar_factory import LStarFactory
from pythautomata.base_types.alphabet import Alphabet
from src.custom_dfa_dot_exporting_strategy import CustomDfaDotExportingStrategy

from tqdm import tqdm
import datetime
import os
import time
import csv

torch.manual_seed(42)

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


def get_gpt2():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, add_prefix_space=False, local_files_only=False)
    model = AutoModelForCausalLM.from_pretrained(model_id, return_dict_in_generate=True, pad_token_id=tokenizer.eos_token_id).to(device)
    return model, tokenizer, device

def run_experiment_smiles(
    device,
    model,
    tokenizer,
    dataset_path='./datasets/SMILES_dataset_labeled.csv',
    top_k_values=[5, 10],
    epsilon_delta_values=[0.1, 0.05],
    number_of_executions=3,
    result_path="./results_smiles",
    experiment_name="smiles_experiment",
    valid_ratio=0.5,
    max_seq_length=75,
    max_states=500,
    max_time=500
):
    alphabet = get_smiles_alphabet()
    parser_wrapper = ParserAcceptorWrapper(alphabet, rulesToIgnore=0)

    pbar = tqdm(total=len(top_k_values) * len(epsilon_delta_values) * number_of_executions)

    
    timestamp_csv = datetime.datetime.now()
    os.makedirs(result_path, exist_ok=True)
    files_route = f"{experiment_name}_{timestamp_csv}"
    
    csv_file = os.path.join(result_path, f"{files_route}_results.csv")
    with open(csv_file, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow([
                "RunNumber", "TopK", "Epsilon", "Delta", "MaxStates", 
                "ExtractedNumberOfStates", "EquivalenceQueryCount", 
                "MembershipQueryCount", "Time(s)"
            ])

        for top_k in top_k_values:
            for epsilon_delta in epsilon_delta_values:
                for i in range(number_of_executions):                   
                    learner = LStarFactory.get_dfa_lstar_learner(max_states=max_states, max_time=max_time)

                    wrapper = OptimizedTeacherFilterGPT2GuidedAcceptorWrapperTopK(
                        parser_wrapper,
                        alphabet,
                        device,
                        model,
                        tokenizer,
                        topk=top_k,
                        check_is_defined=True,
                        debug=False,
                    )

                    gen = DatasetSMILESGenerator(
                        dataset_path=dataset_path,
                        alphabet=alphabet,
                        valid_ratio=valid_ratio,
                        max_seq_length=max_seq_length,
                        random_seed=i
                    )

                    teacher = GeneralTeacher(
                        wrapper,
                        CustomPACExact(
                            sequence_generator=gen,
                        ),
                    )

                    start_time = time.time()
                    result = learner.learn(teacher, log_hierachy=0)
                    learning_time = time.time() - start_time

                    dfa = result.model
                    extracted_number_states = len(dfa.states)
                    equivalence_query_count = result.info["equivalence_queries_count"]
                    membership_query_count = result.info["membership_queries_count"]

                    CustomDfaDotExportingStrategy().export(
                        result.model,
                        f"{result_path}/{files_route}/",
                        f"model_epsilondelta{epsilon_delta}_topk{top_k}_instance_{i}",
                    )

                    row = [
                        i, top_k, epsilon_delta, epsilon_delta, max_states,
                        extracted_number_states, equivalence_query_count,
                        membership_query_count, learning_time
                    ]
                    writer.writerow(row)
                    f.flush()
                    pbar.update()
    pbar.close()





import datetime
import time
import csv
import os
import pandas as pd
from tqdm import tqdm

import pickle
import os

import pickle
import os
import time
import csv
import datetime
from tqdm import tqdm

def run_experiment_smiles_return_dfa_grid_search(
    device,
    model,
    tokenizer,
    dataset_path='./datasets/SMILES_dataset_labeled.csv',
    top_k_values=[5, 10],
    max_states_values=[500],
    max_time_values=[500],
    number_of_executions=3,
    result_path="./results_smiles_error",
    experiment_name="smiles_experiment",
    valid_ratio=0.5,
    max_seq_length=75,
    smiles_to_seq_func=None,
    use_table=False,          
    table_load_path=None     
):
    dataset = pd.read_csv(dataset_path)
    smiles_data = dataset['SMILES'].tolist()
    parser_valid_data = dataset['parser_valid'].tolist()
    total_queries = len(smiles_data)

    alphabet = get_smiles_alphabet()
    parser_wrapper = ParserAcceptorWrapper(alphabet, rulesToIgnore=0)

    total_runs = len(top_k_values) * len(max_states_values) * len(max_time_values) * number_of_executions
    pbar = tqdm(total=total_runs)

    timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(result_path, exist_ok=True)
    files_route = f"{experiment_name}_{timestamp_str}"
    experiment_dir = os.path.join(result_path, files_route)
    os.makedirs(experiment_dir, exist_ok=True)
    
    csv_file = os.path.join(result_path, f"{files_route}_results.csv")
    
    dfa_results = []
    
    with open(csv_file, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow([
                "RunNumber", "TopK", "MaxStates", "MaxTime", 
                "ExtractedNumberOfStates", "EquivalenceQueryCount", 
                "MembershipQueryCount", "Time(s)",
                "TotalErrorRate", "V_ErrorRate", "Inv_ErrorRate"
            ])

        for top_k in top_k_values:
            for max_states in max_states_values:
                for max_time in max_time_values:
                    for i in range(number_of_executions):
                        
                        learner_args = {
                            "max_states": max_states,
                            "max_time": max_time
                        }

                        
                        if use_table and table_load_path and os.path.exists(table_load_path):
                            with open(table_load_path, 'rb') as pkl_file:
                                loaded_table = pickle.load(pkl_file)
                            print(f"[*] Learner instanciado con tabla previa de: {table_load_path}")
                        
                        learner = LStarFactory.get_dfa_lstar_learner(**learner_args)

                        wrapper = OptimizedTeacherFilterGPT2GuidedAcceptorWrapperTopK(
                            parser_wrapper, alphabet, device, model, tokenizer, topk=top_k
                        )
                        gen = DatasetSMILESGenerator(
                            dataset_path=dataset_path,
                            alphabet=alphabet,
                            valid_ratio=valid_ratio,
                            max_seq_length=max_seq_length,
                            random_seed=i,
                            smiles_to_seq_func=lambda s: smiles_to_sequence(s, alphabet, max_seq_length)
                        )
                        teacher = GeneralTeacher(
                                                wrapper,
                                                CustomPACExact(
                                                    sequence_generator=gen,
                                                    smiles_to_seq_func=lambda s: smiles_to_sequence(s, alphabet, max_seq_length)))

                        start_time = time.time()
                        result = learner.learn(teacher, log_hierachy=0) 
                        learning_time = time.time() - start_time
                        
                        dfa = result.model
                        table_to_save = result.info.get("observation_table")

                        if table_to_save is not None:
                            table_name = f"table_topk{top_k}_states{max_states}_run{i}.pkl"
                            save_path = os.path.join(experiment_dir, table_name)
                            with open(save_path, 'wb') as pkl_out:
                                pickle.dump(table_to_save, pkl_out)


                        error_count = 0; v_total = 0; v_error = 0; inv_total = 0; inv_error = 0
                        
                        failed_positives = [] 

                        for idx in range(total_queries):
                            original_smiles = smiles_data[idx]
                            seq = smiles_to_seq_func(original_smiles, alphabet, max_seq_length)
                            dfa_accepts = dfa.process_query(seq)
                            is_valid = wrapper.process_query(seq)

                            
                            if is_valid:
                                v_total += 1
                                if not dfa_accepts: 
                                    v_error += 1
                                    error_count += 1
                                    failed_positives.append({
                                        "original_index": idx,
                                        "SMILES": original_smiles,
                                        "parser_label": True,
                                        "dfa_prediction": False,
                                        "length": len(original_smiles)
                                    })
                            else:
                                inv_total += 1
                                if dfa_accepts: 
                                    inv_error += 1
                                    error_count += 1
                        
                        if failed_positives:
                            df_failed = pd.DataFrame(failed_positives)
                            df_failed = df_failed.sort_values(by="original_index")
                            
                            failed_csv_name = f"failed_positives_topk{top_k}_run{i}.csv"
                            save_path_failed = os.path.join(experiment_dir, failed_csv_name)
                            df_failed.to_csv(save_path_failed, index=False)
                            
                            print(f"[*] Reporte de fallas generado: {len(failed_positives)} casos en {failed_csv_name}")


                        
                        total_err = (error_count / total_queries) * 100
                        v_err_rate = (v_error / v_total * 100) if v_total > 0 else 0
                        inv_err_rate = (inv_error / inv_total * 100) if inv_total > 0 else 0

                        extracted_number_states = len(dfa.states)
                        eq_queries = result.info["equivalence_queries_count"]
                        mem_queries = result.info["membership_queries_count"]

                        export_name = f"model_topk{top_k}_states{max_states}_run{i}"
                        CustomDfaDotExportingStrategy().export(
                            dfa, experiment_dir, export_name
                        )

                        writer.writerow([
                            i, top_k, max_states, max_time,
                            extracted_number_states, eq_queries,
                            mem_queries, learning_time,
                            round(total_err, 4), round(v_err_rate, 4), round(inv_err_rate, 4)
                        ])

                        print(f"\n--- Run (T: {top_k}, S: {max_states}) Finished ---")
                        print(f"Total Error: {total_err:.2f}% | V: {v_err_rate:.2f}% | Inv: {inv_err_rate:.2f}%")

                        print(f"\n" + "─" * 60)
                        print(f"EVALUATION RESULTS (Run {i})")
                        print(f"─" * 60)
                        print(f"  ▸ Total Error:      {total_err:6.2f}%")
                        print(f"  ▸ Valid Error:  {v_err_rate:6.2f}%  (False Negatives)")
                        print(f"  ▸ Invalid Error:{inv_err_rate:6.2f}%  (False Positives)")
                        print(f"─" * 60)
                        
                        f.flush()
                        pbar.update()

    pbar.close()
    return dfa_results