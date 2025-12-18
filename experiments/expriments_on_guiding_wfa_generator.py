from src.wfa_guides import get_floating_point_wfa_01, floating_point_alphabet
from src.pdfa_acceptor_wrapper import PDFAAcceptorWrapper
from src.gpt2_acceptor_wrappers import GPT2AcceptorWrapper, GPT2GuidedAcceptorWrapper, GPT2GuidedAcceptorWrapperTopK, TeacherFilterGPT2GuidedAcceptorWrapperTopK, OptimizedTeacherFilterGPT2GuidedAcceptorWrapperTopK
from src.custom_pac import CustomPAC
from src.custom_guiding_wdfa_sequence_generator import CustomGuidingWDFASequenceGenerator
from src.wfa_notation_floating_point import get_scientific_notation_wfa, get_scientific_notation_alphabet

import torch
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer

from pythautomata.model_comparators.moore_machine_comparison_strategy import MooreMachineComparisonStrategy
from pythautomata.model_exporters.dot_exporters.wfa_dot_exporting_strategy import WFADotExportingStrategy
from pythautomata.model_comparators.dfa_comparison_strategy import DFAComparisonStrategy
from pymodelextractor.teachers.general_teacher import GeneralTeacher
from pythautomata.automata_definitions.sample_moore_machines import SampleMooreMachines
from pythautomata.automata_definitions.tomitas_grammars import TomitasGrammars
from pymodelextractor.learners.observation_table_learners.translators.\
    fa_observation_table_translator import FAObservationTableTranslator
from pythautomata.utilities.nicaud_dfa_generator import generate_dfa
from pythautomata.base_types.alphabet import Alphabet

from src.general_lstar_learner import GeneralLStarLearner
from src.custom_dfa_dot_exporting_strategy import CustomDfaDotExportingStrategy
from tqdm import tqdm
import datetime
import os
import time
import csv

torch.manual_seed(42)

def get_torch_model(model_id="gpt2"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device: ", device)

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, add_prefix_space=False, local_files_only = False) # without prefix space
    model = AutoModelForCausalLM.from_pretrained(model_id,
                                            return_dict_in_generate=True,
                                            pad_token_id=tokenizer.eos_token_id).to(device)

    return model, tokenizer, device

def run_experiment(
    device,
    model,
    tokenizer,
    guide,
    reject_prob_values,
    epsilon_delta_values,
    number_of_executions,
    result_path,
    experiment_name,
    prompt=None,
    top_k=40000 # Default value for GPT-2, change for other models accordingly
):
    pbar = tqdm(total=len(reject_prob_values) * len(epsilon_delta_values) * number_of_executions)
    
    timestamp_csv = datetime.datetime.now()
    os.makedirs(result_path, exist_ok=True)

    files_route = f"{experiment_name}_{timestamp_csv}"
    
    csv_file = os.path.join(result_path, f"{files_route}_results.csv")
    with open(csv_file, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(
                [
                    "RunNumber",
                    "TopK",
                    "RejectProb",
                    "Epsilon",
                    "Delta",
                    "MaxStates",
                    "ExtractedNumberOfStates",
                    "EquivalenceQueryCount",
                    "MembershipQueryCount",
                    "Time(s)",
                    "StoppedByBound",
                ]
            )
        
        for reject_prob in reject_prob_values:
            for epsilon_delta in epsilon_delta_values:
                for i in range(number_of_executions):                   
                    max_states = 11
                    max_query_length = -1 # No bound for query length
                    max_time = 500 # seconds
                    learner = GeneralLStarLearner(FAObservationTableTranslator(), max_states, max_query_length, 
                                   max_time)

                    wrapped_guide = PDFAAcceptorWrapper(guide, guide.alphabet)  # Used in the GPT2 Wrapper
                    wrapper = OptimizedTeacherFilterGPT2GuidedAcceptorWrapperTopK(
                        wrapped_guide,
                        guide.alphabet,
                        device,
                        model,
                        tokenizer,
                        topk=top_k, # Hardcoded topk value
                        check_is_defined=True,
                        debug=False,
                        prompt=prompt,
                    )

                    # Change random seed in generator to get more robust results
                    gen = CustomGuidingWDFASequenceGenerator(guide, max_seq_length=1, 
                                                             random_stop_proba=0.0, 
                                                             random_seed=i,
                                                            rejecting_word_prob=reject_prob)  
                    # Max seq length is a unused parameter that should be fixed in the generator
                    teacher = GeneralTeacher(
                        wrapper,
                        CustomPAC(
                            guide.alphabet,
                            compute_epsilon_star=False,
                            epsilon=epsilon_delta,
                            delta=epsilon_delta,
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
                    bound = result.info['stopped_by_bound']

                    # Export the learned DFA
                    CustomDfaDotExportingStrategy().export(
                        result.model,
                        f"{result_path}/{files_route}/",
                        f"model_epsilondelta{epsilon_delta}_topk{top_k}_instance_{i}",
                    )

                    # Save information in csv
                    row = [
                        i,
                        top_k,
                        reject_prob,
                        epsilon_delta,
                        epsilon_delta,
                        max_states,
                        extracted_number_states,
                        equivalence_query_count,
                        membership_query_count,
                        learning_time,
                        bound
                    ]
                    writer.writerow(row)
                    f.flush()

                    pbar.update()
    pbar.close()