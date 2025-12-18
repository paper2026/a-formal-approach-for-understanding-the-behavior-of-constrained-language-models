import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd
import sys

def main():
    # --- Configuración de Dispositivo ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Usando dispositivo: {device}")

    # --- Carga de Modelo y Tokenizador ---
    model_id = "gpt2"
    print(f"[*] Cargando modelo {model_id}...")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, add_prefix_space=False)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            return_dict_in_generate=True,
            pad_token_id=tokenizer.eos_token_id
        ).to(device)
        model.eval()
    except Exception as e:
        print(f"[!] Error al cargar el modelo: {e}")
        sys.exit(1)

    # --- Carga de Datos ---
    input_file = "./datasets/SMILES_dataset_labeled.csv"
    try:
        df = pd.read_csv(input_file)
        print(f"[*] Dataset cargado: {len(df)} filas.")
    except FileNotFoundError:
        print(f"[!] Error: No se encontró el archivo '{input_file}' en el directorio actual.")
        sys.exit(1)

    # --- Parámetros de Análisis ---
    k_values = [100, 250, 500]
    eos_id = tokenizer.eos_token_id
    results = []

    print("[*] Iniciando análisis de probabilidades...")

    for index, row in df.iterrows():
        smiles = str(row['SMILES'])
        
        try:
            # Tokenizar: SMILES + EOS
            input_ids = tokenizer.encode(smiles + tokenizer.eos_token, return_tensors="pt").to(device)
            
            with torch.no_grad():
                outputs = model(input_ids)
                # Logits en la posición que debería predecir el EOS (penúltima)
                logits = outputs.logits[0, -2, :] 
                
                # 1. Probabilidad Cruda
                probs_all = F.softmax(logits, dim=-1)
                prob_eos_raw = probs_all[eos_id].item()
                
                # 2. Ranking del EOS
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                ranking_eos = (sorted_indices == eos_id).nonzero(as_tuple=True)[0].item() + 1
                
                res = {
                    "smiles": smiles,
                    "eos_raw_prob": prob_eos_raw,
                    "eos_ranking": ranking_eos,
                }
                
                # 3. Cálculo de Top-K
                for k in k_values:
                    if ranking_eos <= k:
                        top_k_logits = sorted_logits[:k]
                        top_k_probs = F.softmax(top_k_logits, dim=-1)
                        rel_idx = (sorted_indices[:k] == eos_id).nonzero(as_tuple=True)[0].item()
                        prob_k = top_k_probs[rel_idx].item()
                        can_gen = True
                    else:
                        prob_k = 0.0
                        can_gen = False
                    
                    res[f"prob_topk_{k}"] = prob_k
                    res[f"can_generate_k_{k}"] = can_gen

                results.append(res)

        except Exception as e:
            print(f"[!] Error en fila {index} ({smiles}): {e}")
            continue

        # Progreso simple cada 100 filas
        if (index + 1) % 100 == 0:
            print(f"    Procesadas {index + 1}/{len(df)} filas...")

    # --- Guardado y Resumen ---
    df_results = pd.DataFrame(results)
    output_name = "analisis_gpt2_smiles.csv"
    df_results.to_csv(output_name, index=False)
    
    print("\n" + "="*50)
    print("RESUMEN DE RESULTADOS")
    print("="*50)
    for k in k_values:
        exitos = df_results[df_results[f"can_generate_k_{k}"] == True].shape[0]
        print(f"Top-K {k:3}: {exitos:4}/{len(df_results)} generables ({(exitos/len(df_results))*100:.1f}%)")
    
    print(f"\n[*] Resultados completos guardados en: {output_name}")

if __name__ == "__main__":
    main()