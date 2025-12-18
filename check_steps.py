import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd
import sys

def analyze_group(smiles_list, k_values, model, tokenizer, device, group_name):
    """Función auxiliar con manejo de listas vacías"""
    results = []
    
    # Si la lista está vacía, devolvemos un DataFrame con las columnas correctas pero vacío
    if not smiles_list:
        cols = ["smiles"] + [f"generable_k_{k}" for k in k_values]
        return pd.DataFrame(columns=cols)

    for mol_idx, smiles in enumerate(smiles_list):
        full_text = smiles + tokenizer.eos_token
        input_ids = tokenizer.encode(full_text, return_tensors="pt").to(device)
        can_generate = {k: True for k in k_values}
        
        with torch.no_grad():
            outputs = model(input_ids)
            logits = outputs.logits[0]

        for i in range(len(input_ids[0]) - 1):
            target_token_id = input_ids[0, i + 1]
            current_logits = logits[i, :]
            
            sorted_indices = torch.argsort(current_logits, descending=True)
            ranking_real = (sorted_indices == target_token_id).nonzero(as_tuple=True)[0].item() + 1
            
            for k in k_values:
                if ranking_real > k:
                    can_generate[k] = False

        res = {"smiles": smiles}
        for k in k_values:
            res[f"generable_k_{k}"] = can_generate[k]
        results.append(res)

        if (mol_idx + 1) % 100 == 0:
            print(f"    [{group_name}] processed {mol_idx + 1}/{len(smiles_list)}...")
            
    return pd.DataFrame(results)

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] using: {device}")

    model_id = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
    model.eval()

    input_file = "./datasets/SMILES_ordered_subset_1K.csv"
    try:
        df_raw = pd.read_csv(input_file)
        
        # Asegúrate de que el nombre de la columna coincida con tu CSV (parser_valid)
        df_validos = df_raw[df_raw['parser_valid'] == True].copy()
        df_invalidos = df_raw[df_raw['parser_valid'] == False].copy()
        
        print(f"[*] Loaded Data: {len(df_validos)} Valid | {len(df_invalidos)} Invalid")
    except Exception as e:
        print(f"[!] Error loading CSV: {e}")
        sys.exit(1)

    k_values = [5000, 10000, 15000, 20000, 25000, 30000, 35000, 40000, 45000, 50000]

    # Ejecutar análisis
    df_res_valid = analyze_group(df_validos['SMILES'].astype(str).tolist(), k_values, model, tokenizer, device, "VALIDOS")
    df_res_valid.to_csv("generability_only_valid.csv", index=False)

    df_res_invalid = analyze_group(df_invalidos['SMILES'].astype(str).tolist(), k_values, model, tokenizer, device, "INVALIDOS")
    df_res_invalid.to_csv("generability_only_invalid.csv", index=False)

    print("\n" + "="*60)
    print("GENERABILITY COMPARISON")
    print("="*60)
    
    resumen_comparativo = []
    for k in k_values:
        col_name = f"generable_k_{k}"
        
        # Cálculos Válidos (verificando que la columna exista)
        if col_name in df_res_valid.columns and len(df_res_valid) > 0:
            exitos_v = df_res_valid[df_res_valid[col_name] == True].shape[0]
            pct_v = (exitos_v / len(df_res_valid)) * 100
        else:
            pct_v = 0.0
        
        # Cálculos Inválidos
        if col_name in df_res_invalid.columns and len(df_res_invalid) > 0:
            exitos_i = df_res_invalid[df_res_invalid[col_name] == True].shape[0]
            pct_i = (exitos_i / len(df_res_invalid)) * 100
        else:
            pct_i = 0.0
        
        print(f"Top-K {k:5} | Valid: {pct_v:6.2f}% | Invalid: {pct_i:6.2f}%")
        
        resumen_comparativo.append({
            "K": k,
            "Pct_Generable_Validos": pct_v,
            "Pct_Generable_Invalidos": pct_i
        })
    
    pd.DataFrame(resumen_comparativo).to_csv("resumen_comparativo_final.csv", index=False)
    print(f"\n[*] Archivos generados correctamente.")

if __name__ == "__main__":
    main()