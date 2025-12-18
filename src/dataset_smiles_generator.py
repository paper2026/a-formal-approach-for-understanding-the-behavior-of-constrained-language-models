import pandas as pd
import random

class DatasetSMILESGenerator:
    def __init__(
        self,
        dataset_path,
        alphabet,
        smiles_to_seq_func,   
        valid_ratio=0.5,
        max_seq_length=50,
        random_seed=42
    ):
        """
        Generador de secuencias SMILES desde dataset etiquetado.
        """
        self.df = pd.read_csv(dataset_path)
        self.alphabet = alphabet
        self.smiles_to_seq_func = smiles_to_seq_func  # ← CLAVE
        self.valid_ratio = valid_ratio
        self.max_seq_length = max_seq_length
        self.random_seed = random_seed

        random.seed(random_seed)

        self.valid_df = self.df[self.df['parser_valid'] == True]
        self.invalid_df = self.df[self.df['parser_valid'] == False]

        print(f"DatasetSMILESGenerator:")
        print(f"  - Total: {len(self.df)} SMILES")
        print(f"  - Valid: {len(self.valid_df)}")
        print(f"  - Invalid: {len(self.invalid_df)}")
        print(f"  - Ratio: {valid_ratio*100:.0f}% válidos")

    def generate_sequences(self, number_of_sequences=1000):
        """
        Genera secuencias balanceadas.
        """
        sequences = []

        for _ in range(number_of_sequences):
            take_valid = random.random() < self.valid_ratio

            if take_valid and len(self.valid_df) > 0:
                smiles = self.valid_df.sample(n=1).iloc[0]['SMILES']
            elif not take_valid and len(self.invalid_df) > 0:
                smiles = self.invalid_df.sample(n=1).iloc[0]['SMILES']
            else:
                # fallback
                if len(self.valid_df) > 0:
                    smiles = self.valid_df.sample(n=1).iloc[0]['SMILES']
                else:
                    smiles = self.invalid_df.sample(n=1).iloc[0]['SMILES']

            sequence = self.smiles_to_seq_func(smiles)
            sequences.append(sequence)

        return sequences

    def generate_words(self, number_of_sequences):
        return self.generate_sequences(number_of_sequences)

    def generate(self, number_of_sequences=1000):
        return self.generate_sequences(number_of_sequences)
