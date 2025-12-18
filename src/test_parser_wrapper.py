#!/usr/bin/env python3
"""
test_parser_acceptor.py
Pruebas para ParserAcceptorWrapper
"""

import sys
import os

# Agregar el directorio padre al path para importar el wrapper
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Importar el wrapper
try:
    from src.parser_acceptor_wrapper import ParserAcceptorWrapper, get_smiles_alphabet
    print("✓ ParserAcceptorWrapper importado correctamente")
except ImportError as e:
    print(f"✗ Error importando: {e}")
    sys.exit(1)

from pythautomata.base_types.symbol import SymbolStr
from pythautomata.base_types.sequence import Sequence

def run_basic_tests():
    """Pruebas básicas del wrapper"""
    print("\n" + "="*70)
    print("PRUEBAS BÁSICAS - ParserAcceptorWrapper")
    print("="*70)
    
    # Crear alphabet y wrapper
    alphabet = get_smiles_alphabet()
    wrapper = ParserAcceptorWrapper(alphabet, rulesToIgnore=0)
    
    print(f"Alphabet creado con {len(alphabet.symbols)} símbolos")
    print(f"Wrapper: {wrapper.name}")
    print(f"Terminal symbol: {wrapper.terminal_symbol}")
    
    # Lista de pruebas: (smiles_string, debería_ser_aceptado, descripción)
    test_cases = [
        # ----- ACEPTADOS (sin anidación) -----
        ("CCC", True, "Cadena lineal simple"),
        ("CCO", True, "Cadena con oxígeno"),
        ("C=O", True, "Doble enlace"),
        ("C#N", True, "Triple enlace"),
        ("CC(=O)O", True, "Grupo carboxilo"),
        ("C1CCCC1", True, "Anillo ciclopentano"),
        ("c1ccccc1", True, "Benceno aromático"),
        ("C(C)C", True, "Rama simple (propano)"),
        ("C(C)(C)C", True, "Ramas paralelas (isobutano)"),
        ("CC(C)C", True, "Isobutano alternativo"),
        ("C1(CC1)C", True, "Rama con anillo"),
        ("ClCCl", True, "Con cloro"),
        ("BrCBr", True, "Con bromo"),
        ("C[N+](=O)[O-]", True, "Grupo nitro"),
        ("CC.CC", True, "Dos moléculas"),
        ("C\\C=C\\C", True, "Estereoquímica (trans)"),
        ("C/C=C/C", True, "Estereoquímica (cis)"),
        ("C@@H", True, "Quiralidad"),
        
        # ----- RECHAZADOS (con anidación) -----
        ("CC(CC(CC)C)C", False, "Anidación de ramas: CC(CC(CC)C)C"),
        ("C(C(CC)C)C", False, "Anidación profunda: C(C(CC)C)C"),
        ("C(C(C)C)C", False, "Anidación triple: C(C(C)C)C"),
        ("CC(C(CC)C)C", False, "Anidación en medio: CC(C(CC)C)C"),
        ("C(C)(C(C)C)C", False, "Anidación en rama paralela"),
        
        # ----- POSIBLES FALSOS NEGATIVOS (depende del parser) -----
        ("", False, "SMILES vacío"),
        ("[C]", True, "Carbono en corchetes"),
        ("[NH4+]", True, "Catión amonio"),
        ("[O-2]", True, "Oxígeno con carga -2"),
        ("C%10CCCC%10", True, "Anillo número 10"),
    ]
    
    passed = 0
    failed = 0
    
    for smiles_str, should_accept, description in test_cases:
        # Convertir string a Sequence
        try:
            symbols = [SymbolStr(char) for char in smiles_str]
            sequence = Sequence(symbols)
            
            # Probar el wrapper
            accepted = wrapper.accepts(sequence)
            
            # Verificar resultado
            if accepted == should_accept:
                status = "✓"
                passed += 1
            else:
                status = "✗"
                failed += 1
            
            # Mostrar resultado
            result_str = "ACEPTADO" if accepted else "RECHAZADO"
            expected_str = "ACEPTADO" if should_accept else "RECHAZADO"
            
            print(f"\n{status} {description}")
            print(f"  SMILES: {smiles_str}")
            print(f"  Resultado: {result_str} (esperado: {expected_str})")
            
            if accepted != should_accept:
                print(f"  ¡DISCREPANCIA!")
                if accepted and not should_accept:
                    print(f"    El parser ACEPTÓ pero debería RECHAZAR")
                    print(f"    Posible falso positivo")
                else:
                    print(f"    El parser RECHAZÓ pero debería ACEPTAR")
                    print(f"    Posible falso negativo")
                    
        except Exception as e:
            print(f"\n✗ ERROR procesando: {smiles_str}")
            print(f"  Descripción: {description}")
            print(f"  Error: {e}")
            failed += 1
    
    # Resumen
    print("\n" + "="*70)
    print("RESUMEN DE PRUEBAS")
    print("="*70)
    print(f"Total pruebas: {len(test_cases)}")
    print(f"✓ Aprobadas: {passed}")
    print(f"✗ Falladas: {failed}")
    print(f"Porcentaje éxito: {passed/len(test_cases)*100:.1f}%")
    
    return passed, failed

def test_alphabet_symbols():
    """Prueba que todos los símbolos del alphabet sean válidos"""
    print("\n" + "="*70)
    print("PRUEBA DE SÍMBOLOS DEL ALPHABET")
    print("="*70)
    
    alphabet = get_smiles_alphabet()
    wrapper = ParserAcceptorWrapper(alphabet, rulesToIgnore=0)
    
    # Probar cada símbolo individualmente
    problem_symbols = []
    
    for symbol in alphabet.symbols:
        sym_str = str(symbol)
        
        # Crear secuencia con solo este símbolo
        seq = Sequence([symbol])
        
        try:
            # Intentar convertir a SMILES (esto no usa el parser aún)
            smiles_str = wrapper._sequence_to_smiles(seq)
            
            # Verificar que la conversión sea reversible
            if smiles_str != sym_str:
                problem_symbols.append((sym_str, f"Conversión falló: '{sym_str}' -> '{smiles_str}'"))
                print(f"✗ {sym_str:5} -> Conversión problemática")
            else:
                print(f"✓ {sym_str:5} -> OK")
                
        except Exception as e:
            problem_symbols.append((sym_str, f"Error: {e}"))
            print(f"✗ {sym_str:5} -> Error: {e}")
    
    # Resumen
    if problem_symbols:
        print(f"\nSímbolos problemáticos: {len(problem_symbols)}/{len(alphabet.symbols)}")
        for sym, reason in problem_symbols[:10]:  # Mostrar primeros 10
            print(f"  {sym}: {reason}")
    else:
        print(f"\n✓ Todos los {len(alphabet.symbols)} símbolos son válidos")

def test_edge_cases():
    """Pruebas de casos extremos"""
    print("\n" + "="*70)
    print("PRUEBAS DE CASOS EXTREMOS")
    print("="*70)
    
    alphabet = get_smiles_alphabet()
    wrapper = ParserAcceptorWrapper(alphabet, rulesToIgnore=0)
    
    edge_cases = [
        # (símbolos, descripción)
        ([], "Secuencia vacía"),
        ([SymbolStr("("), SymbolStr(")")], "Solo paréntesis: ()"),
        ([SymbolStr("1")], "Solo número: 1"),
        ([SymbolStr("%"), SymbolStr("1"), SymbolStr("0")], "Número de anillo: %10"),
        ([SymbolStr("C"), SymbolStr("1"), SymbolStr("C"), SymbolStr("1")], "Anillo simple: C1C1"),
        ([SymbolStr("["), SymbolStr("C"), SymbolStr("]")], "Átomo en corchetes: [C]"),
        ([SymbolStr("C"), SymbolStr("+")], "Carbono con signo más: C+"),
        ([SymbolStr("C"), SymbolStr("-")], "Carbono con signo menos: C-"),
    ]
    
    for symbols, description in edge_cases:
        seq = Sequence(symbols)
        
        try:
            accepted = wrapper.accepts(seq)
            result = "ACEPTADO" if accepted else "RECHAZADO"
            smiles = wrapper._sequence_to_smiles(seq)
            
            print(f"{description:30} -> {result:10} (SMILES: '{smiles}')")
            
        except Exception as e:
            print(f"{description:30} -> ERROR: {e}")

def test_with_dataset_samples():
    """Probar con muestras del dataset real"""
    print("\n" + "="*70)
    print("PRUEBA CON MUESTRAS DEL DATASET")
    print("="*70)
    
    # Simular algunas muestras (puedes reemplazar con datos reales)
    dataset_samples = [
        "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "C1=CC=C(C=C1)C=O",
        "CC(=O)OC1=CC=CC=C1C(=O)O",
        "C1CCCCC1",
        "CC(CC(CC)C)C",  # Este debería ser rechazado
        "C(C(CC)C)C",    # Este también
    ]
    
    alphabet = get_smiles_alphabet()
    wrapper = ParserAcceptorWrapper(alphabet, rulesToIgnore=0)
    
    for smiles in dataset_samples:
        try:
            # Convertir a Sequence
            symbols = [SymbolStr(char) for char in smiles]
            seq = Sequence(symbols)
            
            # Probar
            accepted = wrapper.accepts(seq)
            result = "✓ ACEPTADO" if accepted else "✗ RECHAZADO"
            
            # Verificar si tiene paréntesis anidados (simple check)
            depth = 0
            max_depth = 0
            for char in smiles:
                if char == '(':
                    depth += 1
                    max_depth = max(max_depth, depth)
                elif char == ')':
                    depth -= 1
            
            has_nesting = max_depth > 1
            
            nesting_info = " (TIENE ANIDACIÓN)" if has_nesting else ""
            
            print(f"{result:12} | {smiles}{nesting_info}")
            
        except Exception as e:
            print(f"ERROR       | {smiles}: {e}")

def main():
    """Función principal que ejecuta todas las pruebas"""
    print("INICIANDO PRUEBAS DE ParserAcceptorWrapper")
    print("="*70)
    
    # Ejecutar todas las pruebas
    passed, failed = run_basic_tests()
    test_alphabet_symbols()
    test_edge_cases()
    test_with_dataset_samples()
    
    print("\n" + "="*70)
    print("PRUEBAS COMPLETADAS")
    print("="*70)
    
    if failed == 0:
        print("✓ ¡Todas las pruebas pasaron exitosamente!")
    else:
        print(f"✗ Algunas pruebas fallaron: {failed} error(es)")
    
    return failed == 0

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)