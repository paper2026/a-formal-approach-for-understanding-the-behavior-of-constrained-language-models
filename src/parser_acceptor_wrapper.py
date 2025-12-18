from pythautomata.base_types.alphabet import Alphabet
from pythautomata.base_types.symbol import SymbolStr
from pythautomata.base_types.sequence import Sequence
import sys
import os

# ============================================================
# AGREGAR SYS.PATH PARA IMPORTAR partialsmiles
# ============================================================

# Calcular la ruta al parser partialsmiles
# Asumiendo estructura:
# raiz/
# ├── partialsmiles/           # Carpeta del parser
# │   └── partialsmiles/       # Subcarpeta con el código
# │       ├── __init__.py
# │       ├── parser.py
# └── proyecto/                # Tu proyecto
#     └── src/
#         └── parser_acceptor_wrapper.py  # Este archivo

# Obtener directorio actual de este archivo
current_dir = os.path.dirname(os.path.abspath(__file__))

# Subir niveles para llegar a la raiz:
# proyecto/src/parser_acceptor_wrapper.py
# Subir 1 nivel: proyecto/src/ -> proyecto/
# Subir 2 niveles: proyecto/ -> raiz/
raiz_dir = os.path.dirname(os.path.dirname(current_dir))

parser_parent_path = os.path.join(raiz_dir, 'partialsmiles')  # Carpeta padre
parser_path = os.path.join(parser_parent_path, 'partialsmiles')  # Carpeta del módulo

# Agregar AMBAS rutas
sys.path.insert(0, parser_parent_path)  # Primero la carpeta padre
sys.path.insert(0, parser_path)         # Luego la carpeta del módulo

# Verificar que existe
if os.path.exists(parser_path) and os.path.exists(os.path.join(parser_path, '__init__.py')):
    # Agregar al sys.path
    sys.path.insert(0, parser_path)
    print(f"✓ Parser path agregado: {parser_path}")
else:
    print(f"✗ No se encontró parser en: {parser_path}")
    print("Buscando alternativas...")
    
    # Intentar encontrar alternativamente
    # Buscar partialsmiles en rutas comunes
    search_paths = [
        parser_path,  # La ruta original
        os.path.join(raiz_dir, 'partialsmiles'),  # Un nivel menos
        os.path.join(current_dir, '..', '..', 'partialsmiles', 'partialsmiles'),  # Relativo
        os.path.join(os.getcwd(), 'partialsmiles', 'partialsmiles'),  # Desde working directory
    ]
    
    for path in search_paths:
        abs_path = os.path.abspath(path)
        if os.path.exists(abs_path) and os.path.exists(os.path.join(abs_path, '__init__.py')):
            sys.path.insert(0, abs_path)
            print(f"✓ Parser encontrado en alternativa: {abs_path}")
            break
    else:
        print("✗ No se pudo encontrar el parser. Verifica la estructura de carpetas.")
        print("Estructura esperada:")
        print("raiz/")
        print("├── partialsmiles/")
        print("│   └── partialsmiles/  ← Debe contener __init__.py y parser.py")
        print("└── proyecto/")
        print("    └── src/")
        print("        └── parser_acceptor_wrapper.py  ← Este archivo")

# Ahora intentar importar
try:
    import partialsmiles as ps
    print(f"✓ partialsmiles importado exitosamente desde: {ps.__file__}")
except ImportError as e:
    print(f"✗ Error importando partialsmiles: {e}")
    print("sys.path actual:")
    for p in sys.path[:5]:  # Mostrar primeros 5
        print(f"  - {p}")
    # Crear un objeto dummy para que no falle el resto del código
    class DummyParser:
        class exceptions:
            class SMILESSyntaxError(Exception):
                pass
        
        @staticmethod
        def ParseSmiles(*args, **kwargs):
            raise ImportError("Parser no disponible")
    
    ps = DummyParser()

# ============================================================
# FUNCIÓN PARA OBTENER ALPHABET
# ============================================================

def get_smiles_alphabet():
    """Alphabet básico para SMILES (caracteres individuales)"""
    smiles_symbols = [
        # --- Átomos orgánicos básicos (case-sensitive) ---
        'C', 'c',  # Carbono (alifático/aromático)
        'N', 'n',  # Nitrógeno
        'O', 'o',  # Oxígeno
        'S', 's',  # Azufre
        'P', 'p',  # Fósforo
        'F',       # Flúor
        'Cl',      # Cloro (¡2 caracteres pero 1 símbolo!)
        'Br',      # Bromo (2 caracteres)
        'I',       # Yodo
        'B', 'b',  # Boro
        '*',       # Wildcard/asterisco

        ##17
        
        # --- Elementos menos comunes pero posibles ---
        'Si', 'si',  # Silicio
        'Se', 'se',  # Selenio
        'Te', 'te',  # Telurio
        'As', 'as',  # Arsénico
        'Al', 'al',  # Aluminio

        ##10
        
        # --- Enlaces ---
        '-',  # Single bond (explicit)
        '=',  # Double bond
        '#',  # Triple bond
        '$',  # Quadruple bond
        ':',  # Aromatic bond
        '\\', # Up bond (stereo)
        '/',  # Down bond (stereo)

        ##7
        
        # --- Estructura ---
        '(',  # Start branch
        ')',  # End branch
        '[',  # Start atom bracket
        ']',  # End atom bracket

        #4
        
        # --- Anillos ---
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
        '%',  # Para anillos >9

        ##11
        
        # --- Separadores ---
        '.',  # Disconnected molecules
        '>',  # Reaction arrow

        ##2
        
        # --- Estereoquímica ---
        '@',  # Chirality

        #1
        
        # --- Dentro de corchetes (carga, hidrógenos, etc.) ---
        '+',  # Positive charge
        '-',  # Negative charge (¡cuidado! también es enlace)
        'H', 'h',  # Hydrogen

        #4
    ]
    
    # Convertir a SymbolStr
    symbol_objects = [SymbolStr(sym) for sym in smiles_symbols]
    
    return Alphabet(frozenset(symbol_objects))

# ============================================================
# CLASE ParserAcceptorWrapper
# ============================================================

class ParserAcceptorWrapper:
    def __init__(self, alphabet: Alphabet, rulesToIgnore=0):
        self._alphabet = alphabet
        self.rulesToIgnore = rulesToIgnore
        
    @property
    def name(self) -> str:
        return "SMILES_Parser_Wrapper"
    
    @property 
    def terminal_symbol(self) -> SymbolStr:
        return SymbolStr("$")
    
    @property
    def alphabet(self) -> Alphabet:
        return self._alphabet
    
    @property
    def output_alphabet(self) -> list:
        return [True, False]
    
    def accepts(self, sequence: Sequence) -> bool:
        try:
            smiles_string = self._sequence_to_smiles(sequence)
            
            # Usar el parser importado
            state = ps.ParseSmiles(
                smiles_string, 
                partial=False, 
                rulesToIgnore=self.rulesToIgnore
            )
            
            return True
            
        except Exception as e:
        # Cualquier error significa que NO es SMILES completo válido
            return False
    
    def _sequence_to_smiles(self, sequence: Sequence) -> str:
        if not sequence.value:
            return ""
        
        symbols = []
        for symbol in sequence.value:
            if hasattr(symbol, 'name'):
                symbols.append(symbol.name)
            else:
                symbols.append(str(symbol))
        
        return ''.join(symbols)
    
    def process_query(self, sequence: Sequence):
        return self.accepts(sequence)

# ============================================================
# FUNCIÓN DE PRUEBA
# ============================================================

def test_wrapper():
    """Prueba básica del wrapper"""
    alphabet = get_smiles_alphabet()
    wrapper = ParserAcceptorWrapper(alphabet, rulesToIgnore=0)
    
    # Pruebas simples
    test_cases = [
        (["C", "C", "C"], True, "CCC - lineal"),
        (["C", "(", "C", ")", "C"], True, "C(C)C - rama simple"),
        (["C", "(", "C", "(", "C", ")", ")", "C"], False, "C(C(C))C - anidación"),
    ]
    
    print("\n" + "="*60)
    print("PRUEBA ParserAcceptorWrapper")
    print("="*60)
    
    for symbols, expected, description in test_cases:
        symbol_objs = [SymbolStr(s) for s in symbols]
        seq = Sequence(symbol_objs)
        result = wrapper.accepts(seq)
        
        status = "✓" if result == expected else "✗"
        print(f"{status} {description:20} -> {'ACEPTADO' if result else 'RECHAZADO'} (esperado: {'ACEPTADO' if expected else 'RECHAZADO'})")

# Ejecutar prueba solo si se ejecuta este archivo directamente
if __name__ == "__main__":
    test_wrapper()