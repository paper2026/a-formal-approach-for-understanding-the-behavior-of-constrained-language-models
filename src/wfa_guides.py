from pythautomata.automata.deterministic_finite_automaton import \
    DeterministicFiniteAutomaton
from pythautomata.base_types.alphabet import Alphabet
from pythautomata.base_types.state import State
from pythautomata.base_types.symbol import SymbolStr
from pythautomata.model_comparators.dfa_comparison_strategy import \
    DFAComparisonStrategy as DFAComparator
from pythautomata.automata.wheighted_automaton_definition.weighted_state import WeightedState
from pythautomata.automata.wheighted_automaton_definition.probabilistic_deterministic_finite_automaton import \
    ProbabilisticDeterministicFiniteAutomaton

dot = SymbolStr(".")
zero = SymbolStr("0")
one = SymbolStr("1")
two = SymbolStr("2")
three = SymbolStr("3")
four = SymbolStr("4")
five = SymbolStr("5")
six = SymbolStr("6")
seven = SymbolStr("7")
eight = SymbolStr("8")
nine = SymbolStr("9")

numbers = [zero, one, two, three, four, five, six, seven, eight, nine]
numbers_wo_bottom = [zero, one, two, three, four, five, six, eight]
symbols = numbers.copy()
symbols.append(dot)
symbols.sort()
floating_point_alphabet = Alphabet(frozenset(symbols))

def _get_symbol_index(symbol: SymbolStr):
    return symbols.index(symbol)

def get_floating_point_wfa_01(terminal_symbol):
    stateInitial = WeightedState("initial", 1,0, terminal_symbol)
    stateNumbers = WeightedState("numbers", 0,1, terminal_symbol)    
    stateDot = WeightedState("dot", 0,0, terminal_symbol)
    hole = WeightedState("hole", 0, 0, terminal_symbol)

   
    stateInitial.add_transition(dot, stateDot, 1) 
    for number in numbers:
        stateDot.add_transition(number, stateNumbers, 1)
        stateNumbers.add_transition(number, stateNumbers, 1)
    
    states = frozenset({stateInitial, stateNumbers, stateDot, hole})

    for state in states:
        for symbol in floating_point_alphabet.symbols:
            if symbol not in state.transitions_set:
                state.add_transition(symbol, hole, 0)


    comparator = None
    return ProbabilisticDeterministicFiniteAutomaton(floating_point_alphabet, states, terminal_symbol, comparator, "Floating_Point_WFA", check_is_probabilistic = False)    

def get_floating_point_wfa_02(terminal_symbol):
    stateInitial = WeightedState("initial", 1,0, terminal_symbol)
    stateZero = WeightedState("zero", 0,0, terminal_symbol)
    stateNumbers = WeightedState("numbers", 0,1, terminal_symbol)    
    stateDot = WeightedState("dot", 0,0, terminal_symbol)
    hole = WeightedState("hole", 0, 0, terminal_symbol)

   
    stateInitial.add_transition(zero, stateZero, 1)
    stateZero.add_transition(dot, stateDot, 1)
    for number in numbers:
        stateDot.add_transition(number, stateNumbers, 1)
        stateNumbers.add_transition(number, stateNumbers, 1)
    
    states = frozenset({stateInitial, stateNumbers, stateDot, stateZero, hole})

    for state in states:
        for symbol in floating_point_alphabet.symbols:
            if symbol not in state.transitions_set:
                state.add_transition(symbol, hole, 0)


    comparator = None
    return ProbabilisticDeterministicFiniteAutomaton(floating_point_alphabet, states, terminal_symbol, comparator, "Floating_Point_WFA", check_is_probabilistic = False)    

def get_floating_point_wfa_03(terminal_symbol):
    stateInitial = WeightedState("initial", 1,0, terminal_symbol)
    stateZero = WeightedState("zero", 0,0, terminal_symbol)
    stateNumbers = WeightedState("numbers", 0,1, terminal_symbol)    
    stateDot = WeightedState("dot", 0,0, terminal_symbol)
    hole = WeightedState("hole", 0, 0, terminal_symbol)

   
    stateInitial.add_transition(zero, stateZero, 1)
    stateZero.add_transition(dot, stateDot, 1)
    for number in numbers_wo_bottom:
        stateDot.add_transition(number, stateNumbers, 1)
        stateNumbers.add_transition(number, stateNumbers, 1)
    
    states = frozenset({stateInitial, stateNumbers, stateDot, stateZero, hole})

    for state in states:
        for symbol in floating_point_alphabet.symbols:
            if symbol not in state.transitions_set:
                state.add_transition(symbol, hole, 0)


    comparator = None
    return ProbabilisticDeterministicFiniteAutomaton(floating_point_alphabet, states, terminal_symbol, comparator, "Floating_Point_WFA", check_is_probabilistic = False)    

def get_all_digits_wfa(terminal_symbol):

    states = dict()
    
    stateInitial = WeightedState("initial", 1,0, terminal_symbol)
    stateNumbers = WeightedState("numbers", 0,1, terminal_symbol)    
    stateDot = WeightedState("dot", 0,0, terminal_symbol)
    hole = WeightedState("hole", 0, 0, terminal_symbol)

    stateInitial.add_transition(dot, stateDot,1)

    for mask in range (1 << 10): 
        states[mask] = WeightedState(f"{mask}", 0,0, terminal_symbol)
    
    for d in range(10):
        new_mask = (1 << d)
        stateDot.add_transition(SymbolStr(str(d)), states[new_mask], 1)

    #states[0] = WeightedState(0, 1,0, terminal_symbol)
    states[(1 << 10)-1] = WeightedState(f'{(1 <<10)-1}', 0,1, terminal_symbol)
    
    for state in states.values():
        for d in range(10):
            new_mask = int(state.name) | (1 << d)
            state.add_transition(SymbolStr(str(d)), states[new_mask], 1)

    symbols = [SymbolStr(str(d)) for d in range(10)]
    symbols.append(dot)
    alphabet = Alphabet(frozenset(symbols))
    
    states = frozenset([stateInitial, stateDot] + list(states.values()))
    #print(states)

    for state in states:
        for symbol in alphabet.symbols:
            if symbol not in state.transitions_set:
                state.add_transition(symbol, hole, 0)

    comparator = None
    return ProbabilisticDeterministicFiniteAutomaton(alphabet, states, terminal_symbol, comparator, "All_Digits_WFA", check_is_probabilistic = False)    