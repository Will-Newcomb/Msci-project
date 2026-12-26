from qiskit.quantum_info import Pauli, PauliList
import numpy as np

def DLA(starting_operators):
    """Calculates the closed DLA of a list of pauli operators.
    Keeps the origional order the list.
    
    input:
        Starting_operators: List containig a set of pauli operators

    Returns:
        DLA: Dictonary of the DLA with operator strings as labels pauli objects as content.
        python insertion order keeps the orignal list and order at the beginning of the list

    Note:
    can be made more efficent by remove double calculate loop and name list look up with index map
    """
    new_lie_comparisons = starting_operators.copy()
    #need to update to avoid redundant calculations like ab after ba or aa also apparently qiskit pauli is slow?
    while new_lie_comparisons:
        new_elements = {}

        for comparison_key, comparison_element in new_lie_comparisons.items():
            for lie_element_key, lie_element in starting_operators.items():

                if not comparison_element.commutes(lie_element):
                    new_element = comparison_element@lie_element
                    new_element.phase = 0
                    label = new_element.to_label()

                    if not label in starting_operators and label not in new_elements:
                        new_elements[label] = new_element

        starting_operators.update(new_elements)
        new_lie_comparisons = new_elements

    dla_dict = starting_operators
    return dla_dict


def convert(dla_dict):
    """
    Converts a dictonary with operator string labels and pauli object content
    into a list of pauli operators and a dictonary mapping operator strings to the index position in the list

    input:
      - DLA: Dictonary with operator string labels and pauli object content

    Returns:
      - index_map: dict mapping label string to its index in pauli_array
      - pauli_array: list containing the actual Qiskit Pauli objects
    """
    index_map = {}
    pauli_array = []
    
    for idx, (label, pauli) in enumerate(dla_dict.items()):
        index_map[label] = idx
        pauli_array.append(pauli)
    pauli_array = PauliList(pauli_array)
    return index_map, pauli_array


def get_structure_constant(dla_operator, dla_list, index_map):
    """
    Calculates the ajoint control matrix for a pauli operator in the DLA.
    Each ajoint control matrix keeps the order of DLA_list

    inputs:
    ControlTerm: Qiskit pauli operator from the DLA we want to calculate the adjoint control matrix for
    DLA: The full list of Qiskit pauli operators in the DLA
    index_map: A dictonary mapping a pauli operator to its index in DLA_list

    outputs:
    rows: The index of the rows where a non-zero value is present
    cols: The index of the coloums where a non zero value is present 
    vals: The value at the row and colum for the same index position in rows and cols

    Note:
    should check convention
    """

    # 1. Vectorized commutation check
    commute_check = dla_list.commutes(dla_operator)

    # 2. Get exact column indices 'j' where they anti-commute
    anti_commute_idx = np.where(~commute_check)[0]

    
    # 3. Vectorized multiplication for all non-zero terms simultaneously
    commute_product = dla_list[anti_commute_idx] @ dla_operator
    cols = anti_commute_idx # These are the 'j' indices



    #takes the phase of each and as multiplcation by another pauli we can work out the final result from the frist commutator
    phases = commute_product.phase
    #sets all others to 0 follwed by setting specifc values
    vals = np.zeros(len(commute_product))
    vals[phases == 1] = 2.0
    vals[phases == 3] = -2.0


    # 4. Map results to matrix coordinates
    commute_product.phase = 0
    labels = commute_product.to_labels()
    rows = np.array([index_map[label] for label in labels])
    return rows, cols, vals



def cartanDecomp(lie_algebra):
    """
        Calculates a DLAs cartan algebra by counting Y pauli operators 
    """
    even_y_terms = [term for term in lie_algebra if term.count('Y') % 2 == 0] #ie set m
    odd_y_terms = [term for term in lie_algebra if term.count('Y') % 2 != 0] # ie set l
    return even_y_terms, odd_y_terms


def MaximalAlbenain():
    return


