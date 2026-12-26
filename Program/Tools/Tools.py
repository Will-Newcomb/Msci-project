import numpy as np
import csv
import os

#Creates the intial vector we want to start with have a sepeate function for this as human input migth get the letters in the wong place
#is also useful for jus
# t populaitng it ie for different cases
#Tools to make vectors of ceofficants for a given order of elements
def vectorMaker(target_ops, coeffs, pauli_lie_array, index_map):
    #0 vector calculation
    d = len(pauli_lie_array)
    a_vector = np.zeros(d, dtype=float)

    #uses stongs of the input target to get the index
    for op, coeff in zip(target_ops, coeffs):
        op_str = str(op)
        if op_str in index_map:
            idx = index_map[op_str]
            a_vector[idx] = coeff

    return a_vector


#Tools to make the linear and interaction terms for N qubits wihtout having to write out manually
def linearTerms(n, pauli_type):
    base = "I" * n
    return [base[:i] + pauli_type + base[i+1:] for i in range(n)]

def interactionTerms(n, pauli_type):
    base = "I" * n
    type2 = pauli_type * 2
    return [base[:i] + type2 + base[i+2:] for i in range(n - 1)]

def ClusterTriterm(n, type, type2):
    base = "I" * n
    interaction_term = type+type2+type
    return[base[:i]+interaction_term+base[i+3:] for i in range(n-2)]

def clusterEndterms(n, type, type2):
    base = "I" * n
    end_term_left = type+type2
    end_term_right = type2+type
    return [end_term_left+base[2:]], [base[:-2]+end_term_right]


def append_rows_to_csv(filepath, fieldnames, rows):
    """Appends rows to a CSV file, writing the header only if the file is new/empty."""
    if not rows:
        return
    file_exists = os.path.isfile(filepath) and os.path.getsize(filepath) > 0
    
    with open(filepath, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


