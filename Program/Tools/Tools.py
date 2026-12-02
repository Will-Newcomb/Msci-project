import numpy as np
import csv
import json
import os
from datetime import datetime

#Creates the intial vector we want to start with have a sepeate function for this as human input migth get the letters in the wong place
#is also useful for jus
# t populaitng it ie for different cases
#Tools to make vectors of ceofficants for a given order of elements
def vectorMaker(targetOps, coeffs, pauliLiearray, index_map):
    #0 vector calculation
    d = len(pauliLiearray)
    a_vector = np.zeros(d, dtype=float)

    #uses stongs of the input target to get the index
    for op, coeff in zip(targetOps, coeffs):
        op_str = str(op)
        if op_str in index_map:
            idx = index_map[op_str]
            a_vector[idx] = coeff

    return a_vector


#Tools to make the linear and interaction terms for N qubits wihtout having to write out manually
def linearTerms(N, Type):
    base = "I" * N
    return [base[:i] + Type + base[i+1:] for i in range(N)]

def interactionTerms(N, Type):
    base = "I" * N
    type2 = Type * 2
    return [base[:i] + type2 + base[i+2:] for i in range(N - 1)]

def ClusterTriterm(N, type, type2):
    base = "I" * N
    interacationTerm = type+type2+type
    return[base[:i]+interacationTerm+base[i+3:] for i in range(N-2)]

def clusterEndterms(N,type,type2):
    base = "I" * N
    endTermLeft = type+type2
    endtermRight = type2+type
    return [endTermLeft+base[2:]], [base[:-2]+endtermRight]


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


#operator that takes the enegry gap we want and reurns the coefficent for the xx pairing we need
def energygapcoeff(Nqubits,gap):
    if gap!=2:
        return gap*np.sqrt((Nqubits-2)/(4-gap**2))
    else:
        return 1

