import numpy as np
import Tools.Tools as Tools
from types import SimpleNamespace

def get_config(n_qubits, time, target_coeff,numbins,target_infidelity):
    #System properties
    active_system = "linearSpinChain"
    target = "GOAL"
    initial = True
    time_opt = False
    n_qubits = n_qubits

    alpha = 0.15

    #next set of evolution properties
    total_time = time
    #n_qubits*pi*0.5*1.4
    num_bins = numbins*n_qubits

    target_infidelity =target_infidelity
    maxiter= 2000


    #LinearSpinChainProperties
    single_control_type = "Z"
    interaction_type = "X"
    end_chain_type = "X"
    drift_coeff = 1


    #Problem setup
    starting_vector_terms = Tools.linearTerms(n_qubits, single_control_type)
    starting_vector_coeff = np.ones(n_qubits)




    interaction_term = Tools.interactionTerms(n_qubits, interaction_type)
    del(interaction_term[len(interaction_term) // 2])


    #Sets of different system artichetures
    drift_sets = {
        "linearSpinChain": Tools.interactionTerms(n_qubits, interaction_type),
        "SplitChain": interaction_term
    }

    control_sets = {
        "linearSpinChain": Tools.linearTerms(n_qubits, single_control_type)+["I"*(n_qubits-1)+end_chain_type]+[end_chain_type+"I"*(n_qubits-1)],
        "SplitChain": Tools.linearTerms(n_qubits, single_control_type)+["I"*(n_qubits-1)+end_chain_type]+[end_chain_type+"I"*(n_qubits-1)]+["I"*((n_qubits//2)-1)+end_chain_type+"I"*((n_qubits//2))]+["I"*((n_qubits//2))+end_chain_type+"I"*((n_qubits//2)-1)]
    }

    cartan_sets = {
        "linearSpinChain": Tools.linearTerms(n_qubits, single_control_type)+["Z"*n_qubits]
    }

    left, right = Tools.clusterEndterms(n_qubits, single_control_type, end_chain_type)

    target_sets = {"Cluster": Tools.ClusterTriterm(n_qubits, end_chain_type, single_control_type)+left+right,
                "GHZ":Tools.interactionTerms(n_qubits, interaction_type) + ["Z"*n_qubits],
                "SplitChain": interaction_term + ["I"*(n_qubits//2)+"Z"*(n_qubits//2)]  + ["Z"*(n_qubits//2)+"I"*(n_qubits//2)],
                "GOAL": Tools.interactionTerms(n_qubits, interaction_type)

    }



    #split chain only works for even numbers!!


    target_coeffs = {"Cluster": np.ones(n_qubits),
                    "GHZ": -np.ones(n_qubits),
                    "SplitChain": -np.ones(n_qubits),
                    "GOAL": target_coeff
    }
    return SimpleNamespace(**locals())


class simConfig:
    def __init__(self, n_qubits, time): 
    #System properties
        self.active_system = "linearSpinChain"
        self.target = "GOAL"
        self.initial = True
        self.time_opt = False

        self.alpha = 0.15

        #next set of evolution properties
        self.total_time = time
        #n_qubits*pi*0.5*1.4
        self.num_bins = 15*n_qubits