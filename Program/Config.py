import numpy as np
import Tools.Tools as Tools
from types import SimpleNamespace

def get_config(NQubits,time,Targetcoeff):
    #System properties
    activeSystem = "linearSpinChain"
    Target = "GOAL"
    inital= True
    Timeopt = False


    alpha = 0.15

    #next set of evolution properties
    TotalTime = time
    #NQubits*pi*0.5*1.4
    NumBins = 150*NQubits


    #LinearSpinChainProperties
    singleControlType = "Z"
    interactionType = "X"
    endChainType = "X"
    driftCoeff=1


    #Problem setup
    StartingVectorTerms = Tools.linearTerms(NQubits,singleControlType)
    StartingVectorcoeff = np.ones(NQubits)




    interactionTerm = Tools.interactionTerms(NQubits, interactionType)
    del(interactionTerm[len(interactionTerm) // 2])


    #Sets of different system artichetures
    driftSets = {
        "linearSpinChain": Tools.interactionTerms(NQubits, interactionType),
        "SplitChain": interactionTerm
    }

    controlSets = {
        "linearSpinChain": Tools.linearTerms(NQubits,singleControlType)+["I"*(NQubits-1)+endChainType]+[endChainType+"I"*(NQubits-1)],
        "SplitChain": Tools.linearTerms(NQubits,singleControlType)+["I"*(NQubits-1)+endChainType]+[endChainType+"I"*(NQubits-1)]+["I"*((NQubits//2)-1)+endChainType+"I"*((NQubits//2))]+["I"*((NQubits//2))+endChainType+"I"*((NQubits//2)-1)]
    }

    CartanSets = {
        "linearSpinChain": Tools.linearTerms(NQubits,singleControlType)+["Z"*NQubits]
    }

    left, right = Tools.clusterEndterms(NQubits, singleControlType, endChainType)

    TargetSets = {"Cluster": Tools.ClusterTriterm(NQubits,endChainType, singleControlType)+left+right,
                "GHZ":Tools.interactionTerms(NQubits, interactionType) + ["Z"*NQubits],
                "SplitChain": interactionTerm + ["I"*(NQubits//2)+"Z"*(NQubits//2)]  + ["Z"*(NQubits//2)+"I"*(NQubits//2)],
                "GOAL": Tools.interactionTerms(NQubits, interactionType)

    }



    #split chain only works for even numbers!!


    TargetCoeffs = {"Cluster": np.ones(NQubits),
                    "GHZ": -np.ones(NQubits),
                    "SplitChain": -np.ones(NQubits),
                    "GOAL": Targetcoeff
    }
    return SimpleNamespace(**locals())


class simConfig:
    def __init__(self,Nqubits,time): 
    #System properties
        self.activeSystem = "linearSpinChain"
        self.Target = "GOAL"
        self.inital= True
        self.Timeopt = False

        self.alpha = 0.15

        #next set of evolution properties
        self.TotalTime = time
        #NQubits*pi*0.5*1.4
        self.NumBins = 15*Nqubits