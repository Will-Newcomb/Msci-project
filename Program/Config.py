import numpy as np
import Tools.Tools as Tools
from math import pi

#System properties
activeSystem = "linearSpinChain"
NQubits=4
Target = "GHZ"

#Evolution properties
Timestep = 0.05
Steps = 500

#next set of evolution properties
TotalTime = NQubits*pi*2
NumBins = 20*NQubits
#3300 and 34 qbits


#TotalTime = 60
#NumBins = 350

#LinearSpinChainProperties
singleControlType = "Z"
interactionType = "X"
endChainType = "X"
driftCoeff=1


#Problem setup
StartingVectorTerms = Tools.linearTerms(NQubits,singleControlType)
StartingVectorcoeff = np.ones(NQubits)

TargetVectorTerms = Tools.interactionTerms(NQubits, interactionType) + ["Z"*NQubits]
TargetVectorCoeff = -np.ones(NQubits)


#Sets of different system artichetures
driftSets = {
    "linearSpinChain": Tools.interactionTerms(NQubits, interactionType)
}

controlSets = {
    "linearSpinChain": Tools.linearTerms(NQubits,singleControlType)+["I"*(NQubits-1)+endChainType]+[endChainType+"I"*(NQubits-1)]
}


left, right = Tools.clusterEndterms(NQubits, singleControlType, endChainType)

TargetSets = {"Cluster": Tools.ClusterTriterm(NQubits,endChainType, singleControlType)+left+right,
               "GHZ":Tools.interactionTerms(NQubits, interactionType) + ["Z"*NQubits]
}
#"SplitChain":[Tools.interactionTerms(NQubits/2, interactionType) + ["Z"*NQubits/2],Tools.interactionTerms(NQubits/2, interactionType) + ["Z"*NQubits/2]]
TargetCoeffs = {"Cluster": np.ones(NQubits),
                 "GHZ": -np.ones(NQubits)
}

#"SplitChain": [-np.ones(NQubits/2),-np.ones(NQubits/2)]


