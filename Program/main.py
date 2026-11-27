import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from qiskit.quantum_info import Pauli
from tqdm import tqdm
from math import pi

import Config
import Tools.Tools as Tools
import MatrixVer.DLA_Cartan_Strcture as dla
import MatrixVer.Simulation as Simulation 

# Assuming you already have: a_init, a_target, dt, Kdrift, Kcontrol, steps, num_controls
# and initial_pulses (your 1D starting array for minimize)


def main():
    TotalTime = Config.TotalTime
    NumBins = Config.NumBins
    activeSystem = Config.activeSystem
    DriftCoeff = Config.driftCoeff
    Targetop = Config.Target
    config = Config.inital

    # Generate control excluding drift terms
    controlAlgebra_dict = {i: Pauli(i) for i in Config.controlSets[activeSystem]}
    controlAlgebra_list = list(controlAlgebra_dict.values())

    #take set of drift terms
    DriftAlgebra_dict = {i: Pauli(i) for i in Config.driftSets[activeSystem]}
    DriftAlgebra_list = list(DriftAlgebra_dict.values())

    #generate full DLA by combing the dictonarys and keep a list of them with an index mapping for quick checks
    full_algebra_dict = {**DriftAlgebra_dict, **controlAlgebra_dict}
    lieAlgebradict = dla.DLA(full_algebra_dict)
    index_map, pauliLiearray = dla.convert(lieAlgebradict)

    #create the basis set of the K matrix needs index map to make strcture constants as dicontary loopkups and vectorised calculations 
    #outputs a list of matrices in order of the contol list and dimensional order of the pualiliearray/index map

    K_drift_matrices = Simulation.KCreation(DriftAlgebra_list, pauliLiearray, index_map)
    K_control_matrices = Simulation.KCreation(controlAlgebra_list, pauliLiearray, index_map)
    #summing all the drift k matrices

    kDrift = Simulation.DriftK(K_drift_matrices,DriftCoeff)
    #kDrift = sum(K_drift_matrices) * DriftCoeff

    #creat the starting objects of the evolution takes index map to match our chosen elements to the right location



    if config is True:
        StratingVector = Tools.vectorMaker(Config.CartanSets[activeSystem],np.random.uniform(-0.1,0.1, len(Config.CartanSets[activeSystem])), pauliLiearray, index_map)
        StratingVector = StratingVector/np.linalg.norm(StratingVector)
        #print(StratingVector)
    else:
        StratingVector = Tools.vectorMaker(Config.StartingVectorTerms,Config.StartingVectorcoeff, pauliLiearray, index_map)
        StratingVector = StratingVector/np.linalg.norm(StratingVector)



    TargetVector = Tools.vectorMaker(Config.TargetSets[Targetop],Config.TargetCoeffs[Targetop],pauliLiearray, index_map)
    TargetVector = TargetVector/np.linalg.norm(TargetVector)

    #needed for the minimse funciton to recreat our 2d array apprently it just dosent take them but uses them?

    num_controls = len(controlAlgebra_list)
    target_infidelity = 1e-6


    initial_pulses = np.random.uniform(-0.02, 0.02, size=(NumBins, len(controlAlgebra_list)))
    flat_initial_guess = initial_pulses.flatten()

    totalInitalGuesses = np.append(flat_initial_guess, StratingVector)
    totalInitalGuesses = np.append(totalInitalGuesses, TotalTime)

    cartanset = Config.CartanSets[activeSystem]
    cartanidx = np.array([index_map[term] for term in cartanset])

    with tqdm(total=200, desc="Optimizing", unit="iter") as pbar:

        def stop_callback(intermediate_result):
            infidelity = intermediate_result.fun
            pbar.set_postfix(infidelity=f"{infidelity:.3e}")
            pbar.update(1)

            if infidelity <= target_infidelity:
                raise StopIteration

        result = minimize(
            fun=Simulation.optimizationloop,
            x0=totalInitalGuesses,
            args=(TargetVector, kDrift, K_control_matrices, NumBins, num_controls, cartanidx, config),
            method='L-BFGS-B',
            jac=True, # Tells SciPy that our wrapper returns the gradient as the second output
            callback=stop_callback,
            options={
                    "gtol": 1e-12,  # Lowered from default 1e-5 so it keeps optimizing past 0.1
                    "ftol": 1e-14,  # Lowered from default 2.22e-9
                    "maxiter": 300,  # Give it enough iterations to reach the true minimum
                    "maxfun": 10000,
                }
                )
        #remeber that the gradient of with respect to each contol parameter scales as 1/d so goes to 0
    print("Success:", result.success)
    print("Message:", result.message)
    print("Iterations:", result.nit)
    print("Max gradient component:", np.max(np.abs(result.jac)))

    resultFinalTime = result.x[-1]
    resultflastpulses = result.x[0:num_controls*NumBins]
    finalinitalstate = result.x[num_controls*NumBins:-1]
    optimized_pulses = resultflastpulses.reshape((NumBins, num_controls))
    final_infidelity = result.fun
    finalTimestep = resultFinalTime/NumBins


    #caulting the ground state 
    #stateinfil = Simulation.compute_ground_state_infidelity_dla(optimized_pulses, StratingVector, TargetVector, pauliLiearray,DriftAlgebra_list, controlAlgebra_list,finalTimestep, DriftCoeff)
    #print("stateinfil:", stateinfil)

    print("FinalTime:",resultFinalTime )
    #print(finalinitalstate)
    timeaxis = (np.arange(NumBins) + 0.5) * (resultFinalTime / NumBins)*(1/(2*pi))
    print(timeaxis)
    plt.plot(timeaxis,optimized_pulses[:, 1], label = controlAlgebra_list[1].to_label())
    plt.plot(timeaxis,optimized_pulses[:, 0], label = controlAlgebra_list[0].to_label())
    plt.plot(timeaxis,optimized_pulses[:, 2], label = controlAlgebra_list[2].to_label())
    plt.plot(timeaxis,optimized_pulses[:, 3], label = controlAlgebra_list[3].to_label())
    plt.ylabel("f(t)/g")
    plt.xlabel("gt/2pi") # tau=2pi/g
    plt.legend()
    plt.show()


    plt.plot(timeaxis,optimized_pulses[:, -1], label = controlAlgebra_list[-1].to_label())
    plt.plot(timeaxis,optimized_pulses[:, -2], label = controlAlgebra_list[-2].to_label())
    plt.legend()
    plt.show()


    plt.show()
    print("opinfil:", final_infidelity)


if __name__ == "__main__":
    main()