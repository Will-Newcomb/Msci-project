import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from qiskit.quantum_info import Pauli
from tqdm import tqdm
from math import pi
from datetime import datetime
import pandas as pd

import Config as cfg
import Tools.Tools as Tools
import MatrixVer.DLA_Cartan_Strcture as dla
import MatrixVer.Simulation as Simulation 

# Assuming you already have: a_init, a_target, dt, Kdrift, Kcontrol, steps, num_controls
# and initial_pulses (your 1D starting array for minimize)


def main(Nqubits,time, gap):
    Config = cfg.get_config(Nqubits,time, gap)
    TotalTime = Config.TotalTime
    NumBins = Config.NumBins
    activeSystem = Config.activeSystem
    DriftCoeff = Config.driftCoeff
    Targetop = Config.Target
    configint = Config.inital
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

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


    if configint is True:
        StratingVector = Tools.vectorMaker(Config.CartanSets[activeSystem],np.random.uniform(-0.1,0.1, len(Config.CartanSets[activeSystem])), pauliLiearray, index_map)
        StratingVector = StratingVector/np.linalg.norm(StratingVector)
    else:
        StratingVector = Tools.vectorMaker(Config.StartingVectorTerms,Config.StartingVectorcoeff, pauliLiearray, index_map)
        StratingVector = StratingVector/np.linalg.norm(StratingVector)



    TargetVector = Tools.vectorMaker(Config.TargetSets[Targetop],Config.TargetCoeffs[Targetop],pauliLiearray, index_map)
    TargetVector = TargetVector/np.linalg.norm(TargetVector)
    #needed for the minimse funciton to recreat our 2d array apprently it just dosent take them but uses them?

    num_controls = len(controlAlgebra_list)
    target_infidelity = 1e-5


    initial_pulses = np.random.uniform(-0.02, 0.02, size=(NumBins, len(controlAlgebra_list)))
    flat_initial_guess = initial_pulses.flatten()

    totalInitalGuesses = np.append(flat_initial_guess, StratingVector)
    totalInitalGuesses = np.append(totalInitalGuesses, TotalTime)

    cartanset = Config.CartanSets[activeSystem]
    cartanidx = np.array([index_map[term] for term in cartanset])


    history = [[run_id,Nqubits,0,"Starting",*StratingVector,],[run_id,Nqubits,0,"Target",*TargetVector,]]

    columns = ["run_id", "Nqubits", "step", "infidelity", *index_map.keys()]

    file_tag = f"{Targetop}_{Nqubits}q_{run_id}"
    history_csv = f"optimization_history_{file_tag}.csv"
    summary_csv = f"optimization_summary_{file_tag}.csv"
    control_csv = f"optimization_control_{file_tag}.csv"
    try:
        with tqdm(total=3500, desc="Optimizing", unit="iter") as pbar:

            def stop_callback(intermediate_result):
                infidelity = intermediate_result.fun
                irr = intermediate_result.x

                if np.array_equal(irr, Simulation.optimizationloop.last_x):
                    state = Simulation.optimizationloop.final_state
                else:
                    # Rare backtrack: recompute once for the accepted x
                    pulses = irr[:NumBins * num_controls].reshape((NumBins, num_controls))
                    a0 = irr[NumBins * num_controls:-1]
                    a0 = a0 / np.linalg.norm(a0)
                    dt = irr[-1] / NumBins
                    state = Simulation.propagate_operator_sparse(a0, pulses, dt, kDrift, K_control_matrices)[-1]

                #sets of data to save
                history.append([
                            run_id,
                            Nqubits,
                            len(history)-2,
                            infidelity,
                            *state,
                ])


                pbar.set_postfix(infidelity=f"{infidelity:.3e}")
                pbar.update(1)

                if infidelity <= target_infidelity:
                    raise StopIteration

            result = minimize(
                fun=Simulation.optimizationloop,
                x0=totalInitalGuesses,
                args=(TargetVector, kDrift, K_control_matrices, NumBins, num_controls, cartanidx, configint, Config.Timeopt),
                method='L-BFGS-B',
                jac=True, # Tells SciPy that our wrapper returns the gradient as the second output
                callback=stop_callback,
                options={
                        "gtol": 1e-12,  # Lowered from default 1e-5 so it keeps optimizing past 0.1
                        "ftol": 1e-14,  # Lowered from default 2.22e-9
                        "maxiter": 1000,  # Give it enough iterations to reach the true minimum
                        "maxfun": 10000,
                    }
                    )
            #remeber that the gradient of with respect to each contol parameter scales as 1/d so goes to 0
    finally:  
        pd.DataFrame(history, columns=columns).to_csv(history_csv, index=False)
    #saving the end x terms and first middle and end z terms


    resultFinalTime = result.x[-1]
    resultflastpulses = result.x[0:num_controls*NumBins]
    finalinitalstate = result.x[num_controls*NumBins:-1]
    finalinitalstate = finalinitalstate/np.linalg.norm(finalinitalstate)
    optimized_pulses = resultflastpulses.reshape((NumBins, num_controls))
    final_infidelity = result.fun
    timeaxis = (np.arange(NumBins) + 0.5) * (resultFinalTime / NumBins)*(1/(2*pi))

    if Nqubits<=12:
        match = Simulation.CompareSprectrum(finalinitalstate, TargetVector,pauliLiearray,Nqubits+2)
    else:
        match = None


    summary_row = {
            "run_id": run_id,
            "num_qubits": Nqubits,
            "success": result.success,
            "Message": result.message,
            "iterations": result.nit,
            "Max gradient component:": np.max(np.abs(result.jac)),
            "final_infidelity": final_infidelity,
            "total_final_time": resultFinalTime,
            "first_X_label": controlAlgebra_list[-1].to_label(),
            "last_X_label": controlAlgebra_list[-2].to_label(),
            "first_Z_label": controlAlgebra_list[0],
            "middle_Z_label": controlAlgebra_list[Nqubits//2].to_label(),
            "last_Z_label": controlAlgebra_list[-3].to_label(),
            "Sprectrum match": match,
            "gap":gap
        }
    Tools.append_rows_to_csv(
            filepath="optimization_summary_CLUS.csv",
            fieldnames=list(summary_row.keys()),
            rows=[summary_row],
        )

    controlrows = [{
            "run_id": run_id,
            "num_qubits": Nqubits,
            "gt/2pi": timeaxis[b],
            "w_1(t)/g": optimized_pulses[b, -1],
            "w_2(t)/g": optimized_pulses[b, -2],
            "f_1(t)/g": optimized_pulses[b, 0],
            "f_N/2(t)/g": optimized_pulses[b, Nqubits//2],
            "f_N(t)/g": optimized_pulses[b, -3]

    } for b in range(len(timeaxis))]

    Tools.append_rows_to_csv(
            filepath=control_csv,
            fieldnames=list(controlrows[0].keys()),
            rows=controlrows
        )

    print("Done: ",Nqubits)



    #caulting the ground state 

    finalTimestep = resultFinalTime/NumBins
    stateinfil = Simulation.compute_ground_state_infidelity_dla(optimized_pulses, StratingVector, TargetVector, pauliLiearray,DriftAlgebra_list, controlAlgebra_list,finalTimestep, DriftCoeff)
    print("stateinfil:", stateinfil)
    #print(finalinitalstate)



if __name__ == "__main__":
    for j in np.linspace(0,10,100):
        main(4,j,2)