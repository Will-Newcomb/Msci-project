import numpy as np
from scipy.optimize import minimize
from qiskit.quantum_info import Pauli
from tqdm import tqdm
from datetime import datetime
import pandas as pd
from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor

import Config as cfg
import Tools.Tools as Tools
import MatrixVer.DLA_Cartan_Strcture as dla
import MatrixVer.Simulation as Simulation 

# Assuming you already have: a_init, a_target, dt, adjoint_drift_hamtiltonian, Kcontrol, steps, num_controls
# and initial_pulses (your 1D starting array for minimize)
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def main(Nqubits,time,targetcoeff,task_id,seed):
    Config = cfg.get_config(Nqubits,time,targetcoeff)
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
    #so now we have a control algebra list in order, a drift algebra set in order and a full lie algebrea set in order with the 2 previous lists at the begngging

    #create the basis set of the K matrix needs index map to make strcture constants as dicontary loopkups and vectorised calculations 
    #outputs a list of matrices in order of the contol list and dimensional order of the pualiliearray/index map

    adjoint_drift_matrices = Simulation.adjoint_matrices_creation(DriftAlgebra_list, pauliLiearray, index_map)
    adjoint_control_matrices = Simulation.adjoint_matrices_creation(controlAlgebra_list, pauliLiearray, index_map)
    #so these take the ordered lists and oupt adjoint reps in the same order ie we have the same order of the control varibles as we starrted with
    #as long as the k control matrices are in the same order as the origional control list we can pull the control values and match them right
    #for the operator content of the invarient op every sparce matrix is in order of index map and nothing gets mixed up so the A vectors basis is index map 

    #summing all the drift k matrices
    adjoint_drift_hamtiltonian = sum(adjoint_drift_matrices) * DriftCoeff

    #creat the starting objects of the evolution takes index map to match our chosen elements to the right location


    if configint is True:
        StratingVector = Tools.vectorMaker(Config.CartanSets[activeSystem],np.random.uniform(-0.1,0.1, len(Config.CartanSets[activeSystem])), pauliLiearray, index_map)
        #DO NOT NORMALISE THE VECTORS THEY ARE NOT STATE VECTORS BUT A VECTOR OF COEFFICANTS!!
    else:
        StratingVector = Tools.vectorMaker(Config.StartingVectorTerms,Config.StartingVectorcoeff, pauliLiearray, index_map)


    targetcoeff=Config.TargetCoeffs[Targetop]
    targetcoeff = targetcoeff/np.linalg.norm(targetcoeff)
    TargetVector = Tools.vectorMaker(Config.TargetSets[Targetop],targetcoeff,pauliLiearray, index_map)


    num_controls = len(controlAlgebra_list)
    target_infidelity = 1e-5


    initial_pulses = np.random.uniform(-1, 1, size=(NumBins, len(controlAlgebra_list)))
    flat_initial_guess = initial_pulses.flatten()

    totalInitalGuesses = np.append(flat_initial_guess, StratingVector)
    totalInitalGuesses = np.append(totalInitalGuesses, TotalTime)



    cartanset = Config.CartanSets[activeSystem]
    cartanidx = np.array([index_map[term] for term in cartanset])


    history = []
    columns = ["run_id", "Nqubits", "step", "infidelity", *index_map.keys()]
    file_tag = f"{Targetop}_{Nqubits}q_{run_id}"
    summary_tag = f"{Targetop}_{Nqubits}q_{task_id}"

    history_csv = str(OUTPUT_DIR / f"optimization_history_{file_tag}.csv")
    summary_csv = str(OUTPUT_DIR / f"optimization_summary_{summary_tag}.csv")
    control_csv = str(OUTPUT_DIR / f"optimization_control_{file_tag}.csv")

    #current guess for the hinge setup need to move to config
    try:
        with tqdm(total=1500, desc="Optimizing", unit="iter",disable=False) as pbar:

            def stop_callback(intermediate_result):
                infidelity = intermediate_result.fun
                irr = intermediate_result.x

                if np.array_equal(irr, Simulation.optimizationloop.last_x):
                    state = Simulation.optimizationloop.final_state
                else:
                    # Rare backtrack: recompute once for the accepted x
                    pulses = irr[:NumBins * num_controls].reshape((NumBins, num_controls))
                    a0 = irr[NumBins * num_controls:-1]
                    a0 = a0
                    dt = irr[-1] / NumBins
                    state = Simulation.propogate_invarient_operator_sparse(a0, pulses, dt, adjoint_drift_hamtiltonian, adjoint_control_matrices)[-1]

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
                args=(TargetVector, adjoint_drift_hamtiltonian, adjoint_control_matrices, NumBins, cartanidx, configint, Config.Timeopt, target_infidelity, Config.alpha),
                method='L-BFGS-B',
                jac=True, # Tells SciPy that our wrapper returns the gradient as the second output
                callback=stop_callback,
                options={
                        "gtol": 1e-12,  # Lowered from default 1e-5 so it keeps optimizing past 0.1
                        "ftol": 1e-14,  # Lowered from default 2.22e-9
                        "maxiter": 1500,  # Give it enough iterations to reach the true minimum
                        "maxfun": 10000,
                    }
                    )
            #remeber that the gradient of with respect to each contol parameter scales as 1/d so goes to 0
    finally:  

        scalarfactor = Simulation.Factorcalc(Simulation.optimizationloop.final_state,TargetVector)

        history.append([
            run_id,
            Nqubits,
            len(history),
            "Scaled",
            *history[-1][4:]/scalarfactor,
            ])
        history.append([run_id,Nqubits,0,"Starting",*StratingVector,])
        history.append([run_id,Nqubits,0,"Target",*TargetVector,])
        #dont need scalar factor here only or inital state
        #off for the moment for latge hpc runs
        #pd.DataFrame(history, columns=columns).to_csv(history_csv, index=False)
    
    resultFinalTime = result.x[-1]
    resultflastpulses = result.x[0:num_controls*NumBins]
    finalinitalstate = result.x[num_controls*NumBins:-1]/scalarfactor
    optimized_pulses = resultflastpulses.reshape((NumBins, num_controls))
    final_infidelity = result.fun
    timeaxis = (np.arange(NumBins) + 0.5) * (resultFinalTime / NumBins)*(1/(2*3.141))

    analyticalgap = 2*np.abs(targetcoeff[np.argmin(np.abs(targetcoeff))])

    #for things that require dense matricies contsraining to under 12 qubits
    if Nqubits<=12:
        #calculaintg a list of evlaues for target and initalvecrtos
        TargetEvlas,_ = Simulation.CalculateEigenstats(TargetVector,pauliLiearray, Nqubits+1)
        IntEvalues,_ = Simulation.CalculateEigenstats(finalinitalstate,pauliLiearray,Nqubits+1)

        TargetEvlas=np.sort(TargetEvlas)
        IntEvalues = np.sort(IntEvalues)

        #calcatung energy gap from degeneraed ground state and checks for relative matching
        numericalgap = TargetEvlas[2] - TargetEvlas[0]
        match = np.allclose(IntEvalues, TargetEvlas, rtol=1e-03)

        #calculting the ground state infidelility
        finalTimestep = resultFinalTime/NumBins
        stateinfil = Simulation.groundstateinfidelity(optimized_pulses, finalinitalstate, TargetVector, pauliLiearray,DriftAlgebra_list, controlAlgebra_list,finalTimestep, DriftCoeff)
        print("stateinfil:", stateinfil)
    else:
        match = None
        numericalgap = None
        stateinfil = None

    Summary_CSV(task_id,run_id,Nqubits,result,final_infidelity,stateinfil,resultFinalTime,scalarfactor,match,numericalgap,analyticalgap,summary_csv,targetcoeff,seed)
    #Control_CSV(run_id,Nqubits,timeaxis,optimized_pulses,control_csv)


def Summary_CSV(task_id,run_id,Nqubits,result,final_infidelity,stateinfil,resultFinalTime,scalarfactor,match,numericalgap,analyticalgap,summary_csv,targetcoeff,seed):
    summary_row = {     
            "Task ID":task_id,
            "run_id": run_id,
            "Seed": seed,
            "num_qubits": Nqubits,
            "success": result.success,
            "Message": result.message,
            "iterations": result.nit,
            "Max gradient component:": np.max(np.abs(result.jac)),
            "final_infidelity": final_infidelity,
            "GS infidelity": stateinfil,
            "total_final_time": resultFinalTime,
            "scalarfactor": scalarfactor,
            "Sprectrum match": match,
            "numericalgap":numericalgap,
            "analyticalgap": analyticalgap,
            "DistName": "Uniform - U(-1,1)",
            "g list": json.dumps(targetcoeff.tolist())
        }
    
    Tools.append_rows_to_csv(
            filepath=summary_csv,
            fieldnames=list(summary_row.keys()),
            rows=[summary_row],
        )

def Control_CSV(run_id,Nqubits,timeaxis,optimized_pulses,control_csv):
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

def Generate_adjoint_hamiltonian(Nqubits):
    Config = cfg.get_config(Nqubits,None,None)
    activeSystem = Config.activeSystem
    DriftCoeff = Config.driftCoeff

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
    #so now we have a control algebra list in order, a drift algebra set in order and a full lie algebrea set in order with the 2 previous lists at the begngging

    #create the basis set of the K matrix needs index map to make strcture constants as dicontary loopkups and vectorised calculations 
    #outputs a list of matrices in order of the contol list and dimensional order of the pualiliearray/index map

    adjoint_drift_matrices = Simulation.adjoint_matrices_creation(DriftAlgebra_list, pauliLiearray, index_map)
    adjoint_control_matrices = Simulation.adjoint_matrices_creation(controlAlgebra_list, pauliLiearray, index_map)
    #so these take the ordered lists and oupt adjoint reps in the same order ie we have the same order of the control varibles as we starrted with
    #as long as the k control matrices are in the same order as the origional control list we can pull the control values and match them right
    #for the operator content of the invarient op every sparce matrix is in order of index map and nothing gets mixed up so the A vectors basis is index map 

    #summing all the drift k matrices
    adjoint_drift_hamtiltonian = sum(adjoint_drift_matrices) * DriftCoeff

    return adjoint_drift_hamtiltonian, adjoint_control_matrices


if __name__ == "__main__":
    OUTPUT_DIR = Path(__file__).resolve().parent / "output"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for j in range(6,11,1):
        expectedmintime = (j*0.3)+0.15
        lowerbound = expectedmintime-0.2
        upperbound = expectedmintime+0.2

        #random seed and number generator for reproducabilty
        ss = np.random.SeedSequence()
        seed = str(ss.entropy)
        rng = np.random.default_rng(ss)
        targetcoeff = rng.uniform(-1,1,(j-1))

        task_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        for k in np.linspace(lowerbound,upperbound,10):
            #need to make sure for each quantum speed limit test we keep the same random seed dist
            #need to also make sure we chnage the random seed dist for each parrallel run
            #need to chnage seed dist for each qubit number
            main(j,k,targetcoeff,task_id,seed)

#Current setup find tmin for a unifrom distbrution varying the target after finding tmin 

"""
if __name__ == "__main__":
    for j in range(6,11,1):
        expectedmintime = (j*0.3)+0.15
        lowerbound = expectedmintime-0.2
        upperbound = expectedmintime+0.2

        #random seed and number generator for reproducabilty
        ss = np.random.SeedSequence()
        seed = str(ss.entropy)
        rng = np.random.default_rng(ss)
        targetcoeff = rng.uniform(-1,1,(j-1))

        task_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        with ProcessPoolExecutor(max_workers=10) as ex:
            futures = [
                ex.submit(main, j, k, targetcoeff, task_id,seed)
                for k in np.linspace(lowerbound, upperbound, 10)
            ]
            for f in futures:
                f.result()  # raises immediately if any worker crashed
                """