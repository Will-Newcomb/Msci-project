import json
from pathlib import Path
from datetime import datetime

import numpy as np
from scipy.optimize import minimize
from qiskit.quantum_info import Pauli
from tqdm import tqdm
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

import Config as cfg
import Tools.Tools as Tools
import MatrixVer.DLA_Cartan_Strcture as dla
import MatrixVer.Simulation as Simulation 

#Assuming you already have: a_init, a_target, dt, adjoint_drift_hamiltonian, Kcontrol, steps, num_controls
# and initial_pulses (your 1D starting array for minimize)
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def main(n_qubits, time, target_coeff, task_id, seed):
    config = cfg.get_config(n_qubits, time, target_coeff)
    total_time = config.total_time
    num_bins = config.num_bins
    active_system = config.active_system
    drift_coeff = config.drift_coeff
    target_op = config.target
    configint = config.initial
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    # Generate control excluding drift terms
    control_algebra_dict = {i: Pauli(i) for i in config.control_sets[active_system]}
    control_algebra_list = list(control_algebra_dict.values())

    #take set of drift terms
    drift_algebra_dict = {i: Pauli(i) for i in config.drift_sets[active_system]}
    drift_algebra_list = list(drift_algebra_dict.values())

    #generate full DLA by combing the dictonarys and keep a list of them with an index mapping for quick checks
    full_algebra_dict = {**drift_algebra_dict, **control_algebra_dict}
    lie_algebra_dict = dla.DLA(full_algebra_dict)
    index_map, pauli_lie_array = dla.convert(lie_algebra_dict)
    #so now we have a control algebra list in order, a drift algebra set in order and a full lie algebrea set in order with the 2 previous lists at the begngging

    #create the basis set of the K matrix needs index map to make strcture constants as dicontary loopkups and vectorised calculations 
    #outputs a list of matrices in order of the contol list and dimensional order of the pualiliearray/index map

    adjoint_drift_matrices = Simulation.adjoint_matrices_creation(drift_algebra_list, pauli_lie_array, index_map)
    adjoint_control_matrices = Simulation.adjoint_matrices_creation(control_algebra_list, pauli_lie_array, index_map)
    #so these take the ordered lists and oupt adjoint reps in the same order ie we have the same order of the control varibles as we starrted with
    #as long as the k control matrices are in the same order as the origional control list we can pull the control values and match them right
    #for the operator content of the invarient op every sparce matrix is in order of index map and nothing gets mixed up so the A vectors basis is index map 

    #summing all the drift k matrices
    adjoint_drift_hamiltonian = sum(adjoint_drift_matrices) * drift_coeff

    #creat the starting objects of the evolution takes index map to match our chosen elements to the right location


    if configint is True:
        starting_vector = Tools.vectorMaker(config.cartan_sets[active_system], np.random.uniform(-0.1, 0.1, len(config.cartan_sets[active_system])), pauli_lie_array, index_map)
        #DO NOT NORMALISE THE VECTORS THEY ARE NOT STATE VECTORS BUT A VECTOR OF COEFFICANTS!!
    else:
        starting_vector = Tools.vectorMaker(config.starting_vector_terms, config.starting_vector_coeff, pauli_lie_array, index_map)


    target_coeff = config.target_coeffs[target_op]
    target_coeff = target_coeff/np.linalg.norm(target_coeff)
    target_vector = Tools.vectorMaker(config.target_sets[target_op], target_coeff, pauli_lie_array, index_map)


    num_controls = len(control_algebra_list)
    target_infidelity = 1e-5


    initial_pulses = np.random.uniform(-1, 1, size=(num_bins, len(control_algebra_list)))
    flat_initial_guess = initial_pulses.flatten()

    total_initial_guesses = np.append(flat_initial_guess, starting_vector)
    total_initial_guesses = np.append(total_initial_guesses, total_time)



    cartanset = config.cartan_sets[active_system]
    cartanidx = np.array([index_map[term] for term in cartanset])


    history = []
    columns = ["run_id", "Nqubits", "step", "infidelity", *index_map.keys()]
    file_tag = f"{target_op}_{n_qubits}q_{run_id}"
    summary_tag = f"{target_op}_{n_qubits}q_{task_id}"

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
                    pulses = irr[:num_bins * num_controls].reshape((num_bins, num_controls))
                    a0 = irr[num_bins * num_controls:-1]
                    a0 = a0
                    dt = irr[-1] / num_bins
                    state = Simulation.propagate_invariant_operator_sparse(a0, pulses, dt, adjoint_drift_hamiltonian, adjoint_control_matrices)[-1]

                #sets of data to save
                history.append([
                            run_id,
                            n_qubits,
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
                x0=total_initial_guesses,
                args=(target_vector, adjoint_drift_hamiltonian, adjoint_control_matrices, num_bins, cartanidx, configint, config.time_opt, target_infidelity, config.alpha),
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

        scalarfactor = Simulation.Factorcalc(Simulation.optimizationloop.final_state, target_vector)

        history.append([
            run_id,
            n_qubits,
            len(history),
            "Scaled",
            *history[-1][4:]/scalarfactor,
            ])
        history.append([run_id, n_qubits, 0, "Starting", *starting_vector,])
        history.append([run_id, n_qubits, 0, "Target", *target_vector,])
        #dont need scalar factor here only or inital state
        #off for the moment for latge hpc runs
        #pd.DataFrame(history, columns=columns).to_csv(history_csv, index=False)
    
    result_final_time = result.x[-1]
    result_flat_pulses = result.x[0:num_controls*num_bins]
    final_initial_state = result.x[num_controls*num_bins:-1]/scalarfactor
    optimized_pulses = result_flat_pulses.reshape((num_bins, num_controls))
    final_infidelity = result.fun
    timeaxis = (np.arange(num_bins) + 0.5) * (result_final_time / num_bins)*(1/(2*3.141))

    analyticalgap = 2*np.abs(target_coeff[np.argmin(np.abs(target_coeff))])

    #for things that require dense matricies contsraining to under 12 qubits
    if n_qubits <= 12:
        #calculaintg a list of evlaues for target and initalvecrtos
        target_evals, _ = Simulation.CalculateEigenstats(target_vector, pauli_lie_array, n_qubits+1)
        init_evals, _ = Simulation.CalculateEigenstats(final_initial_state, pauli_lie_array, n_qubits+1)

        target_evals = np.sort(target_evals)
        init_evals = np.sort(init_evals)

        #calcatung energy gap from degeneraed ground state and checks for relative matching
        numericalgap = target_evals[2] - target_evals[0]
        match = np.allclose(init_evals, target_evals, rtol=1e-03)

        #calculting the ground state infidelility
        final_timestep = result_final_time/num_bins
        stateinfil = Simulation.groundstateinfidelity(optimized_pulses, final_initial_state, target_vector, pauli_lie_array, drift_algebra_list, control_algebra_list, final_timestep, drift_coeff)
        print("stateinfil:", stateinfil)
    else:
        match = None
        numericalgap = None
        stateinfil = None

    Summary_CSV(task_id, run_id, n_qubits, result, final_infidelity, stateinfil, result_final_time, scalarfactor, match, numericalgap, analyticalgap, summary_csv, target_coeff, seed)
    #Control_CSV(run_id, n_qubits, timeaxis, optimized_pulses, control_csv)


def Summary_CSV(task_id, run_id, n_qubits, result, final_infidelity, stateinfil, result_final_time, scalarfactor, match, numericalgap, analyticalgap, summary_csv, target_coeff, seed):
    summary_row = {     
            "Task ID":task_id,
            "run_id": run_id,
            "Seed": seed,
            "num_qubits": n_qubits,
            "success": result.success,
            "Message": result.message,
            "iterations": result.nit,
            "Max gradient component:": np.max(np.abs(result.jac)),
            "final_infidelity": final_infidelity,
            "GS infidelity": stateinfil,
            "total_final_time": result_final_time,
            "scalarfactor": scalarfactor,
            "Sprectrum match": match,
            "numericalgap":numericalgap,
            "analyticalgap": analyticalgap,
            "DistName": "Uniform - U(-1,1)",
            "g list": json.dumps(target_coeff.tolist())
        }
    
    Tools.append_rows_to_csv(
            filepath=summary_csv,
            fieldnames=list(summary_row.keys()),
            rows=[summary_row],
        )

def Control_CSV(run_id, n_qubits, timeaxis, optimized_pulses, control_csv):
    controlrows = [{
            "run_id": run_id,
            "num_qubits": n_qubits,
            "gt/2pi": timeaxis[b],
            "w_1(t)/g": optimized_pulses[b, -1],
            "w_2(t)/g": optimized_pulses[b, -2],
            "f_1(t)/g": optimized_pulses[b, 0],
            "f_N/2(t)/g": optimized_pulses[b, n_qubits//2],
            "f_N(t)/g": optimized_pulses[b, -3]

    } for b in range(len(timeaxis))]

    Tools.append_rows_to_csv(
            filepath=control_csv,
            fieldnames=list(controlrows[0].keys()),
            rows=controlrows
        )

def Generate_adjoint_hamiltonian(n_qubits):
    config = cfg.get_config(n_qubits, None, None)
    active_system = config.active_system
    drift_coeff = config.drift_coeff

    # Generate control excluding drift terms
    control_algebra_dict = {i: Pauli(i) for i in config.control_sets[active_system]}
    control_algebra_list = list(control_algebra_dict.values())

    #take set of drift terms
    drift_algebra_dict = {i: Pauli(i) for i in config.drift_sets[active_system]}
    drift_algebra_list = list(drift_algebra_dict.values())

    #generate full DLA by combing the dictonarys and keep a list of them with an index mapping for quick checks
    full_algebra_dict = {**drift_algebra_dict, **control_algebra_dict}
    lie_algebra_dict = dla.DLA(full_algebra_dict)
    index_map, pauli_lie_array = dla.convert(lie_algebra_dict)
    #so now we have a control algebra list in order, a drift algebra set in order and a full lie algebrea set in order with the 2 previous lists at the begngging

    #create the basis set of the K matrix needs index map to make strcture constants as dicontary loopkups and vectorised calculations 
    #outputs a list of matrices in order of the contol list and dimensional order of the pualiliearray/index map

    adjoint_drift_matrices = Simulation.adjoint_matrices_creation(drift_algebra_list, pauli_lie_array, index_map)
    adjoint_control_matrices = Simulation.adjoint_matrices_creation(control_algebra_list, pauli_lie_array, index_map)
    #so these take the ordered lists and oupt adjoint reps in the same order ie we have the same order of the control varibles as we starrted with
    #as long as the k control matrices are in the same order as the origional control list we can pull the control values and match them right
    #for the operator content of the invarient op every sparce matrix is in order of index map and nothing gets mixed up so the A vectors basis is index map 

    #summing all the drift k matrices
    adjoint_drift_hamiltonian = sum(adjoint_drift_matrices) * drift_coeff

    return adjoint_drift_hamiltonian, adjoint_control_matrices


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