import json
from pathlib import Path
from datetime import datetime

import numpy as np
from scipy.optimize import minimize
from scipy.interpolate import CubicSpline
from qiskit.quantum_info import Pauli
from tqdm import tqdm
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

import Config as cfg
import Tools.Tools as Tools
import MatrixVer.DLA_Cartan_Strcture as dla
import MatrixVer.Simulation as Simulation 

#Assuming you already have: a_init, a_target, dt, adjoint_drift_hamiltonian, Kcontrol, steps, num_controls
# and initial_pulses (your 1D starting array for minimize)
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def main(n_qubits, time, target_coeff, task_id, seed, numbins, target,initalcontrolguess=None, kick =False):
    config = cfg.get_config(n_qubits, time, target_coeff,numbins,target)
    n_qubits = config.n_qubits
    
    total_time = config.total_time
    num_bins = config.num_bins
    active_system = config.active_system
    drift_coeff = config.drift_coeff
    target_op = config.target
    configint = config.initial
    target_infidelity = config.target_infidelity
    maxiter = config.maxiter
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    index_map, pauli_lie_array, drift_algebra_list, control_algebra_list = generare_dla(config)

    adjoint_drift_matrices = Simulation.adjoint_matrices_creation(drift_algebra_list, pauli_lie_array, index_map)
    adjoint_control_matrices = Simulation.adjoint_matrices_creation(control_algebra_list, pauli_lie_array, index_map)
    adjoint_drift_hamiltonian = sum(adjoint_drift_matrices) * drift_coeff

    #so these take the ordered lists and oupt adjoint reps in the same order ie we have the same order of the control varibles as we starrted with
    #as long as the k control matrices are in the same order as the origional control list we can pull the control values and match them right
    #for the operator content of the invarient op every sparce matrix is in order of index map and nothing gets mixed up so the A vectors basis is index map 
    #summing all the drift k matrices
    #creat the starting objects of the evolution takes index map to match our chosen elements to the right location
    num_controls = len(control_algebra_list)


    cartanset = config.cartan_sets[active_system]
    cartanidx = np.array([index_map[term] for term in cartanset])

    target_coeff = config.target_coeffs[target_op]
    target_coeff = target_coeff/np.linalg.norm(target_coeff)
    target_vector = Tools.vectorMaker(config.target_sets[target_op], target_coeff, pauli_lie_array, index_map)

    #RANDOM NUMBERS HERE MIGHT HAVE SOMETHIGN IMPORT WITH TI
    rng = np.random.default_rng()



    if initalcontrolguess is None:
        initial_pulses = rng.uniform(-0.1, 0.1, size=(num_bins, len(control_algebra_list))) #CHECK THE RANGE OF INTIAAL GUEESES

        #Testing!!
        #initial_pulses = np.ones((num_bins, len(control_algebra_list))) #FOR TESTING


        flat_initial_guess = initial_pulses.flatten()


        if configint is True:
            starting_vector = Tools.vectorMaker(config.cartan_sets[active_system], rng.uniform(-1, 1, len(config.cartan_sets[active_system])), pauli_lie_array, index_map)
            #starting_vector = Tools.vectorMaker(config.cartan_sets[active_system], np.ones(len(config.cartan_sets[active_system])), pauli_lie_array, index_map) #FOR TESTING 

        else:
            starting_vector = Tools.vectorMaker(config.starting_vector_terms, config.starting_vector_coeff, pauli_lie_array, index_map)
        total_initial_guesses = np.append(flat_initial_guess, starting_vector)
        total_initial_guesses = np.append(total_initial_guesses, total_time)
    else:
        starting_vector = initalcontrolguess[num_controls*num_bins:]
        total_initial_guesses = np.append(initalcontrolguess,total_time)

    if kick is True and configint is True:
        n_pulse = num_controls * num_bins

        #perturbedcontrol = total_initial_guesses[:n_pulse] * rng.uniform(0.95, 1.05, n_pulse)
        #perturbedtstart = starting_vector.copy()
        #perturbedtstart[cartanidx] *= rng.uniform(0.95, 1.05, len(cartanidx))

        perturbedcontrol = control_coeff_perturb(total_initial_guesses[:n_pulse],num_bins,num_controls,rng)
        perturbedtstart = inital_invarient_perturb(starting_vector,cartanidx,rng)

        starting_vector = perturbedtstart
        total_initial_guesses = np.concatenate([perturbedcontrol, perturbedtstart, [total_time]])

    #THIS HAS TOTAL TIME IN IT ATM
    #THERES NO POINT KEEPING AN INITAL CONTROL GUESS IF YOU RANDOMINSE THE INITAL STARTING POINT
    #SO THIS EIITHER TAKES BOTH STARTING POINT AND CONTROL GUESS OR RANDOMNLY GENERATES BOTH


    history = []
    columns = ["run_id", "Nqubits", "step", "infidelity", *index_map.keys()]
    file_tag = f"{target_op}_{n_qubits}q_{run_id}"
    summary_tag = f"{target_op}_{n_qubits}q_{task_id}"

    history_csv = str(OUTPUT_DIR / f"optimization_history_{file_tag}.csv")
    summary_csv = str(OUTPUT_DIR / f"optimization_summary_{summary_tag}.csv")
    control_csv = str(OUTPUT_DIR / f"optimization_control_{file_tag}.csv")

    #TEST
    n_pulse = num_bins * num_controls
    initial_dt = total_time / num_bins

    scale = np.ones_like(total_initial_guesses, dtype=float)
    scale[:n_pulse] = 1.0 / initial_dt   # optimizes pulse area theta = u * dt

    z0 = total_initial_guesses / scale


    opt_args = (
        target_vector,
        adjoint_drift_hamiltonian,
        adjoint_control_matrices,
        num_bins,
        cartanidx,
        configint,
        config.time_opt,
        target_infidelity,
        config.alpha,
    )

    def scaled_objective(z):
        x = z * scale
        loss, grad_x = Simulation.optimizationloop(x, *opt_args)
        return loss, grad_x * scale
    #TEST

    try:
        with tqdm(total=maxiter, desc="Optimizing", unit="iter",disable=True) as pbar:

            def stop_callback(intermediate_result):
                infidelity = intermediate_result.fun
                irr = intermediate_result.x * scale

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
                fun=scaled_objective,
                x0=z0,
                method='L-BFGS-B',
                jac=True, # Tells SciPy that our wrapper returns the gradient as the second output
                callback=stop_callback,
                options={
                        "gtol": 1e-12,  # Lowered from default 1e-5 so it keeps optimizing past 0.1
                        "ftol": 1e-14,  # Lowered from default 2.22e-9
                        "maxiter": maxiter,  # Give it enough iterations to reach the true minimum
                        "maxfun": 10000,
                        "maxcor": 50,
                        "maxls": 40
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
    
    result.x = result.x*scale
    result_final_time = result.x[-1]
    result_flat_pulses = result.x[0:num_controls*num_bins]
    final_initial_state = result.x[num_controls*num_bins:-1]/scalarfactor
    optimized_pulses = result_flat_pulses.reshape((num_bins, num_controls))
    final_infidelity = result.fun
    timeaxis = (np.arange(num_bins) + 0.5) * (result_final_time / num_bins)*(1/(2*np.pi))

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

    return result, final_infidelity, num_controls, stateinfil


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


def generare_dla(config):
    active_system = config.active_system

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


    return index_map, pauli_lie_array, drift_algebra_list, control_algebra_list

def coarse_to_fine(controlpulses, oldbins, newbins):
    # Use bin centers normalized to [0, 1] so endpoints don't drift or extrapolate
    #needs reshaped control pulses
    old_x = np.linspace(0, 1, oldbins)
    new_x = np.linspace(0, 1, newbins)

    # axis=0 interpolates along the time-bin axis for every control channel at once
    spline = CubicSpline(old_x, controlpulses, axis=0, bc_type='natural')
    return spline(new_x)


def inital_invarient_perturb(invarient,cartanidx,rng):
        #pulling out ones we can perturb and making a perutbation
        invarient = invarient.copy()
        cartanset = invarient[cartanidx]
        norm = np.linalg.norm(cartanset)
        delta = rng.normal(0.0, 1.0, size=len(cartanidx))

        #pertubation by guasian noise scaled by the norm. norm on top so ibgger vectors get bigger kicks
        #divion by lencartanidx is to stop scaling with chnaging cartan size
        kick = rng.uniform(0.1,0.3)
        cartanset = cartanset + (kick*norm/np.sqrt(len(cartanidx))) * delta

        #rescaling the vector to keep it the same norm ie only a rotation
        new_norm = np.linalg.norm(cartanset)
        invarient[cartanidx] = cartanset * (norm / new_norm)
        return invarient

def control_coeff_perturb(flat_pulses,num_bins,num_controls ,rng):

    pulses2D= flat_pulses.copy().reshape((num_bins, num_controls))

    # Scale kick relative to each channel's RMS (with a floor so quiet channels can wake up)
    #find the maxium between the mean of each control and the global meam ie so chekc wether something is not on and turn it on 
    global_rms = np.sqrt(np.mean(pulses2D ** 2))
    ch_rms = np.sqrt(np.mean(pulses2D ** 2, axis=0, keepdims=True))

    #so for each control we have a scale to kick by and for ones we very low scale we use the global scale 
    pulse_scale = np.maximum(ch_rms, 0.1 * global_rms)

    # the time location at the centre of each bin
    t = (np.arange(num_bins) + 0.5) / num_bins
    #making a 2d array of a list of numbers
    k = np.arange(6)[None, :]
    #makes the fourrier modes pitk
    basis = np.cos(np.pi * t[:, None] * k)
    basis[:, 1:] *= np.sqrt(2.0)

    # Bias toward lower frequencies, normalized so expected noise RMS == kick_scale * pulse_scale
    weights = 1.0 / (np.arange(6) + 1.0)
    weights /= np.linalg.norm(weights)

    coeffs = rng.normal(0.0, 1.0, size=(6, num_controls))
    kick = rng.uniform(0.1,0.3)
    pulses2D += kick * pulse_scale * ((basis * weights[None, :]) @ coeffs)

    return pulses2D.flatten()
"""
if __name__ == "__main__":
    OUTPUT_DIR = Path(__file__).resolve().parent / "output"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for j in range(6,7,1):
        expectedmintime = (j * 0.3) + 0.15
        lowerbound = expectedmintime - 0.2
        upperbound = expectedmintime + 0.4
        times = np.linspace(lowerbound,upperbound,10)


        finebins = 15
        warmstart_infil_tol=0.5e-5
        #random seed and number generator for reproducabilty
        ss = np.random.SeedSequence()
        seed = str(ss.entropy)
        rng = np.random.default_rng(ss)
        targetcoeff = rng.uniform(-1,1,(j-1))

        
        warmstart = None
        task_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        for k in reversed(times):
            #need to make sure for each quantum speed limit test we keep the same random seed dist
            #need to also make sure we chnage the random seed dist for each parrallel run
            #need to chnage seed dist for each qubit number
            #[0.5930126233891911, -0.32147519957416343, 0.4181976767649005, 0.6074515895784973, 0.03321135388414055]
            result,infil,_ ,_= main(j,k,targetcoeff,task_id,seed, finebins,warmstart_infil_tol,warmstart)
            result = result.x

            if infil<=warmstart_infil_tol:
                warmstart = result[:-1] # comment out if you dont want warm starting

#[0.6812058258357233, 0.21605029843051915, 0.49898351379220446, 0.12110209414260246, -0.4750059232824524]
#Current setup find tmin for a unifrom distbrution varying the target after finding tmin 
"""
if __name__ == "__main__":
    OUTPUT_DIR = Path(__file__).resolve().parent / "output"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    n_workers = 16
    infil_tol = 1e-6
    coarse_bins = 20
    fine_bins = 150
    fine_infil_target = 1e-10
    #note actaul bins is bins*nqubits

    for j in range(6, 7, 1):
        expectedmintime = (j * 0.3) + 0.15
        lowerbound = expectedmintime - 0.2
        upperbound = expectedmintime + 1.5
        #so that the times macth for the warmstarts
        times = np.linspace(lowerbound, upperbound, n_workers)
        step = times[1]-times[0]
        warmstarttimes = times

        finewarmstartlist = []

        ss = np.random.SeedSequence()
        seed = str(ss.entropy)
        rng = np.random.default_rng(ss)
        targetcoeff = rng.uniform(-1, 1, (j - 1))


        base_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        task_id = f"COARSE_{base_id}"
        warmstart = None
        kick=False

        coarse_by_time = {}
        failed_times = []


        # --- Stage 1: Coarse warm-start sweep ---
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for warmstarttime in reversed(warmstarttimes):
                warmstart_futures = [
                    ex.submit(
                        main, j, warmstarttime, targetcoeff, task_id, seed,
                        coarse_bins, infil_tol,
                        warmstart if i < (n_workers // 2 - 1) else None,
                        kick=(kick and i != 0)
                    )
                    for i in range(n_workers)
                ]

                converged = []
                for f in as_completed(warmstart_futures):
                    result, infil, numcontrols, statinfil = f.result()
                    converged.append((infil, statinfil, result.x[:-1]))

                best_infil, _, best_vec = min(
                    converged,
                    key=lambda item: (item[0] > infil_tol, item[1] if item[1] is not None else item[0], item[0])
                )

                if best_infil <= infil_tol:
                    warmstart = best_vec
                    kick = True
                    coarse_by_time[warmstarttime] = best_vec

                    for ft in list(failed_times):
                        retry_best_infil = float("inf")
                        retry_best_vec = None

                        while retry_best_infil > infil_tol:
                            retry_futures = [
                                ex.submit(main, j, ft, targetcoeff, task_id, seed, coarse_bins, infil_tol, None, kick=False)
                                for _ in range(n_workers)
                            ]
                            retry_converged = []
                            for f in as_completed(retry_futures):
                                result, infil, numcontrols, statinfil = f.result()
                                retry_converged.append((infil, statinfil, result.x[:-1]))

                            retry_best_infil, _, retry_best_vec = min(
                                retry_converged,
                                key=lambda item: (item[0] > infil_tol, item[1] if item[1] is not None else item[0], item[0])
                            )

                        coarse_by_time[ft] = retry_best_vec
                        failed_times.remove(ft)
                else:
                    failed_times.append(warmstarttime)
                    coarse_by_time[warmstarttime] = best_vec if best_infil <= 10 * infil_tol else warmstart

        # --- Stage 2: Build fine warm starts AFTER coarse pool closes ---
        fine_by_time = {}
        for t, ws in coarse_by_time.items():
            if ws is None:
                fine_by_time[t] = None
                continue
            control_coeff = ws[: coarse_bins * j * numcontrols].reshape((coarse_bins * j, numcontrols))
            control_coeff = coarse_to_fine(control_coeff, coarse_bins * j, fine_bins * j)
            fine_by_time[t] = np.concatenate([control_coeff.flatten(), ws[coarse_bins * j * numcontrols :]])

        base_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        task_id = f"FINE_{base_id}"

        # --- Stage 3: Fine quantum speed-limit sweep ---
        with ProcessPoolExecutor(max_workers=n_workers) as fine_ex:
            sweep_futures = [
                fine_ex.submit(main, j, k, targetcoeff, task_id, seed, fine_bins, fine_infil_target, fine_by_time[k])
                for k in times
            ]
            for f in as_completed(sweep_futures):
                f.result()