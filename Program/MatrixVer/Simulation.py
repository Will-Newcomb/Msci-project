import MatrixVer.DLA_Cartan_Strcture as dla
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.sparse.linalg import expm_multiply
from qiskit.quantum_info import SparsePauliOp

#note to self the index map and list ordering match

def KCreation(Hamiltonian_Ops, DLA_list, index_map):
    """
    Calculates the adjoint control matrices (structure constants) for a set of operators in H(t), stores each as a sparse matrix
    in a list in the same order as the inital list.
    
    inputs:
        Hamiltonian_Ops: List of pauli operators we want the ajoint control matrices for
        DLA_list: List of every pauli operators in the lie algebra (Needed to calculate structure constants)
        index_Map: Dictonary mapping pauli operators labels to index in the list (Needed to calculate structure constants fast)

    outputs:
        adjoint_Matrices: a list of sparse adjoint control matrices in the same order as the Hamiltonian_Ops

    Note:
        Should be in DLA file, then all indexmap,paulilist and DLA are stored in a file to not be recalculated?
        SHOULD CHECK REAL, NORMALISATION, ANTISYMETRIC
    """
    
    d = len(DLA_list)
    adjoint_Matrices = []

    for op in Hamiltonian_Ops:
        rows, cols, values = dla.get_structure_constant(op, DLA_list, index_map)
        # Build sparse matrix directly without converting to dense
        adjoint_sparse = csr_matrix((values, (rows, cols)), shape=(d, d), dtype=float)
        adjoint_Matrices.append(adjoint_sparse)
    return adjoint_Matrices

def Kupdate(adjoint_Matrices, coeffs):
    """
    Sums all adjoint control matricies each multiplied by their hamiltonan control coefficants
    to calculate the controlable part of the adjoint representation of the system Hamiltonian H(t) 

    Inputs:
        adjoint_Matrices: List of adjoint control matricies
        Coeffs: list of hamiltonan control coefficants
    
    Output:
        adjoint_control_hamiltonian: the controlable part of the adjoint representation of the system Hamiltonian H(t)
    """

    #does this seperatly as avoids summing 0 dense matrix with a sparce one
    adjoint_control_hamiltonian = adjoint_Matrices[0] * coeffs[0] # first term 

    for adjoint_Matrix, coeff in zip(adjoint_Matrices[1:], coeffs[1:]): # other terms 
        adjoint_control_hamiltonian += (coeff * adjoint_Matrix)
    return adjoint_control_hamiltonian  

#calculates the time propogation of the intial operator to the finla time after d timesteps (size of the inital pulse array)
def propagate_operator_sparse(a_init, control_pulses, dt, Adjoint_drift_hamiltonian, adjoint_control_matricies):
    """
    Forward propogates a expansion coefficant vector of an invarient operator
    according to a set of hamiltonian control coefficants. Uses sparce matrix multiplicatoin

    Inputs
        a_init: The expansion coefficant vector of the invarient operator
        control_pulses: List of hamiltonan control coefficants for each time step (number of bins ,number of controls)
        dt: the dimensionless timestep
        Adjoint_drift_hamiltonian: the drift part of the adjoint representation of the system Hamiltonian H(t) 
        adjoint_control_matricies: the adjoint representation of the control operators in the system Hamiltonian H(t) 
      
    Outputs
        forwardsStates: a list containting the propogated expansion coefficant vector at each time step

    note:
        The length of control pulses dictates the total time.
      """

    
    a_t = np.copy(a_init)
    forwardStates = [a_t]

    for i, coeffs in enumerate(control_pulses):
        K_t_sparse = Kupdate(adjoint_control_matricies, coeffs)

        # Computes exp(dt * K_t) @ a_t directly and efficiently
        a_t = expm_multiply(dt * (Adjoint_drift_hamiltonian+K_t_sparse), a_t)

        forwardStates.append(a_t)
    return forwardStates


def backward_propagate_sparse(a_target, control_pulses, dt, Adjoint_drift_hamiltonian, adjoint_control_matricies):
    """Same as forward propogating vector but reversed calcualtions then reversing the list at the end to match time=0 at index 0"""

    lambda_t = np.copy(a_target)
    backward_states = [lambda_t]
    
    # Iterate through pulses in reverse
    for coeffs in reversed(control_pulses):
        K_t_sparse = Kupdate(adjoint_control_matricies, coeffs)
        # Propagate backwards using -dt
        lambda_t = expm_multiply(-dt * (Adjoint_drift_hamiltonian+K_t_sparse), lambda_t)
        
        backward_states.append(lambda_t)

    # Reverse the list so index 0 corresponds to t=0
    backward_states.reverse()
    return backward_states



def gradientCalc(timestep, Kdrift ,Kcontrol, forwardprop, backwardprop, control_pulses, numbins, timeconfig):
    """
    Calculates the gradient using an analytic second-order approximation.
    Reconstructs K_l on the fly by adding the drift and active controls.

    input:
        

    """
    #number of time steps
    steps = len(control_pulses)
    #creating 0 matrix for gradient of every control at every time step
    num_controls = len(Kcontrol)
    grad = np.zeros((steps, num_controls))
    denom = np.linalg.norm(forwardprop[-1]) * np.linalg.norm(backwardprop[-1])
    grad_dt = 0

    for l in range(steps):

        a_l = forwardprop[l]
        b_l = backwardprop[l]
        # Reconstruct the total K_l matrix for this specific time step[cite: 16]
        K_t_control = Kupdate(Kcontrol, control_pulses[l])
        K_l = Kdrift + K_t_control 
        
        # Precompute K_l @ a_l once per time step for efficiency
        K_l_a = K_l.dot(a_l)


        #Gradient with time derative part
        grad_dt += -np.dot(backwardprop[l], K_l_a) / denom

        for k in range(num_controls):
            K_k_c = Kcontrol[k]
            
            # 1. First order term applied to a_l: K_k^c @ a_l
            K_k_a = K_k_c.dot(a_l)
            
            # 2. Commutator applied to a_l: (K_l K_k^c - K_k^c K_l) @ a_l[cite: 22]
            commutator_a = K_l.dot(K_k_a) - K_k_c.dot(K_l_a)
            
            # 3. Combine into the full second-order derivative applied to a_l[cite: 22]
            derivative_a = (timestep * K_k_a) - (0.5 * (timestep ** 2) * commutator_a)
            
            # 4. Final gradient calculation[cite: 22]
            grad[l, k] = -np.dot(b_l, derivative_a) / denom

    totalTimeGrad = grad_dt / numbins
    
    if timeconfig is False:
        totalTimeGrad = 0

    return grad, totalTimeGrad


def initGradientCalc(a_final, a_target, control_pulses, dt, Kdrift, Kcontrol, cartan_indices):

    #calculating the terms for the V vector
    A = np.linalg.norm(a_target)
    V = np.linalg.norm(a_final)
    F = np.dot(a_target, a_final)

    #making sure no division by 0
    if A == 0 or V == 0:
        return np.zeros(len(cartan_indices))

    #Compute terminal gradient vector v_T
    v_T = -(a_target / (A * V)) + (F / (A * (V**3))) * a_final

    #Backward propagate v_T to t = 0 to get v_0 (Eq. B35)
    v_backward_states = backward_propagate_sparse(v_T, control_pulses, dt, Kdrift, Kcontrol)
    v_0 = v_backward_states[0]

    # selction
    # have to extract the operators that correspond to the ones i want 
    #ie cartan indeices are the indeices of the operators in the list that are in the starting operator
    grad_c = v_0[cartan_indices]

    return grad_c



#might have to chnage this for the new gradient calculation
def compute_infidelity(a_final, a_target):

    norm_target_sq = np.linalg.norm(a_final) * np.linalg.norm(a_target)

    #cehck for 0 vector
    if norm_target_sq == 0:
        return 1.0

    return 1.0 - (np.dot(a_final, a_target) / norm_target_sq)


def optimizationloop(falt_pulses, a_target, Kdrift, Kcontrol, Numbins, num_controls, cartan_indices, intconfig, timeconfig, target, alpha):
    #scipy only takes flat pulses so have to remake them into 2d array for our functions
    pulseslength = Numbins*num_controls

    totalTime = falt_pulses[-1]
    a_init = falt_pulses[pulseslength:-1]    
    flatPulses = falt_pulses[0:pulseslength]

    timestep = totalTime/Numbins
    current_pulses = flatPulses.reshape((Numbins, num_controls))

    #forward propogate according to our new or inital pulses
    forwardsprop = propagate_operator_sparse(a_init, current_pulses, timestep, Kdrift, Kcontrol)

    #for saving the propogated state for analysis
    optimizationloop.last_x = falt_pulses
    optimizationloop.final_state = forwardsprop[-1]
    #calculate the infedility of our function
    current_infidelity = compute_infidelity(forwardsprop[-1], a_target)

    #calculate the backwards propogated states
    backwardprop = backward_propagate_sparse(a_target, current_pulses, timestep, Kdrift, Kcontrol)

    #calculate the gradient
    grad_2d, totalTimeGrad = gradientCalc(timestep, Kdrift, Kcontrol, forwardsprop, backwardprop, current_pulses, Numbins,timeconfig)
    grad_2d = grad_2d.flatten()

    #calculate the gradient fro the inital state vector
    InitGrad = np.zeros(len(a_init))
    if intconfig is True:
        InitGrad[cartan_indices] = initGradientCalc(forwardsprop[-1], a_target, current_pulses, timestep, Kdrift, Kcontrol, cartan_indices)

    #stuff for hinge loss factor
    if timeconfig == True:
        scalarfac = hingeLossGradFactor(current_infidelity, target)
        current_infidelity = Hingeloss(current_infidelity,target,alpha,totalTime )
        grad_2d = scalarfac*grad_2d
        InitGrad = scalarfac * InitGrad
        totalTimeGrad = scalarfac * totalTimeGrad + alpha


    #create the total flat gradient vector
    totalGrad = np.append(grad_2d, InitGrad)
    totalGrad = np.append(totalGrad, totalTimeGrad)

    return current_infidelity, totalGrad




#SHOULD MAKE IT A CLASS

def Factorcalc(final,target):
    return np.dot(final, target) / np.dot(target, target)


def CalculateEigenstats(Vec, pauli_strings, num):
    AInit = SparsePauliOp(pauli_strings, Vec)
    AInit = AInit.to_matrix(sparse=True)

    #using dense matrices for smaller systems to get ortohronla eigenvectors in degnerate sapce
    if AInit.shape[0]<=1024:
        evals, evecs = np.linalg.eigh(AInit.toarray())
        return evals[:num], evecs[:, :num]


    evals, evecs = eigsh(AInit, k=num, which='SA', tol=1e-12)
    #ordering eigenvectors and ensureing orthonornammlity here
    order = np.argsort(evals)
    evals = evals[order]
    evecs = evecs[:, order]
    if num > 1:
        evecs, _ = np.linalg.qr(evecs)    
    return  evals, evecs

#nned to calculate the ground state linear superposition
def GSinfil(Final, Target):
    """
    Calculates the overlap between the propogated inital state and the target state, Target can be a list of eigenvectors
    for degenerate cases.

    input: 
        Final - propogated ground state of the intial operator (shape: (dim))
        Target - list of eigenvectors descitbing the GS of the target operator (shape: (dim,degen))

    output:
        infideility 
    
    """
    #conj transpose is a row vector of innerproduct values for each eigenvector in ths space
    overlap = Target.conj().T @ Final
    return 1.0 - np.sum((np.abs(overlap) ** 2))


#  YOU HAVE TO CHNAGE DEGEN IE 2 FOR CALCULATE EIGENSTATES FOR DIFFERENT SYSTEMS
def groundstateinfidelity(controlPulses, a_int_vec, a_target_vec, pauli_strings, HDrift, Hcontrol, dt, g):

    _, gsInital = CalculateEigenstats(a_int_vec, pauli_strings, 1)
    _, gsTarget = CalculateEigenstats(a_target_vec, pauli_strings, 2)

    #flatterning gsinital
    gsInital = gsInital[:, 0]
    #have to make them into sparce matrices as the propogation uses this might be able to use m y pauli version?
    #using pauli matrices as structure ocnstants wernt made so this is easiet way to make sprace matrices
    HDrift= -1j * SparsePauliOp(HDrift,coeffs = np.ones(len(HDrift))*g).to_matrix(sparse=True)
    HControl= [-1j * SparsePauliOp(term).to_matrix(sparse=True) for term in Hcontrol]    
    gsFinal = propagate_operator_sparse(gsInital, controlPulses, dt, HDrift, HControl)[-1]

    state_infidelity = GSinfil(gsFinal, gsTarget)
    return state_infidelity





#QuadraticHingeLoss tests
# ie we have infidilety a part of the loss funciton until we hit our target then we optimize or time only
#absorb 1/g into alpha ot make evotime dimensionaless
def Hingeloss(infidelity, target,alpha,evotime):
    if infidelity<=target:
        loginfil = 0
    else:
        loginfil = np.log(infidelity/target)
    loginfil = 0.5*(loginfil**2)

    return alpha*evotime+loginfil

def hingeLossGradFactor(infidelity,target):
    if infidelity<=target:
        return 0
    logfactor = np.log(infidelity/target)
    return logfactor*1/infidelity







