import MatrixVer.DLA_Cartan_Strcture as dla
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.sparse.linalg import expm_multiply
from qiskit.quantum_info import SparsePauliOp

#note to self the index map and list ordering match

def adjoint_matrices_creation(hamiltonian_ops, dla_list, index_map):
    """
    Calculates the adjoint matrices (structure constants) for a set of operators in H(t), stores
    each as a sparse matrix in a list in the same order as the inital list.
    
    inputs:
        Hamiltonian_Ops: List of pauli operators we want the ajoint control matrices for
        DLA_list: List of every pauli operators in the lie algebra
        (Needed to calculate structure constants)
        index_Map: Dictonary mapping pauli operators labels to 
        index in the list (Needed to calculate structure constants fast)

    outputs:
        adjoint_Matrices: a list of sparse adjoint control matrices
        in the same order as the Hamiltonian_Ops

    Note:
        Should be in DLA file, then all indexmap,paulilist and
        DLA are stored in a file to not be recalculated?
        SHOULD CHECK REAL, NORMALISATION, ANTISYMETRIC
    """

    d = len(dla_list)
    adjoint_matrices = []

    for op in hamiltonian_ops:
        rows, cols, values = dla.get_structure_constant(op, dla_list, index_map)
        # Build sparse matrix directly without converting to dense
        adjoint_sparse = csr_matrix((values, (rows, cols)), shape=(d, d), dtype=float)
        adjoint_matrices.append(adjoint_sparse)
    return adjoint_matrices

def adjoint_control_hamiltonian_creation(adjoint_matrices, coeffs):
    """
    Sums all adjoint control matricies each multiplied by their hamiltonan control coefficants
    to calculate the controlable part of the adjoint representation of the system Hamiltonian H(t) 

    Inputs:
        adjoint_Matrices: List of adjoint control matricies
        Coeffs: list of hamiltonan control coefficants
    
    Output:
        adjoint_control_hamiltonian: the controlable part of the
        adjoint representation of the system Hamiltonian H(t)
    """

    #does this seperatly as avoids summing 0 dense matrix with a sparce one
    adjoint_control_hamiltonian = adjoint_matrices[0] * coeffs[0] # first term

    for adjoint_matrix, coeff in zip(adjoint_matrices[1:], coeffs[1:]):
        adjoint_control_hamiltonian +=(coeff * adjoint_matrix)
    return adjoint_control_hamiltonian

#calculates the time propogation of the intial operator to the
#finla time after d timesteps (size of the inital pulse array)

def propagate_invariant_operator_sparse(a_init, control_pulses, dt, adjoint_drift_hamiltonian, adjoint_control_matrices):
    """
    Forward propogates a expansion coefficant vector of an invarient operator
    according to a set of hamiltonian control coefficants. Uses sparce matrix multiplicatoin

    Inputs
        a_init: The expansion coefficant vector of the invarient operator
        control_pulses: List of hamiltonan control coefficants
        for each time step (number of bins ,number of controls)
        dt: the dimensionless timestep
        adjoint_drift_hamiltonian: the drift part of the adjoint
        representation of the system Hamiltonian H(t) 
        adjoint_control_matrices: the adjoint representation of the
        control operators in the system Hamiltonian H(t) 
      
    Outputs
        forwardsStates: a list containting the propogated expansion
        coefficant vector at each time step

    note:
        The length of control pulses dictates the total time.
      """

    a_t = np.copy(a_init)
    forward_states = [a_t]

    for _, coeffs in enumerate(control_pulses):
        adjoint_control_hamiltonian = adjoint_control_hamiltonian_creation(adjoint_control_matrices, coeffs)

        # Computes exp(dt * K_t) @ a_t directly and efficiently
        a_t = expm_multiply(dt * (adjoint_drift_hamiltonian+adjoint_control_hamiltonian), a_t)

        forward_states.append(a_t)
    return forward_states


def backward_propagate_invariant_operator_sparse(a_target, control_pulses, dt, adjoint_drift_hamiltonian, adjoint_control_matrices):
    """Same as forward propogating vector but reversed calcualtions
    then reversing the list at the end to match time=0 at index 0"""

    lambda_t = np.copy(a_target)
    backward_states = [lambda_t]

    # Iterate through pulses in reverse
    for coeffs in reversed(control_pulses):
        adjoint_control_hamiltonian = adjoint_control_hamiltonian_creation(adjoint_control_matrices, coeffs)
        # Propagate backwards using -dt
        lambda_t = expm_multiply(-dt * (adjoint_drift_hamiltonian+adjoint_control_hamiltonian), lambda_t)

        backward_states.append(lambda_t)

    # Reverse the list so index 0 corresponds to t=0
    backward_states.reverse()
    return backward_states


#MAKE PYETSTS 
def control_time_grad(forwardprop, backwardprop, control_pulses, dt, adjoint_drift_hamiltonian, adjoint_control_matrices, timeconfig):
    """
    Calculates both the gradient of the infideiliy with respect to the hamtiltian
    control coefficants at each time step and the gradient of the
    infidelity with repsct to the total evolution duration. 
    uses an analytic second-order approximation for both. total evolution duration gradient can 
    turned off with timeconfig.

    inputs:
        dt: the dimensionless timestep 
        adjoint_drift_hamiltonian: the drift part of the adjoint
        representation of the system Hamiltonian H(t)
        adjoint_control_matrices: A list of the adjoint representation
        of the controable operators in the system halmiltinaian 
        forwardprop: a list containting the propogated expansion
        coefficant vector at each time step
        backwardprop: a list containting the backward propogated expansion
        coefficant vector of the target invarient operator at each time step
        control_pulses: List of hamiltonan control coefficants for each
        time step (number of bins ,number of controls)
        numbins: the number of bins 
        timeconfig: Boolean on weather to calculate the gradient with 
        respoct to total evolitin time (false is off)
    
    output:
        control_coeff_grad: gradient of infidelity at each time step with repsct
        to the hamiltioan control coefficants value at the time step. 
        total_time_grad: gradient of infidelity with repsct to the total evolution time. 

    notes
        forward prop and backward prop should match the name forward states ect, 
        order of parameters should be the same for all functoins really 
        SHOULD DO TEST WITH PYETS COMPARING TO NTEWTON       
    """

    num_bins, num_controls = np.shape(control_pulses)

    #creating blank arrays for the gradients
    control_coeff_grad = np.zeros((num_bins, num_controls))
    dt_grad = 0

    #calculating the normalisatoin factor for the gradients ||a(0)||*||A(T)||
    normalisation_factor = np.linalg.norm(forwardprop[-1]) * np.linalg.norm(backwardprop[-1])

    #looping over time steps
    for l in range(num_bins):

        a_l = forwardprop[l]
        b_l = backwardprop[l]

        #Constructing the adjoint rep of the full hamtiltioan at time step L (control part changes drift is constant)

        adjoint_control_hamiltonian_l = adjoint_control_hamiltonian_creation(adjoint_control_matrices, control_pulses[l])
        adjoint_hamiltonian_l = adjoint_drift_hamiltonian + adjoint_control_hamiltonian_l

        # Precompute K_l @ a_l once per time step for efficiency
        adjoint_hamiltonian_a_l = adjoint_hamiltonian_l.dot(a_l)

        #Gradient with time derative part
        if timeconfig is True:
            dt_grad += -np.dot(b_l, adjoint_hamiltonian_a_l) / normalisation_factor

        #looping over indivudaul controls
        for k in range(num_controls):
            adjoint_control_matrix_k = adjoint_control_matrices[k]

            # 1. First order term applied to a_l: K_k^c @ a_l
            adjoint_control_matrix_k_l = adjoint_control_matrix_k.dot(a_l)

            # 2. Commutator applied to a_l: (K_l K_k^c - K_k^c K_l) @ a_l
            commutator_a = adjoint_hamiltonian_l.dot(adjoint_control_matrix_k_l) - adjoint_control_matrix_k.dot(adjoint_hamiltonian_a_l)

            # 3. Combine into the full second-order derivative applied to a_l
            derivative_a = (dt * adjoint_control_matrix_k_l) - (0.5 * (dt ** 2) * commutator_a)

            # 4. Final gradient calculation
            control_coeff_grad[l, k] = -np.dot(b_l, derivative_a) / normalisation_factor

    total_time_grad = dt_grad / num_bins

    return control_coeff_grad, total_time_grad


def initial_grad(a_final, a_target, control_pulses, dt, adjoint_drift_hamiltonian, adjoint_control_matrices, cartan_indices):
    """
    Calculates the gradient of the infideilty with respect to the
    starting invairent operators expansions coefficants.

    input:
        a_final: The invarient opertors fully propogated expansion coeffcients 
        a_target: The targets opertors expansion coeffcients 
        control_pulses: List of hamiltonan control 
        coefficants for each time step (number of bins ,number of controls)
        dt: the dimensionless timestep 
        adjoint_drift_hamiltonian: the drift part of the 
        adjoint representation of the system Hamiltonian H(t)
        adjoint_control_matrices: A list of the adjoint representation
        of the controable operators in the system halmiltinaian 
        cartan_indices: List of index numbers where the pauli operator in the pauli lie array is
        in the cartan subalgebra 
        (by turn also the index numbers of the adjoint rep and the expansion coefficant vectors)

    output:
        int_invarient_expansion_grad: gradient of the infideilty with respect
        to the starting invairent operators expansions coefficants.
    
    notes:
    """

    #calculating the terms for the V vector
    a = np.linalg.norm(a_target)
    v = np.linalg.norm(a_final)
    f = np.dot(a_target, a_final)

    #making sure no division by 0
    if a == 0 or v == 0:
        return np.zeros(len(cartan_indices))

    #Compute terminal gradient vector v_T
    v_t = -(a_target / (a * v)) + (f / (a * (v**3))) * a_final

    #Backward propagate v_T to t = 0 to get v_0 (Eq. B35)
    v_backward_states = backward_propagate_invariant_operator_sparse(v_t, control_pulses, dt, adjoint_drift_hamiltonian, adjoint_control_matrices)
    v_0 = v_backward_states[0]

    # selction
    # have to extract the operators that correspond to the ones i want
    #ie cartan indeices are the indeices of the operators in the
    #list that are in the starting operator
    int_invarient_expansion_grad = v_0[cartan_indices]

    return int_invarient_expansion_grad



def compute_infidelity(a_final, a_target):
    """
        Calculates the infidelity of the propogated invarient operator and the target operator
    """
    normalisation = np.linalg.norm(a_final) * np.linalg.norm(a_target)
    return 1.0 - (np.dot(a_final, a_target) / normalisation)


def optimizationloop(flat_pulses, a_target, adjoint_drift_hamiltonian, adjoint_control_matrices, num_bins, cartan_indices, intconfig, timeconfig, target, alpha):
    """
        calculates the infideiltys gradient with respect to control coefficant pulses,
        total evolution duration and inital invairent operator expansion coefficants
        for a given set of each.
    
        input:
            flat_pulses: a flat array containing the current best value for control
            coefficant values at each time step in order ([0:Numbins*num_controls]),
            expansion coefficant of the inital invairent operator([Numbins*num_controls:-1]),
            total evolutoin duration ([-1]) (it is flat as scipy optimize returns flat arrays)
            a_target: The targets opertors expansion coeffcients 
            adjoint_drift_hamiltonian: the drift part of the adjoint representation of the system
            Hamiltonian H(t)
            adjoint_control_Matrices: A list of the adjoint representation of the controable 
            operators in the system halmiltinaian 
            numbins: The number of bins used to divide up total evolution duration
            cartan_indices: List of index numbers where the pauli operator in the pauli lie
            array is in the cartan subalgebra 
            (by turn also the index numbers of the adjoint rep and the expansion coefficant vectors)
            intconfig - boolean for if to optimize for the intial invarient operators exoansion
            coefficants
            timeconfig - boolean for if to optimize for total evolution duration 
            (True means we do, currently set up to use hinge loss if so)
            target - currently the target infidelity for hinge loss
            alpha - currently paramter used to tune hinge loss

        output:
            current_infidelity: The current infideilty
            total_grad: a flat array containing the infideiltys gradient with respect to control 
            coefficant pulses, at each time step in order ([0:Numbins*num_controls]),
            expansion coefficant of the inital invairent operator([Numbins*num_controls:-1]), 
            total evolutoin duration ([-1]) (it is flat as scipy optimize needs flat arrays)

    """
    #scipy only takes flat pulses so have to remake them into 2d array for our functions

    #CAN WORK OUT NUMBINS FROM FLAT PULESES USING SIZE OF A TARGET BETTER????
    num_controls = len(adjoint_control_matrices)
    pulseslength = num_bins*num_controls

    #extracting the arrays of the values we need
    total_time = flat_pulses[-1]
    a_init = flat_pulses[pulseslength:-1]    
    pulse_values = flat_pulses[0:pulseslength]

    dt = total_time/num_bins
    #making it 2d for my functions to use
    current_pulses = pulse_values.reshape((num_bins, num_controls))

    #forward and backward propogate according to our new or inital pulses
    forwardsprop = propagate_invariant_operator_sparse(a_init, current_pulses, dt, adjoint_drift_hamiltonian, adjoint_control_matrices)
    backwardprop = backward_propagate_invariant_operator_sparse(a_target, current_pulses, dt, adjoint_drift_hamiltonian, adjoint_control_matrices)

    #calculate the infedility of our function
    a_final=forwardsprop[-1]
    current_infidelity = compute_infidelity(a_final, a_target)


    #calculate the gradient and flattern for scipy to use
    control_coeff_grad, total_time_grad = control_time_grad(forwardsprop, backwardprop, current_pulses, dt, adjoint_drift_hamiltonian, adjoint_control_matrices, timeconfig)
    control_coeff_grad = control_coeff_grad.flatten()

    #calculate the gradient fro the inital state vector
    init_grad = np.zeros(len(a_init))
    if intconfig is True:
        init_grad[cartan_indices] = initial_grad(a_final, a_target, current_pulses, dt, adjoint_drift_hamiltonian, adjoint_control_matrices, cartan_indices)


    #for saving the propogated state for analysis
    optimizationloop.last_x = flat_pulses
    optimizationloop.final_state = a_final


    #stuff for hinge loss factor
    if timeconfig is True:
        scalarfac = hingeLossGradFactor(current_infidelity, target)
        current_infidelity = Hingeloss(current_infidelity,target,alpha, total_time)
        control_coeff_grad = scalarfac*control_coeff_grad
        init_grad = scalarfac * init_grad
        total_time_grad = scalarfac * total_time_grad + alpha


    #create the total flat gradient vector
    total_grad = np.append(control_coeff_grad, init_grad)
    total_grad = np.append(total_grad, total_time_grad)

    return current_infidelity, total_grad




#SHOULD MAKE IT A CLASS

def Factorcalc(final,target):
    """
        Calculates the scaleing factor to match the target and propogated invairent operators
    """
    return np.dot(final, target) / np.dot(target, target)


def CalculateEigenstats(vec, pauli_strings, num):
    a_init = SparsePauliOp(pauli_strings, vec)
    a_init = a_init.to_matrix(sparse=True)

    #using dense matrices for smaller systems to get ortohronla eigenvectors in degnerate sapce
    if a_init.shape[0]<=1024:
        evals, evecs = np.linalg.eigh(a_init.toarray())
        return evals[:num], evecs[:, :num]


    evals, evecs = eigsh(a_init, k=num, which='SA', tol=1e-12)
    #ordering eigenvectors and ensureing orthonornammlity here
    order = np.argsort(evals)
    evals = evals[order]
    evecs = evecs[:, order]
    if num > 1:
        evecs, _ = np.linalg.qr(evecs)    
    return  evals, evecs

#nned to calculate the ground state linear superposition
def GSinfil(final, target):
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
    overlap = target.conj().T @ final
    return 1.0 - np.sum((np.abs(overlap) ** 2))


#  YOU HAVE TO CHNAGE DEGEN IE 2 FOR CALCULATE EIGENSTATES FOR DIFFERENT SYSTEMS
def groundstateinfidelity(control_pulses, a_int_vec, a_target_vec, pauli_strings, h_drift, h_control, dt, g):

    _, gs_initial = CalculateEigenstats(a_int_vec, pauli_strings, 1)
    _, gs_target = CalculateEigenstats(a_target_vec, pauli_strings, 2)

    #flatterning gsinital
    gs_initial = gs_initial[:, 0]
    #have to make them into sparce matrices as the propogation uses this might be able to use m y pauli version?
    #using pauli matrices as structure ocnstants wernt made so this is easiet way to make sprace matrices
    h_drift = -1j * SparsePauliOp(h_drift, coeffs=np.ones(len(h_drift))*g).to_matrix(sparse=True)
    h_control = [-1j * SparsePauliOp(term).to_matrix(sparse=True) for term in h_control]    
    gs_final = propagate_invariant_operator_sparse(gs_initial, control_pulses, dt, h_drift, h_control)[-1]

    state_infidelity = GSinfil(gs_final, gs_target)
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







