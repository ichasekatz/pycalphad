cimport cython
import numpy as np
cimport numpy as np
from pycalphad.core.composition_set cimport CompositionSet
from pycalphad.core.constants import MIN_SITE_FRACTION
cimport scipy.linalg.cython_lapack as cython_lapack
from libc.stdlib cimport malloc, free
from libc.math cimport isnan

@cython.boundscheck(False)
cdef void lstsq(double *A, int M, int N, double* x, double rcond) nogil:
    # Note: This function will destroy input matrix A
    cdef int i
    cdef int NRHS = 1
    cdef int iwork = 0
    cdef int info = 0
    cdef int SMLSIZ = 50  # this is a guess
    cdef int NLVL = 10  # this is also a guess
    cdef int lwork = 12*N + 2*N*SMLSIZ + 8*N*NLVL + N*NRHS + (SMLSIZ+1)**2
    cdef int rank = 0
    cdef double* work = <double*>malloc(lwork * sizeof(double))
    cdef double* singular_values = <double*>malloc(N * sizeof(double))
    cdef bint isfinite = True

    for i in range(M*N):
        if isnan(A[i]):
            isfinite = False

    if not isfinite:
        for i in range(N):
            x[i] = 0
    else:
        cython_lapack.dgelsd(&M, &N, &NRHS, A, &N, x, &M, singular_values, &rcond, &rank,
                            work, &lwork, &iwork, &info)
    free(singular_values)
    free(work)
    if info != 0:
        for i in range(N):
            x[i] = -1e19

cpdef void lstsq_check_infeasible(double[:,::] A, double[::] b, double[::] out_x):
    # Note: This function will destroy input matrix A
    A_copy = np.copy(A)
    b_copy = np.copy(b)
    lstsq(&A[0,0], A.shape[0], A.shape[1],
        &out_x[0], 1e-16)
    residual = np.sum(np.square(np.dot(A_copy, out_x) - b_copy))
    if residual > 1e-6:
        # lstsq solution is spurious; throw it away
        out_x[:] = np.nan


@cython.boundscheck(False)
cdef void lstsq_multi_rhs(double *A, int M, int N, double* B, int NRHS, double rcond) nogil:
    """Solve min ||A @ X - B||_F for X with NRHS right-hand-side columns.

    Parameters
    ----------
    A : double *
        M×N matrix (column-major, LDA=N as in existing ``lstsq``).  Destroyed on exit.
    M, N : int
        Rows and columns of A.
    B : double *
        M×NRHS right-hand-side matrix (column-major, LDB=M).  On exit the first
        N rows of each column hold the corresponding solution column.  Destroyed.
    NRHS : int
        Number of right-hand-side columns.
    rcond : double
        Singular-value threshold passed to dgelsd.
    """
    cdef int i
    cdef int iwork = 0
    cdef int info = 0
    cdef int SMLSIZ = 50
    cdef int NLVL = 10
    cdef int lwork = 12*N + 2*N*SMLSIZ + 8*N*NLVL + N*NRHS + (SMLSIZ+1)**2
    cdef int rank = 0
    cdef double* work = <double*>malloc(lwork * sizeof(double))
    cdef double* singular_values = <double*>malloc(N * sizeof(double))
    cdef bint any_nan = False

    for i in range(M * N):
        if isnan(A[i]):
            any_nan = True
            break

    if any_nan:
        for i in range(M * NRHS):
            B[i] = 0.0
    else:
        cython_lapack.dgelsd(&M, &N, &NRHS, A, &N, B, &M, singular_values, &rcond, &rank,
                            work, &lwork, &iwork, &info)
    free(singular_values)
    free(work)
    if info != 0:
        for i in range(N * NRHS):
            B[i] = -1e19


cpdef np.ndarray lstsq_check_infeasible_multi(double[:, :] A, double[:, :] B):
    """Batched least-squares solve:  min ||A @ X - B||_F for X (NRHS columns).

    Parameters
    ----------
    A : (M, N) array.  Destroyed internally; a copy is taken.
    B : (M, NRHS) array of right-hand-side columns.

    Returns
    -------
    X : (M, NRHS) ndarray where X[:N, k] is the solution for column k.
        Columns with residual > 1e-6 are set to NaN.
    """
    cdef int M = A.shape[0]
    cdef int N = A.shape[1]
    cdef int NRHS = B.shape[1]
    cdef int k
    cdef np.ndarray[np.float64_t, ndim=2, mode='fortran'] A_np
    cdef np.ndarray[np.float64_t, ndim=2, mode='fortran'] X_np

    # dgelsd expects column-major (Fortran) storage for both A and B.
    # construct_equilibrium_system returns Fortran-order; preserve that convention.
    A_np = np.array(A, order='F', dtype=np.float64)
    X_np = np.array(B, order='F', dtype=np.float64)   # B copied; solutions overwrite first N rows

    lstsq_multi_rhs(&A_np[0, 0], M, N, &X_np[0, 0], NRHS, 1e-16)

    # Feasibility check per column
    A_ref = np.asarray(A)
    for k in range(NRHS):
        residual = float(np.sum(np.square(A_ref @ np.asarray(X_np)[:N, k] - np.asarray(B)[:, k])))
        if residual > 1e-6:
            X_np[:, k] = np.nan
    return np.asarray(X_np)


cpdef object compute_jansson_sensitivities(SystemSpecification spec, SystemState state,
                                           double[:, :] rhs_matrix):
    """Batched Jansson sensitivity solve: J X = B with NRHS right-hand-side columns.

    This function reuses a single equilibrium matrix factorization to compute
    multiple sensitivity vectors simultaneously.  The caller is responsible for
    assembling the right-hand-side columns in ``rhs_matrix`` according to the
    physical perturbation of interest (e.g., a different model parameter for each
    column).  The equilibrium system matrix J is the same for all columns.

    Parameters
    ----------
    spec : SystemSpecification
        Current system specification (fixed/free state variables unchanged).
    state : SystemState
        Converged equilibrium state.
    rhs_matrix : (system_size, NRHS) C-contiguous float64 array
        Each column is a right-hand-side vector for one sensitivity request.
        The expected ordering within each column matches the structure of
        ``construct_equilibrium_system`` output:
        [mu_indices | phase_amount_indices | statevar_indices | extra_row].

    Returns
    -------
    soln_matrix : (system_size, NRHS) ndarray
        Column k holds the sensitivity solution for the k-th RHS column.
        NaN entries indicate an infeasible (high-residual) solution.
    """
    cdef int system_size = rhs_matrix.shape[0]
    cdef int NRHS = rhs_matrix.shape[1]

    equilibrium_matrix, _ = construct_equilibrium_system(spec, state, 0)

    soln = lstsq_check_infeasible_multi(equilibrium_matrix, rhs_matrix)
    return np.asarray(soln)

@cython.boundscheck(False)
cdef void invert_matrix(double *A, int N, int* ipiv) nogil:
    "A will be overwritten."
    cdef int info = 0
    cdef int i
    cdef double* work = <double*>malloc(N * sizeof(double))
    cdef bint isfinite = True

    for i in range(N**2):
        if isnan(A[i]):
            isfinite = False

    if not isfinite:
        for i in range(N**2):
            A[i] = 0
    else:
        cython_lapack.dgetrf(&N, &N, A, &N, ipiv, &info)
        cython_lapack.dgetri(&N, A, &N, ipiv, work, &N, &info)

    free(work)
    if info != 0:
        for i in range(N**2):
            A[i] = -1e19

@cython.boundscheck(False)
cdef void compute_phase_matrix(double[:,::1] phase_matrix, double[:,::1] hess,
                               double[:, ::1] cons_jac_tmp, double[:, ::1] phase_local_jac_tmp,
                               double[:, ::1] mass_hess_tmp,
                               CompositionSet compset, int num_statevars, double[::1] chemical_potentials,
                               double[::1] phase_dof) nogil:
    "Compute the LHS of Eq. 41, Sundman 2015."
    cdef int comp_idx, i, j
    cdef int num_components = chemical_potentials.shape[0]
    compset.phase_record.internal_cons_jac(cons_jac_tmp, phase_dof)
    if compset.num_phase_local_conditions > 0:
        compset.phase_record.phase_local_cons_jac(phase_local_jac_tmp, phase_dof, compset.phase_local_cons_jac)

    for i in range(compset.phase_record.phase_dof):
        for j in range(compset.phase_record.phase_dof):
            phase_matrix[i, j] = hess[num_statevars+i, num_statevars+j]

    # Special case for ionic liquids where P/Q make the moles non-linear in the
    # site fractions. Eq. 37 of Sundman only does a Taylor expansion of G, but for this
    # model we should also linearize the $\partial M / \partial y$ term by an expansion.
    # This introduces chemical potentials into the phase matrix and we use the ones
    # from the previous iteration.
    for comp_idx in range(num_components):
        compset.phase_record.formulamole_hess(mass_hess_tmp, phase_dof, comp_idx)
        for i in range(compset.phase_record.phase_dof):
            for j in range(compset.phase_record.phase_dof):
                phase_matrix[i, j] -= chemical_potentials[comp_idx] * mass_hess_tmp[num_statevars+i, num_statevars+j]

    for i in range(compset.phase_record.num_internal_cons):
        for j in range(compset.phase_record.phase_dof):
            phase_matrix[compset.phase_record.phase_dof+i, j] = cons_jac_tmp[i, num_statevars+j]
            phase_matrix[j, compset.phase_record.phase_dof+i] = cons_jac_tmp[i, num_statevars+j]

    for i in range(compset.num_phase_local_conditions):
        for j in range(compset.phase_record.phase_dof):
            phase_matrix[compset.phase_record.phase_dof+compset.phase_record.num_internal_cons+i, j] = phase_local_jac_tmp[i, num_statevars+j]
            phase_matrix[j, compset.phase_record.phase_dof+compset.phase_record.num_internal_cons+i] = phase_local_jac_tmp[i, num_statevars+j]


cdef void write_row_stable_phase(double[:] out_row, double* out_rhs, int[::1] free_chemical_potential_indices,
                                 int[::1] free_stable_compset_indices, int[::1] free_statevar_indices,
                                 int[::1] fixed_chemical_potential_indices, double[::1] chemical_potentials,
                                 double[:, ::1] masses, double[::1] grad, double energy):
    # 1a. This phase row: free chemical potentials
    cdef int free_variable_column_offset = 0
    cdef int chempot_idx, statevar_idx, i
    for i in range(free_chemical_potential_indices.shape[0]):
        chempot_idx = free_chemical_potential_indices[i]
        out_row[free_variable_column_offset + i] = masses[chempot_idx, 0]
    free_variable_column_offset += free_chemical_potential_indices.shape[0]
    # 1a. This phase row: free stable composition sets = zero contribution
    free_variable_column_offset += free_stable_compset_indices.shape[0]
    # 1a. This phase row: free state variables
    for i in range(free_statevar_indices.shape[0]):
        statevar_idx = free_statevar_indices[i]
        out_row[free_variable_column_offset + i] = -grad[statevar_idx]
    out_rhs[0] = energy
    # 4. Subtract fixed chemical potentials from each phase RHS
    for i in range(fixed_chemical_potential_indices.shape[0]):
        chempot_idx = fixed_chemical_potential_indices[i]
        out_rhs[0] -= masses[chempot_idx, 0] * chemical_potentials[chempot_idx]

cdef void write_row_fixed_mole_fraction(double[:] out_row, double* out_rhs, int component_idx,
                                        int[::1] free_chemical_potential_indices, int[::1] free_stable_compset_indices,
                                        int[::1] free_statevar_indices, int[::1] fixed_chemical_potential_indices,
                                        double[::1] chemical_potentials,
                                        double [::1] system_mole_fractions, double current_system_amount,
                                        double[:, ::1] mass_jac, double[:, ::1] c_component,
                                        double[:, ::1] c_statevars, double[::1] c_G, double[:, ::1] masses,
                                        double moles_normalization, double[::1] moles_normalization_grad,
                                        double[::1] phase_amt, int idx, double prefactor):
    if prefactor == 0.0:
        return
    cdef int free_variable_column_offset = 0
    cdef int num_statevars = c_statevars.shape[1]
    cdef int chempot_idx, compset_idx, statevar_idx, i, j
    # 2a. This component row: free chemical potentials
    for i in range(free_chemical_potential_indices.shape[0]):
        chempot_idx = free_chemical_potential_indices[i]
        for j in range(c_component.shape[1]):
            out_row[free_variable_column_offset + i] += prefactor * \
                (phase_amt[idx]/current_system_amount) * mass_jac[component_idx, num_statevars+j] * c_component[chempot_idx, j]
        for j in range(c_component.shape[1]):
            out_row[free_variable_column_offset + i] += prefactor * \
                (phase_amt[idx]/current_system_amount) * (-system_mole_fractions[component_idx] * moles_normalization_grad[num_statevars+j]) * c_component[chempot_idx, j]
    free_variable_column_offset += free_chemical_potential_indices.shape[0]
    # 2a. This component row: free stable composition sets
    for i in range(free_stable_compset_indices.shape[0]):
        compset_idx = free_stable_compset_indices[i]
        # Only fill this out if the current idx is equal to a free composition set
        if compset_idx == idx:
            out_row[free_variable_column_offset + i] += prefactor * \
                (1./current_system_amount)*(masses[component_idx, 0] - system_mole_fractions[component_idx] * moles_normalization)
    free_variable_column_offset += free_stable_compset_indices.shape[0]
    # 2a. This component row: free state variables
    for i in range(free_statevar_indices.shape[0]):
        statevar_idx = free_statevar_indices[i]
        for j in range(c_statevars.shape[0]):
            out_row[free_variable_column_offset + i] += prefactor * \
                (phase_amt[idx]/current_system_amount) * mass_jac[component_idx, num_statevars+j] * c_statevars[j, statevar_idx]
        for j in range(c_statevars.shape[0]):
            out_row[free_variable_column_offset + i] += prefactor * \
                (phase_amt[idx]/current_system_amount) * (-system_mole_fractions[component_idx] * moles_normalization_grad[num_statevars+j]) * c_statevars[j, statevar_idx]
    # 3.
    for j in range(c_G.shape[0]):
        out_rhs[0] += -prefactor * (phase_amt[idx]/current_system_amount) * \
            mass_jac[component_idx, num_statevars+j] * c_G[j]
    for j in range(c_G.shape[0]):
        out_rhs[0] += -prefactor * (phase_amt[idx]/current_system_amount) * \
            (-system_mole_fractions[component_idx] * moles_normalization_grad[num_statevars+j]) * c_G[j]
    # 4. Subtract fixed chemical potentials from phase RHS
    for i in range(fixed_chemical_potential_indices.shape[0]):
        chempot_idx = fixed_chemical_potential_indices[i]
        # 5. Subtract fixed chemical potentials from fixed component RHS
        for j in range(c_component.shape[1]):
            out_rhs[0] -= prefactor * (phase_amt[idx]/current_system_amount) * chemical_potentials[
                chempot_idx] * mass_jac[component_idx, num_statevars+j] * c_component[chempot_idx, j]
        for j in range(c_component.shape[1]):
            out_rhs[0] -= prefactor * (phase_amt[idx]/current_system_amount) * chemical_potentials[
                chempot_idx] * (-system_mole_fractions[component_idx] * moles_normalization_grad[num_statevars+j]) * c_component[chempot_idx, j]

cdef void write_row_fixed_mole_amount(double[:] out_row, double* out_rhs, int component_idx,
                                      int[::1] free_chemical_potential_indices, int[::1] free_stable_compset_indices,
                                      int[::1] free_statevar_indices, int[::1] fixed_chemical_potential_indices,
                                      double[::1] chemical_potentials,
                                      double[:, ::1] mass_jac, double[:, ::1] c_component,
                                      double[:, ::1] c_statevars, double[::1] c_G, double[:, ::1] masses,
                                      double[::1] phase_amt, int idx):
    cdef int free_variable_column_offset = 0
    cdef int num_statevars = c_statevars.shape[1]
    cdef int i, j, chempot_idx, compset_idx, statevar_idx
    # 2a. This component row: free chemical potentials
    for i in range(free_chemical_potential_indices.shape[0]):
        chempot_idx = free_chemical_potential_indices[i]
        for j in range(c_component.shape[1]):
            out_row[free_variable_column_offset + i] += \
                phase_amt[idx] * mass_jac[component_idx, num_statevars+j] * c_component[chempot_idx, j]
    free_variable_column_offset += free_chemical_potential_indices.shape[0]
    # 2a. This component row: free stable composition sets
    for i in range(free_stable_compset_indices.shape[0]):
        compset_idx = free_stable_compset_indices[i]
        # Only fill this out if the current idx is equal to a free composition set
        if compset_idx == idx:
            out_row[free_variable_column_offset + i] += masses[component_idx, 0]
    free_variable_column_offset += free_stable_compset_indices.shape[0]
    # 2a. This component row: free state variables
    for i in range(free_statevar_indices.shape[0]):
        statevar_idx = free_statevar_indices[i]
        for j in range(c_statevars.shape[0]):
            out_row[free_variable_column_offset + i] += \
                phase_amt[idx] * mass_jac[component_idx, num_statevars+j] * c_statevars[j, statevar_idx]
    # 3.
    for j in range(c_G.shape[0]):
        out_rhs[0] += -phase_amt[idx] * mass_jac[component_idx, num_statevars+j] * c_G[j]
    # 4. Subtract fixed chemical potentials from each phase RHS
    for i in range(fixed_chemical_potential_indices.shape[0]):
        chempot_idx = fixed_chemical_potential_indices[i]
        # 6. Subtract fixed chemical potentials from the N=1 row
        for j in range(c_component.shape[1]):
            out_rhs[0] -= phase_amt[idx] * chemical_potentials[
                chempot_idx] * mass_jac[component_idx, num_statevars+j] * c_component[chempot_idx, j]


cdef void fill_equilibrium_system(double[::1,:] equilibrium_matrix, double[::1] equilibrium_rhs,
                                  SystemSpecification spec, SystemState state):
    cdef int stable_idx, idx, component_row_offset, component_idx, fixed_idx, free_idx
    cdef int fixed_component_idx, comp_idx, system_amount_index, fixed_molefrac_cond_idx
    cdef CompositionSet compset
    cdef CompsetState csst
    cdef int num_components = state.chemical_potentials.shape[0]
    cdef int num_stable_phases = state.free_stable_compset_indices.shape[0]
    cdef int num_fixed_phases = spec.fixed_stable_compset_indices.shape[0]
    cdef int num_fixed_mole_fraction_conditions = spec.prescribed_mole_fraction_rhs.shape[0]
    cdef double prefactor

    for stable_idx in range(state.free_stable_compset_indices.shape[0]):
        idx = state.free_stable_compset_indices[stable_idx]
        compset = state.compsets[idx]
        csst = state.cs_states[idx]

        write_row_stable_phase(equilibrium_matrix[stable_idx, :], &equilibrium_rhs[stable_idx], spec.free_chemical_potential_indices,
                               state.free_stable_compset_indices, spec.free_statevar_indices, spec.fixed_chemical_potential_indices,
                               state.chemical_potentials, csst.masses, csst.grad, csst.energy)

    # Handle phases which are fixed to be stable at some amount
    # Example shown in Eq. 60, Sundman et al 2015
    for fixed_idx in range(spec.fixed_stable_compset_indices.shape[0]):
        idx = spec.fixed_stable_compset_indices[fixed_idx]
        compset = state.compsets[idx]
        csst = state.cs_states[idx]
        write_row_stable_phase(equilibrium_matrix[num_stable_phases + fixed_idx, :],
                               &equilibrium_rhs[num_stable_phases + fixed_idx], spec.free_chemical_potential_indices,
                               state.free_stable_compset_indices, spec.free_statevar_indices, spec.fixed_chemical_potential_indices,
                               state.chemical_potentials, csst.masses, csst.grad, csst.energy)

    for stable_idx in range(state.free_stable_compset_indices.shape[0]):
        idx = state.free_stable_compset_indices[stable_idx]
        compset = state.compsets[idx]
        csst = state.cs_states[idx]
        # 2. Contribute to the row of all fixed mole fraction conditions
        component_row_offset = num_stable_phases + num_fixed_phases
        for fixed_molefrac_cond_idx in range(num_fixed_mole_fraction_conditions):
            for component_idx in range(spec.prescribed_mole_fraction_coefficients.shape[1]):
                prefactor = spec.prescribed_mole_fraction_coefficients[fixed_molefrac_cond_idx, component_idx]
                write_row_fixed_mole_fraction(equilibrium_matrix[component_row_offset + fixed_molefrac_cond_idx, :],
                                            &equilibrium_rhs[component_row_offset + fixed_molefrac_cond_idx],
                                            component_idx, spec.free_chemical_potential_indices,
                                            state.free_stable_compset_indices,
                                            spec.free_statevar_indices, spec.fixed_chemical_potential_indices,
                                            state.chemical_potentials,
                                            state.mole_fractions, state.system_amount, csst.mass_jac,
                                            csst.c_component, csst.c_statevars,
                                            csst.c_G, csst.masses, csst.moles_normalization,
                                            csst.moles_normalization_grad, state.phase_amt, idx, prefactor)

        system_amount_index = component_row_offset + num_fixed_mole_fraction_conditions
        # 2X. Also handle the N=1 row
        for component_idx in range(num_components):
            write_row_fixed_mole_amount(equilibrium_matrix[system_amount_index, :],
                                        &equilibrium_rhs[system_amount_index], component_idx,
                                        spec.free_chemical_potential_indices, state.free_stable_compset_indices,
                                        spec.free_statevar_indices, spec.fixed_chemical_potential_indices,
                                        state.chemical_potentials, csst.mass_jac, csst.c_component,
                                        csst.c_statevars, csst.c_G, csst.masses,
                                        state.phase_amt, idx)

    for fixed_idx in range(spec.fixed_stable_compset_indices.shape[0]):
        idx = spec.fixed_stable_compset_indices[fixed_idx]
        compset = state.compsets[idx]
        csst = state.cs_states[idx]
        # 2. Contribute to the row of all fixed mole fraction conditions
        component_row_offset = num_stable_phases + num_fixed_phases
        for fixed_molefrac_cond_idx in range(num_fixed_mole_fraction_conditions):
            for component_idx in range(spec.prescribed_mole_fraction_coefficients.shape[1]):
                prefactor = spec.prescribed_mole_fraction_coefficients[fixed_molefrac_cond_idx, component_idx]
                write_row_fixed_mole_fraction(equilibrium_matrix[component_row_offset + fixed_molefrac_cond_idx, :],
                                            &equilibrium_rhs[component_row_offset + fixed_molefrac_cond_idx],
                                            component_idx, spec.free_chemical_potential_indices,
                                            state.free_stable_compset_indices,
                                            spec.free_statevar_indices, spec.fixed_chemical_potential_indices,
                                            state.chemical_potentials,
                                            state.mole_fractions, state.system_amount, csst.mass_jac,
                                            csst.c_component, csst.c_statevars,
                                            csst.c_G, csst.masses, csst.moles_normalization,
                                            csst.moles_normalization_grad, state.phase_amt, idx, prefactor)

        system_amount_index = component_row_offset + num_fixed_mole_fraction_conditions
        # 2X. Also handle the N=1 row
        for component_idx in range(num_components):
            write_row_fixed_mole_amount(equilibrium_matrix[system_amount_index, :],
                                        &equilibrium_rhs[system_amount_index], component_idx,
                                        spec.free_chemical_potential_indices, state.free_stable_compset_indices,
                                        spec.free_statevar_indices, spec.fixed_chemical_potential_indices,
                                        state.chemical_potentials, csst.mass_jac, csst.c_component,
                                        csst.c_statevars, csst.c_G, csst.masses,
                                        state.phase_amt, idx)


    # Add mass residual to fixed component row RHS, plus N=1 row
    component_row_offset = num_stable_phases + num_fixed_phases
    system_amount_index = component_row_offset + num_fixed_mole_fraction_conditions
    for fixed_molefrac_cond_idx in range(num_fixed_mole_fraction_conditions):
        component_residual = np.dot(spec.prescribed_mole_fraction_coefficients[fixed_molefrac_cond_idx, :], state.mole_fractions) - spec.prescribed_mole_fraction_rhs[fixed_molefrac_cond_idx]
        equilibrium_rhs[component_row_offset + fixed_molefrac_cond_idx] -= component_residual
    system_residual = state.system_amount - spec.prescribed_system_amount
    equilibrium_rhs[system_amount_index] -= system_residual


cdef class SystemSpecification:
    def __init__(self, int num_statevars, int num_components, double prescribed_system_amount,
                   double[::1] initial_chemical_potentials, double[:, ::1] prescribed_mole_fraction_coefficients,
                   double[::1] prescribed_mole_fraction_rhs, int[::1] free_chemical_potential_indices,
                   int[::1] free_statevar_indices, int[::1] fixed_chemical_potential_indices,
                   int[::1] fixed_statevar_indices, int[::1] fixed_stable_compset_indices, bint debugging_output=False):
        self.num_statevars = num_statevars
        self.num_components = num_components
        self.prescribed_system_amount = prescribed_system_amount
        self.initial_chemical_potentials = initial_chemical_potentials
        self.prescribed_mole_fraction_coefficients = prescribed_mole_fraction_coefficients
        self.prescribed_mole_fraction_rhs = prescribed_mole_fraction_rhs
        self.free_chemical_potential_indices = free_chemical_potential_indices
        self.free_statevar_indices = free_statevar_indices
        self.fixed_chemical_potential_indices = fixed_chemical_potential_indices
        self.fixed_statevar_indices = fixed_statevar_indices
        self.fixed_stable_compset_indices = fixed_stable_compset_indices
        self.max_num_free_stable_phases = num_components + len(free_statevar_indices) - len(fixed_stable_compset_indices)
        self.debugging_output = debugging_output

        # The prescribed mole fraction conditions, together with the
        # normalization condition (mole fractions sum to one), may uniquely
        # determine the mole fractions of some components. Convergence of the
        # composition residuals (check_convergence) tests each determined
        # component against its unique value. Prescribed rows involving any
        # undetermined component are not covered by those tests and are
        # checked directly as row residuals.
        num_conditions = self.prescribed_mole_fraction_rhs.shape[0]
        condition_matrix = np.empty((num_conditions + 1, num_components))
        condition_matrix[:num_conditions, :] = self.prescribed_mole_fraction_coefficients
        condition_matrix[num_conditions, :] = 1.0
        condition_rhs = np.empty(num_conditions + 1)
        condition_rhs[:num_conditions] = self.prescribed_mole_fraction_rhs
        condition_rhs[num_conditions] = 1.0
        u, singular_values, vt = np.linalg.svd(condition_matrix)
        rank = int(np.sum(singular_values > max(condition_matrix.shape) * np.finfo(np.float64).eps * singular_values[0]))
        # Minimum-norm least-squares solution of the conditions; unique for determined components
        target_mole_fractions = vt[:rank].T @ ((u[:, :rank].T @ condition_rhs) / singular_values[:rank])
        # A component is determined iff no null space direction of the conditions can change it
        determined_components = ~np.any(np.abs(vt[rank:]) > 1e-10, axis=0)
        self.determined_component_indices = np.array(np.nonzero(determined_components)[0], dtype=np.int32)
        self.determined_component_mole_fractions = target_mole_fractions[np.nonzero(determined_components)[0]]
        undetermined_coefficients = np.array(self.prescribed_mole_fraction_coefficients)[:, ~determined_components]
        self.undetermined_condition_row_indices = np.array(np.nonzero(np.any(np.abs(undetermined_coefficients) > 1e-14, axis=1))[0], dtype=np.int32)

    def __getstate__(self):
        return (self.num_statevars, self.num_components, self.prescribed_system_amount,
                np.array(self.initial_chemical_potentials), np.array(self.prescribed_mole_fraction_coefficients),
                np.array(self.prescribed_mole_fraction_rhs), np.array(self.free_chemical_potential_indices),
                np.array(self.free_statevar_indices), np.array(self.fixed_chemical_potential_indices),
                np.array(self.fixed_statevar_indices), np.array(self.fixed_stable_compset_indices))
    def __setstate__(self, state):
        self.__init__(*state)

    cpdef bint check_convergence(self, SystemState state):
        # convergence criteria
        cdef double ALLOWED_DELTA_Y = 5e-09
        cdef double ALLOWED_DELTA_PHASE_AMT = 1e-8
        cdef double ALLOWED_DELTA_STATEVAR = 1e-5  # changes defined as percent change
        cdef double MASS_RESIDUAL_RTOL = 1e-6
        cdef double MASS_RESIDUAL_ATOL = 1e-11
        cdef int i, comp_idx, row_idx
        cdef double target, residual, scale
        cdef bint mass_residuals_converged = True
        cdef bint solution_is_feasible
        # Determined components are checked against their unique prescribed values
        for i in range(self.determined_component_indices.shape[0]):
            comp_idx = self.determined_component_indices[i]
            target = self.determined_component_mole_fractions[i]
            mass_residuals_converged = mass_residuals_converged and (
                abs(state.mole_fractions[comp_idx] - target) < MASS_RESIDUAL_RTOL * abs(target) + MASS_RESIDUAL_ATOL)
        # Prescribed rows involving undetermined components are checked as row
        # residuals, relative to the magnitudes of the terms in the linear combination
        for i in range(self.undetermined_condition_row_indices.shape[0]):
            row_idx = self.undetermined_condition_row_indices[i]
            residual = -self.prescribed_mole_fraction_rhs[row_idx]
            scale = 0.0
            for comp_idx in range(self.num_components):
                residual += self.prescribed_mole_fraction_coefficients[row_idx, comp_idx] * state.mole_fractions[comp_idx]
                scale += abs(self.prescribed_mole_fraction_coefficients[row_idx, comp_idx] * state.mole_fractions[comp_idx])
            mass_residuals_converged = mass_residuals_converged and (
                abs(residual) < MASS_RESIDUAL_RTOL * scale + MASS_RESIDUAL_ATOL)
        if self.debugging_output:
            # Recomputed with NumPy here so the converged path stays free of debugging work
            mole_fractions = np.asarray(state.mole_fractions)
            determined_indices = np.asarray(self.determined_component_indices)
            determined_targets = np.asarray(self.determined_component_mole_fractions)
            determined_residuals = np.abs(mole_fractions[determined_indices] - determined_targets)
            determined_passing = determined_residuals < MASS_RESIDUAL_RTOL * np.abs(determined_targets) + MASS_RESIDUAL_ATOL
            undetermined_indices = np.asarray(self.undetermined_condition_row_indices)
            undetermined_coefficients = np.asarray(self.prescribed_mole_fraction_coefficients)[undetermined_indices]
            undetermined_residuals = np.abs(undetermined_coefficients @ mole_fractions - np.asarray(self.prescribed_mole_fraction_rhs)[undetermined_indices])
            undetermined_scales = np.abs(undetermined_coefficients * mole_fractions).sum(axis=1)
            undetermined_passing = undetermined_residuals < MASS_RESIDUAL_RTOL * undetermined_scales + MASS_RESIDUAL_ATOL
            print(
                f"state.largest_phase_amt_change[0]  ={state.largest_phase_amt_change[0]} (passing={state.largest_phase_amt_change[0] < ALLOWED_DELTA_PHASE_AMT})\n" \
                f"state.largest_y_change[0]          ={state.largest_y_change[0]} (passing={state.largest_y_change[0] < ALLOWED_DELTA_Y})\n" \
                f"state.largest_statevar_change[0]   ={state.largest_statevar_change[0]} (passing={state.largest_statevar_change[0] < ALLOWED_DELTA_STATEVAR})\n" \
                f"determined component residuals     ={determined_residuals} (components={determined_indices}, passing={determined_passing})\n" \
                f"undetermined condition residuals   ={undetermined_residuals} (rows={undetermined_indices}, passing={undetermined_passing})"
                )

        solution_is_feasible = (
            (state.largest_phase_amt_change[0] < ALLOWED_DELTA_PHASE_AMT) and
            (state.largest_y_change[0] < ALLOWED_DELTA_Y) and
            (state.largest_statevar_change[0] < ALLOWED_DELTA_STATEVAR) and
            mass_residuals_converged
        )
        if solution_is_feasible and (state.iterations_since_last_phase_change >= 10):
            return True
        else:
            return False

    cpdef bint pre_solve_hook(self, SystemState state):
        return True

    cpdef bint post_solve_hook(self, SystemState state):
        return True

    cpdef bint run_loop(self, SystemState state, int max_iterations):
        cdef double step_size = 1.0
        cdef double target_step_size = 1.0
        cdef bint converged = False
        cdef bint phases_changed = False
        cdef size_t iteration
        for iteration in range(max_iterations):
            if self.debugging_output:
                print(f"---------------")
                print(f"iteration {iteration+1}")
            state.iteration = iteration
            if not self.pre_solve_hook(state):
                break
            eq_soln = solve_state(self, state)
            if not self.post_solve_hook(state):
                break
            if state.iterations_since_last_phase_change >= 5:
                phases_changed = remove_and_consolidate_phases(self, state)
            else:
                phases_changed = False
            converged = self.check_convergence(state)
            if converged:
                phases_changed = phases_changed or change_phases(self, state)
                if not phases_changed:
                    break
            state.increment_phase_metastability_counters()
            if phases_changed:
                state.iterations_since_last_phase_change = 0
            else:
                state.iterations_since_last_phase_change += 1
                # slowly ramp up step size at the beginning of solves to
                # prevent large changes from the starting point
                step_size_inital = target_step_size * (state.iteration + 1) / (20)
                step_size = min(target_step_size, step_size_inital)
                advance_state(self, state, eq_soln, step_size)
        if state.free_stable_compset_indices.shape[0] > self.max_num_free_stable_phases:
            # Gibbs phase rule violation in solution
            converged = False
        return converged

    cpdef SystemState get_new_state(self, list compsets):
        return SystemState(self, compsets)

cdef class CompsetState:
    cdef double[::1] x
    cdef double energy
    cdef double[::1] grad
    cdef double[:,::1] hess
    cdef double[:,::1] masses
    cdef double[:,::1] mass_jac
    cdef double[:,::1] phase_matrix
    cdef double[:,::1] full_e_matrix
    cdef double[::1] c_G
    cdef double[:, ::1] c_statevars
    cdef double[:, ::1] c_component
    cdef double[::1] delta_y
    cdef double moles_normalization
    cdef double[::1] internal_cons
    cdef double[::1] moles_normalization_grad
    cdef int[::1] fixed_phase_dof_indices
    cdef int[::1] ipiv
    cdef double[:, ::1] cons_jac_tmp
    cdef double[:, ::1] phase_local_jac_tmp
    cdef double[:, ::1] mass_hess_tmp

    def __init__(self, SystemSpecification spec, CompositionSet compset):
        self.x = np.zeros(spec.num_statevars + compset.phase_record.phase_dof)
        self.energy = 0
        self.grad = np.zeros(spec.num_statevars + compset.phase_record.phase_dof)
        self.hess = np.zeros((spec.num_statevars + compset.phase_record.phase_dof,
                             spec.num_statevars + compset.phase_record.phase_dof))
        self.masses = np.zeros((spec.num_components, 1))
        self.mass_jac = np.zeros((spec.num_components,
                                  spec.num_statevars + compset.phase_record.phase_dof))
        self.phase_matrix = np.zeros((compset.phase_record.phase_dof + compset.phase_record.num_internal_cons + compset.num_phase_local_conditions,
                                      compset.phase_record.phase_dof + compset.phase_record.num_internal_cons + compset.num_phase_local_conditions))
        self.full_e_matrix = np.zeros((compset.phase_record.phase_dof + compset.phase_record.num_internal_cons + compset.num_phase_local_conditions,
                                       compset.phase_record.phase_dof + compset.phase_record.num_internal_cons + compset.num_phase_local_conditions))
        self.c_G = np.zeros(compset.phase_record.phase_dof)
        self.c_statevars = np.zeros((compset.phase_record.phase_dof, spec.num_statevars))
        self.c_component = np.zeros((spec.num_components, compset.phase_record.phase_dof))
        self.moles_normalization = 0.0
        self.internal_cons = np.zeros(compset.phase_record.num_internal_cons)
        self.moles_normalization_grad = np.zeros(spec.num_statevars+compset.phase_record.phase_dof)
        self.fixed_phase_dof_indices = np.array([], dtype=np.int32)
        self.ipiv = np.empty(self.phase_matrix.shape[0], dtype=np.int32)
        self.delta_y = np.zeros(compset.phase_record.phase_dof)
        self.cons_jac_tmp = np.zeros((compset.phase_record.num_internal_cons, spec.num_statevars + compset.phase_record.phase_dof))
        self.phase_local_jac_tmp = np.zeros((compset.num_phase_local_conditions, spec.num_statevars + compset.phase_record.phase_dof))
        self.mass_hess_tmp = np.zeros((spec.num_statevars + compset.phase_record.phase_dof,
                                       spec.num_statevars + compset.phase_record.phase_dof))

    def __getstate__(self):
        return (np.array(self.x), self.energy, np.array(self.grad), np.array(self.hess),
                np.array(self.phase_matrix), np.array(self.full_e_matrix),
                np.array(self.masses), np.array(self.mass_jac), np.array(self.c_G), np.array(self.c_statevars),
                np.array(self.c_component), self.moles_normalization, np.array(self.internal_cons), np.array(self.moles_normalization_grad),
                np.array(self.fixed_phase_dof_indices, dtype=np.int32), np.array(self.ipiv, dtype=np.int32))
    def __setstate__(self, state):
        (self.x, self.energy, self.grad, self.hess, self.phase_matrix, self.full_e_matrix,
         self.masses, self.mass_jac, self.c_G, self.c_statevars,
         self.c_component, self.moles_normalization, self.internal_cons, self.moles_normalization_grad, self.fixed_phase_dof_indices,
         self.ipiv) = state


cdef class SystemState:
    def __init__(self, SystemSpecification spec, list compsets):
        cdef CompositionSet compset
        cdef int idx, comp_idx
        self.compsets = compsets
        cdef double phase_comp_sum
        for compset in compsets:
            compset.fixed = False
        for idx in spec.fixed_stable_compset_indices:
            compset = compsets[idx]
            compset.fixed = True
        self.cs_states = [CompsetState(spec, compset) for compset in compsets]
        self.dof = [np.array(compset.dof) for compset in compsets]
        self.iteration = 0
        self.iterations_since_last_phase_change = 0
        self.metastable_phase_iterations = np.zeros(len(compsets), dtype=np.int32)
        self.times_compset_removed = np.zeros(len(compsets), dtype=np.int32)
        # Phase fractions need to be converted to moles of formula
        self.phase_amt = np.array([compset.NP for compset in compsets])
        self.chemical_potentials = np.zeros(spec.num_components)
        self.previous_chemical_potentials = np.zeros(spec.num_components)
        self.largest_chemical_potential_difference = -np.inf
        self.delta_ms = np.zeros((len(compsets), spec.num_components))
        self.delta_statevars = np.zeros(spec.num_statevars)
        self.phase_compositions = np.zeros((len(compsets), spec.num_components))
        self.free_stable_compset_indices = np.array(np.nonzero([((compset.fixed==False) and (compset.NP>0))
                                                                for compset in compsets])[0], dtype=np.int32)
        self.largest_statevar_change[0] = 0
        self.largest_phase_amt_change[0] = 0
        self.largest_y_change[0] = 0
        self.system_amount = 0
        self.mole_fractions = np.zeros(spec.num_components)
        self._driving_forces = np.zeros(len(compsets))
        self._phase_energies_per_mole_atoms = np.zeros((len(compsets), 1))
        self._phase_amounts_per_mole_atoms = np.zeros((len(compsets), spec.num_components, 1))

        cdef double[:, ::1] masses_tmp = np.zeros((spec.num_components, 1))
        for idx in range(self.phase_amt.shape[0]):
            compset = self.compsets[idx]
            x = self.dof[idx]
            phase_comp_sum = 0.0
            for comp_idx in range(spec.num_components):
                compset.phase_record.formulamole_obj(masses_tmp[comp_idx, :], x, comp_idx)
                self.phase_compositions[idx, comp_idx] = masses_tmp[comp_idx, 0]
                phase_comp_sum += self.phase_compositions[idx, comp_idx]
                masses_tmp[:,:] = 0
            # Convert phase fractions to formula units
            self.phase_amt[idx] /= phase_comp_sum

    def __getstate__(self):
        return (self.compsets, self.cs_states, self.dof, self.iteration, self.iterations_since_last_phase_change,
                self.metastable_phase_iterations, self.times_compset_removed,
                np.array(self.phase_amt), np.array(self.chemical_potentials), np.array(self.previous_chemical_potentials),
                np.array(self.delta_ms), np.array(self.phase_compositions), self.largest_chemical_potential_difference,
                self.largest_statevar_change[0], self.largest_phase_amt_change[0], self.largest_y_change[0],
                np.array(self.free_stable_compset_indices), self.system_amount, np.array(self.mole_fractions))
    def __setstate__(self, state):
        (self.compsets, self.cs_states, self.dof, self.iteration, self.iterations_since_last_phase_change,
         self.metastable_phase_iterations, self.times_compset_removed,
         self.phase_amt, self.chemical_potentials, self.previous_chemical_potentials,
         self.delta_ms, self.phase_compositions, self.largest_chemical_potential_difference, self.largest_statevar_change[0],
         self.largest_phase_amt_change[0], self.largest_y_change[0], self.free_stable_compset_indices, self.system_amount, self.mole_fractions) = state

    @cython.boundscheck(False)
    cpdef void recompute(self, SystemSpecification spec):
        cdef int num_components = spec.num_components
        cdef CompositionSet compset
        cdef CompsetState csst
        cdef double[::1] x
        cdef int idx, comp_idx, cons_idx, i, j, stable_idx, fixed_idx, num_phase_dof
        cdef double mu_c_sum
        cdef double phase_comp_sum
        self.mole_fractions[:] = 0
        self.delta_ms[:, :] = 0
        self.system_amount = 0
        # Compute normalized global quantities
        for idx in range(len(self.compsets)):
            x = self.dof[idx]
            compset = self.compsets[idx]
            csst = self.cs_states[idx]
            csst.masses[:,:] = 0
            for comp_idx in range(num_components):
                compset.phase_record.formulamole_obj(csst.masses[comp_idx, :], x, comp_idx)
                if self.phase_amt[idx] > 0:
                    self.mole_fractions[comp_idx] += self.phase_amt[idx] * csst.masses[comp_idx, 0]
                    self.system_amount += self.phase_amt[idx] * csst.masses[comp_idx, 0]
                self.phase_compositions[idx, comp_idx] = csst.masses[comp_idx, 0]
        for comp_idx in range(self.mole_fractions.shape[0]):
            self.mole_fractions[comp_idx] /= self.system_amount

        for idx in range(len(self.compsets)):
            compset = self.compsets[idx]
            csst = self.cs_states[idx]
            # TODO: Use better dof storage
            # Calculate key phase quantities starting here
            x = self.dof[idx]
            phase_comp_sum = 0.0
            for comp_idx in range(num_components):
                phase_comp_sum += self.phase_compositions[idx, comp_idx]
            compset.update(x[spec.num_statevars:], self.phase_amt[idx] * phase_comp_sum, x[:spec.num_statevars])
            csst.energy = 0
            csst.mass_jac[:,:] = 0
            # Compute phase matrix (LHS of Eq. 41, Sundman 2015)
            csst.phase_matrix[:,:] = 0
            csst.internal_cons[:] = 0
            csst.hess[:,:] = 0
            csst.grad[:] = 0

            compset.phase_record.formulaobj(<double[:1]>&csst.energy, x)
            for comp_idx in range(num_components):
                compset.phase_record.formulamole_grad(csst.mass_jac[comp_idx, :], x, comp_idx)
            compset.phase_record.formulahess(csst.hess, x)
            compset.phase_record.formulagrad(csst.grad, x)
            compset.phase_record.internal_cons_func(csst.internal_cons, x)

            compute_phase_matrix(csst.phase_matrix, csst.hess, csst.cons_jac_tmp, csst.phase_local_jac_tmp, csst.mass_hess_tmp, compset, spec.num_statevars, self.chemical_potentials, x)
            # Copy the phase matrix into the e matrix and invert the e matrix
            for i in range(csst.full_e_matrix.shape[0]):
                for j in range(csst.full_e_matrix.shape[1]):
                    csst.full_e_matrix[i,j] = csst.phase_matrix[i,j]
            invert_matrix(&csst.full_e_matrix[0,0], csst.full_e_matrix.shape[0], &csst.ipiv[0])

            num_phase_dof = compset.phase_record.phase_dof
            csst.c_G[:] = 0
            csst.c_statevars[:,:] = 0
            csst.c_component[:,:] = 0
            csst.moles_normalization = 0
            csst.moles_normalization_grad[:] = 0
            for i in range(num_phase_dof):
                for j in range(num_phase_dof):
                    csst.c_G[i] -= csst.full_e_matrix[i, j] * csst.grad[spec.num_statevars+j]
            for i in range(num_phase_dof):
                for j in range(num_phase_dof):
                    for statevar_idx in range(spec.num_statevars):
                        csst.c_statevars[i, statevar_idx] -= csst.full_e_matrix[i, j] * csst.hess[spec.num_statevars + j, statevar_idx]
            for comp_idx in range(num_components):
                for i in range(num_phase_dof):
                    for j in range(num_phase_dof):
                        csst.c_component[comp_idx, i] += csst.mass_jac[comp_idx, spec.num_statevars + j] * csst.full_e_matrix[i, j]
            for comp_idx in range(num_components):
                for i in range(num_phase_dof):
                    mu_c_sum = 0
                    for j in range(self.chemical_potentials.shape[0]):
                        mu_c_sum += csst.c_component[j, i] * self.chemical_potentials[j]
                    self.delta_ms[idx, comp_idx] += csst.mass_jac[comp_idx, spec.num_statevars + i] * (mu_c_sum + csst.c_G[i])
            for comp_idx in range(num_components):
                csst.moles_normalization += csst.masses[comp_idx, 0]
                for i in range(num_phase_dof+spec.num_statevars):
                    csst.moles_normalization_grad[i] += csst.mass_jac[comp_idx, i]

    cdef double[::1] driving_forces(self):
        cdef int idx, comp_idx
        cdef CompositionSet compset
        cdef double[::1] x
        cdef int num_components = self.chemical_potentials.shape[0]
        # This needs to be done per mole of atoms, not per formula unit, since we compare phases to each other
        self._driving_forces[:] = 0
        for idx in range(len(self.compsets)):
            compset = self.compsets[idx]
            x = self.dof[idx]
            for comp_idx in range(num_components):
                compset.phase_record.mass_obj(self._phase_amounts_per_mole_atoms[idx, comp_idx, :], x, comp_idx)
                self._driving_forces[idx] += self.chemical_potentials[comp_idx] * self._phase_amounts_per_mole_atoms[idx, comp_idx, 0]
            compset.phase_record.obj(self._phase_energies_per_mole_atoms[idx, :], x)
            self._driving_forces[idx] -= self._phase_energies_per_mole_atoms[idx, 0]
        return self._driving_forces

    cdef void increment_phase_metastability_counters(self):
        cdef int idx
        for idx in range(len(self.compsets)):
            if idx in self.free_stable_compset_indices or self.compsets[idx].fixed:
                self.metastable_phase_iterations[idx] = 0
            else:
                self.metastable_phase_iterations[idx] += 1

cpdef construct_equilibrium_system(SystemSpecification spec, SystemState state, int num_reserved_rows) except *:
    cdef double[::1,:] equilibrium_matrix  # Fortran ordering required by call into lapack
    cdef double[::1] equilibrium_soln
    cdef int num_stable_phases, num_fixed_phases, num_fixed_mole_fraction_conditions, num_free_variables

    num_stable_phases = state.free_stable_compset_indices.shape[0]
    num_fixed_phases = spec.fixed_stable_compset_indices.shape[0]
    num_fixed_mole_fraction_conditions = spec.prescribed_mole_fraction_rhs.shape[0]
    num_free_variables = spec.free_chemical_potential_indices.shape[0] + num_stable_phases + \
                         spec.free_statevar_indices.shape[0]

    equilibrium_matrix = np.zeros((num_stable_phases + num_fixed_phases + num_fixed_mole_fraction_conditions + num_reserved_rows + 1,
                                   num_free_variables), order='F')
    equilibrium_rhs = np.zeros(equilibrium_matrix.shape[0])
    if (equilibrium_matrix.shape[0] != equilibrium_matrix.shape[1]):
        raise ValueError('Conditions do not obey Gibbs Phase Rule')
    fill_equilibrium_system(equilibrium_matrix, equilibrium_rhs, spec, state)
    return np.asarray(equilibrium_matrix), np.asarray(equilibrium_rhs)

cpdef state_variable_differential(SystemSpecification spec, SystemState state, int target_statevar_index):
    # Sundman et al 2015, Eq. 74
    cdef double[::1,:] equilibrium_matrix  # Fortran ordering required by call into lapack
    cdef double[::1] equilibrium_soln, delta_chemical_potentials, delta_statevars, delta_phase_amounts
    cdef int[::1] orig_fixed_statevar_indices, orig_free_statevar_indices
    cdef int chempot_idx, statevar_idx, cs_idx, i

    orig_fixed_statevar_indices = np.array(spec.fixed_statevar_indices)
    orig_free_statevar_indices = np.array(spec.free_statevar_indices)
    delta_chemical_potentials = np.zeros(spec.num_components)
    delta_statevars = np.zeros(spec.num_statevars)
    delta_phase_amounts = np.zeros(len(state.compsets))
    spec.fixed_statevar_indices = np.setdiff1d(spec.fixed_statevar_indices, np.array(target_statevar_index))
    spec.free_statevar_indices = np.append(spec.free_statevar_indices, target_statevar_index).astype(np.int32)

    try:
        equilibrium_matrix, equilibrium_soln = construct_equilibrium_system(spec, state, 1)
        equilibrium_soln[:] = 0
        # target_statevar_index is the last column of the matrix, by construction
        equilibrium_matrix[-1, -1] = 1
        equilibrium_soln[-1] = 1
        lstsq_check_infeasible(equilibrium_matrix, equilibrium_soln, equilibrium_soln)
        for i in range(spec.free_chemical_potential_indices.shape[0]):
            chempot_idx = spec.free_chemical_potential_indices[i]
            delta_chemical_potentials[chempot_idx] = equilibrium_soln[i]
        for i in range(state.free_stable_compset_indices.shape[0]):
            cs_idx = state.free_stable_compset_indices[i]
            delta_phase_amounts[cs_idx] = equilibrium_soln[spec.free_chemical_potential_indices.shape[0] + i]
        for i in range(spec.free_statevar_indices.shape[0]):
            statevar_idx = spec.free_statevar_indices[i]
            delta_statevars[statevar_idx] = equilibrium_soln[spec.free_chemical_potential_indices.shape[0] +
                                                             state.free_stable_compset_indices.shape[0] + i]
        return np.asarray(delta_chemical_potentials), np.asarray(delta_statevars), np.asarray(delta_phase_amounts)
    finally:
        spec.fixed_statevar_indices = orig_fixed_statevar_indices
        spec.free_statevar_indices = orig_free_statevar_indices

cpdef state_variable_second_differential_TT(SystemSpecification spec, SystemState state, int target_statevar_index):
    # Second-order Jansson: d²(equilibrium state)/d(a)², same-denominator state variable (T,T or P,P).
    # G_yTT third derivatives approximated by finite-differencing the phase Hessian.
    # Validates against NP, MU, Y; HM.T.T not yet covered.

    cdef double[::1,:] equilibrium_matrix
    cdef double[::1] equilibrium_soln
    cdef double[::1] delta_chemical_potentials
    cdef double[::1] delta_statevars
    cdef double[::1] delta_phase_amounts
    cdef double[::1] delta2_chemical_potentials
    cdef double[::1] delta2_statevars
    cdef double[::1] delta2_phase_amounts

    cdef int[::1] orig_fixed_statevar_indices
    cdef int[::1] orig_free_statevar_indices

    cdef list delta_sitefracs
    cdef list delta2_sitefracs
    cdef list known_delta2_sitefracs

    cdef int i, j, k
    cdef int idx
    cdef int cs_idx
    cdef int row_idx
    cdef int row_offset
    cdef int chempot_idx
    cdef int statevar_idx
    cdef int comp_idx
    cdef int fixed_idx
    cdef int fixed_molefrac_cond_idx

    cdef int num_statevars = spec.num_statevars
    cdef int num_components = spec.num_components
    cdef int num_stable_phases = state.free_stable_compset_indices.shape[0]
    cdef int num_fixed_phases = spec.fixed_stable_compset_indices.shape[0]
    cdef int num_fixed_mole_fraction_conditions = spec.prescribed_mole_fraction_rhs.shape[0]

    cdef double rhs_val
    cdef double direct_G_aa
    cdef double cross_term
    cdef double mu_mass_term
    cdef double eps
    cdef double current_a
    cdef double K_prime
    cdef double K_second_known
    cdef double Z_prime
    cdef double Z_second_known
    cdef double phase_K_prime
    cdef double phase_K_second_known
    cdef double phase_Z_prime
    cdef double phase_Z_second_known
    cdef double prefactor
    cdef double x_target
    cdef double current_system_amount

    cdef CompsetState csst
    cdef CompositionSet compset

    # ------------------------------------------------------------------
    # 1. First-order Jansson deltas: dmu/da, dstatevars/da, dNP/da.
    #
    #    We inline state_variable_differential here so we can reuse the
    #    equilibrium matrix for the second-order solve (section 4 below)
    #    without rebuilding it a second time.
    # ------------------------------------------------------------------
    orig_fixed_statevar_indices = np.array(spec.fixed_statevar_indices)
    orig_free_statevar_indices = np.array(spec.free_statevar_indices)

    spec.fixed_statevar_indices = np.setdiff1d(
        spec.fixed_statevar_indices, np.array(target_statevar_index)
    )
    spec.free_statevar_indices = np.append(
        spec.free_statevar_indices, target_statevar_index
    ).astype(np.int32)

    delta_chemical_potentials = np.zeros(spec.num_components)
    delta_statevars = np.zeros(spec.num_statevars)
    delta_phase_amounts = np.zeros(len(state.compsets))

    try:
        # Build equilibrium matrix ONCE; reuse for both first- and second-order solves.
        equilibrium_matrix, equilibrium_soln = construct_equilibrium_system(spec, state, 1)
        # Save a C-contiguous copy before lstsq_check_infeasible destroys the original.
        equilibrium_matrix_saved = np.array(equilibrium_matrix, order='C')

        equilibrium_soln[:] = 0
        equilibrium_matrix[-1, -1] = 1
        equilibrium_soln[-1] = 1
        lstsq_check_infeasible(equilibrium_matrix, equilibrium_soln, equilibrium_soln)

        for i in range(spec.free_chemical_potential_indices.shape[0]):
            chempot_idx = spec.free_chemical_potential_indices[i]
            delta_chemical_potentials[chempot_idx] = equilibrium_soln[i]
        for i in range(state.free_stable_compset_indices.shape[0]):
            cs_idx = state.free_stable_compset_indices[i]
            delta_phase_amounts[cs_idx] = equilibrium_soln[spec.free_chemical_potential_indices.shape[0] + i]
        for i in range(spec.free_statevar_indices.shape[0]):
            statevar_idx = spec.free_statevar_indices[i]
            delta_statevars[statevar_idx] = equilibrium_soln[
                spec.free_chemical_potential_indices.shape[0]
                + state.free_stable_compset_indices.shape[0]
                + i
            ]

        delta_sitefracs = []
        for idx in range(len(state.compsets)):
            csst = state.cs_states[idx]
            delta_sitefracs.append(
                site_fraction_differential(csst, delta_chemical_potentials, delta_statevars)
            )

        # ------------------------------------------------------------------
        # 2. Allocate second-order outputs
        # ------------------------------------------------------------------
        delta2_chemical_potentials = np.zeros(spec.num_components)
        delta2_statevars = np.zeros(spec.num_statevars)
        delta2_phase_amounts = np.zeros(len(state.compsets))

        known_delta2_sitefracs = []
        delta2_sitefracs = []

        for idx in range(len(state.compsets)):
            csst = state.cs_states[idx]
            known_delta2_sitefracs.append(np.zeros(csst.delta_y.shape[0]))
            delta2_sitefracs.append(np.zeros(csst.delta_y.shape[0]))

        # ------------------------------------------------------------------
        # 3. Approximate known part of d²Y/da².
        #
        #    We differentiate the first-order local-equilibrium equation:
        #
        #        A y' + H_y,a - M_y^T mu' = 0
        #
        #    where:
        #        A      = phase_matrix
        #        y'     = first-order site-fraction derivative
        #        H_y,a  = mixed Hessian term with the target state variable
        #        M_y    = mass Jacobian wrt site fractions
        #
        #    The known second-order RHS is:
        #
        #        A' y' + d(H_y,a)/da - d(M_y^T)/da mu'
        #
        #    Then:
        #
        #        y''_known = -E * known_vec
        #
        #    The unknown chemical-potential part is added after solving:
        #
        #        y'' = y''_known + C_component * mu'' + C_statevars * statevar''
        # ------------------------------------------------------------------
        eps = 1e-3
        current_a = state.dof[0][target_statevar_index]

        if abs(current_a) > 1.0:
            eps = 1e-6 * abs(current_a)

        for idx in range(len(state.compsets)):
            csst = state.cs_states[idx]
            compset = state.compsets[idx]
            num_phase_dof = csst.delta_y.shape[0]
    
            x0 = np.array(state.dof[idx], dtype=np.float64)
            x_plus = np.array(x0, dtype=np.float64)
            x_minus = np.array(x0, dtype=np.float64)
    
            # Move along the first-order equilibrium path.
            for i in range(num_statevars):
                x_plus[i] += eps * delta_statevars[i]
                x_minus[i] -= eps * delta_statevars[i]
    
            for i in range(num_phase_dof):
                x_plus[num_statevars + i] += eps * delta_sitefracs[idx][i]
                x_minus[num_statevars + i] -= eps * delta_sitefracs[idx][i]
    
            mu_plus = np.array(state.chemical_potentials, dtype=np.float64)
            mu_minus = np.array(state.chemical_potentials, dtype=np.float64)
    
            for comp_idx in range(num_components):
                mu_plus[comp_idx] += eps * delta_chemical_potentials[comp_idx]
                mu_minus[comp_idx] -= eps * delta_chemical_potentials[comp_idx]
    
            hess_plus = np.zeros(
                (csst.hess.shape[0], csst.hess.shape[1]),
                dtype=np.float64,
            )
            hess_minus = np.zeros(
                (csst.hess.shape[0], csst.hess.shape[1]),
                dtype=np.float64,
            )
    
            mass_jac_plus = np.zeros(
                (csst.mass_jac.shape[0], csst.mass_jac.shape[1]),
                dtype=np.float64,
            )
            mass_jac_minus = np.zeros(
                (csst.mass_jac.shape[0], csst.mass_jac.shape[1]),
                dtype=np.float64,
            )
    
            phase_matrix_plus = np.zeros(
                (csst.phase_matrix.shape[0], csst.phase_matrix.shape[1]),
                dtype=np.float64,
            )
            phase_matrix_minus = np.zeros(
                (csst.phase_matrix.shape[0], csst.phase_matrix.shape[1]),
                dtype=np.float64,
            )
    
            cons_jac_plus = np.zeros(
                (csst.cons_jac_tmp.shape[0], csst.cons_jac_tmp.shape[1]),
                dtype=np.float64,
            )
            cons_jac_minus = np.zeros(
                (csst.cons_jac_tmp.shape[0], csst.cons_jac_tmp.shape[1]),
                dtype=np.float64,
            )
    
            phase_local_jac_plus = np.zeros(
                (csst.phase_local_jac_tmp.shape[0], csst.phase_local_jac_tmp.shape[1]),
                dtype=np.float64,
            )
            phase_local_jac_minus = np.zeros(
                (csst.phase_local_jac_tmp.shape[0], csst.phase_local_jac_tmp.shape[1]),
                dtype=np.float64,
            )
    
            mass_hess_plus = np.zeros(
                (csst.mass_hess_tmp.shape[0], csst.mass_hess_tmp.shape[1]),
                dtype=np.float64,
            )
            mass_hess_minus = np.zeros(
                (csst.mass_hess_tmp.shape[0], csst.mass_hess_tmp.shape[1]),
                dtype=np.float64,
            )
    
            compset.phase_record.formulahess(hess_plus, x_plus)
            compset.phase_record.formulahess(hess_minus, x_minus)
    
            for comp_idx in range(num_components):
                compset.phase_record.formulamole_grad(
                    mass_jac_plus[comp_idx, :],
                    x_plus,
                    comp_idx,
                )
                compset.phase_record.formulamole_grad(
                    mass_jac_minus[comp_idx, :],
                    x_minus,
                    comp_idx,
                )
    
            compute_phase_matrix(
                phase_matrix_plus,
                hess_plus,
                cons_jac_plus,
                phase_local_jac_plus,
                mass_hess_plus,
                compset,
                num_statevars,
                mu_plus,
                x_plus,
            )
    
            compute_phase_matrix(
                phase_matrix_minus,
                hess_minus,
                cons_jac_minus,
                phase_local_jac_minus,
                mass_hess_minus,
                compset,
                num_statevars,
                mu_minus,
                x_minus,
            )
    
            # ------------------------------------------------------------------
            # Analytical d_hess_y_a via compiled third-order tensor.
            #
            # The quantity d_hess_y_a = ∂G_{y_i, a}/∂s is the directional
            # derivative of the Hessian entry (y_i, a) along the first-order
            # equilibrium tangent.  Using the third-order tensor G_{ijk}:
            #
            #     d_hess_y_a = Σ_k G_{y_i, a, k} * (dx_k/ds)
            #
            # where (dx_k/ds) = delta_statevars[k]  for k < num_statevars
            #                  = delta_sitefracs[idx][k - num_statevars]  otherwise.
            #
            # FD is retained for d_mass_jac_y and d_phase_matrix_y because
            # their analytical equivalents (formulamole_hess, KKT second
            # derivatives) are not yet exposed by PhaseRecord.
            # ------------------------------------------------------------------
            _total_dof = num_statevars + num_phase_dof
            _third_tensor = np.zeros((_total_dof, _total_dof, _total_dof),
                                     dtype=np.float64)
            compset.phase_record.formulathird(_third_tensor, x0)

            # Equilibrium DOF tangent vector
            _delta_dof = np.zeros(_total_dof, dtype=np.float64)
            for _k in range(num_statevars):
                _delta_dof[_k] = delta_statevars[_k]
            for _k in range(num_phase_dof):
                _delta_dof[num_statevars + _k] = delta_sitefracs[idx][_k]

            # Contract to obtain analytical d_hess_y_a for each y_i
            _d_hess_ya_analytical = np.zeros(num_phase_dof, dtype=np.float64)
            for i in range(num_phase_dof):
                for _k in range(_total_dof):
                    _d_hess_ya_analytical[i] += (
                        _third_tensor[num_statevars + i, target_statevar_index, _k]
                        * _delta_dof[_k]
                    )

            known_vec = np.zeros(num_phase_dof, dtype=np.float64)

            for i in range(num_phase_dof):
                # Term 1: analytical via formulathird (replaces FD of hess_plus/minus)
                known_vec[i] += _d_hess_ya_analytical[i]

                # Term 2: d(mass_jac)/ds — FD retained (formulamole_hess unavailable)
                for comp_idx in range(num_components):
                    d_mass_jac_y = (
                        mass_jac_plus[comp_idx, num_statevars + i]
                        - mass_jac_minus[comp_idx, num_statevars + i]
                    ) / (2.0 * eps)

                    known_vec[i] -= (
                        d_mass_jac_y
                        * delta_chemical_potentials[comp_idx]
                    )

                # Term 3: d(phase_matrix)/ds — FD retained (KKT second derivatives unavailable)
                for j in range(num_phase_dof):
                    d_phase_matrix_y = (
                        phase_matrix_plus[i, j]
                        - phase_matrix_minus[i, j]
                    ) / (2.0 * eps)

                    known_vec[i] += (
                        d_phase_matrix_y
                        * delta_sitefracs[idx][j]
                    )
    
            for i in range(num_phase_dof):
                known_delta2_sitefracs[idx][i] = 0.0
                for j in range(num_phase_dof):
                    known_delta2_sitefracs[idx][i] -= (
                        csst.full_e_matrix[i, j]
                        * known_vec[j]
                    )

        # ------------------------------------------------------------------
        # 4. Reuse the saved equilibrium matrix for the second-order solve.
        #
        #    The statevar is already free (moved in section 1).  We restore
        #    the matrix from equilibrium_matrix_saved because lstsq_check_infeasible
        #    overwrote equilibrium_matrix in place during the first-order solve.
        # ------------------------------------------------------------------
        equilibrium_matrix = np.asfortranarray(equilibrium_matrix_saved)
        equilibrium_soln = np.zeros(equilibrium_matrix.shape[0])

        # --------------------------------------------------------------
        # 5. Stable phase equilibrium rows.
        #
        #    RHS = G_aa + sum_i (G_ai - sum_A mu'_A M_Ai) y'_i
        #
        #    This is the Eq. 8.5-style phase-equilibrium RHS.
        # --------------------------------------------------------------
        for i in range(state.free_stable_compset_indices.shape[0]):
            idx = state.free_stable_compset_indices[i]
            csst = state.cs_states[idx]

            rhs_val = csst.hess[target_statevar_index, target_statevar_index]

            for j in range(csst.delta_y.shape[0]):
                cross_term = csst.hess[target_statevar_index, num_statevars + j]

                mu_mass_term = 0.0
                for comp_idx in range(num_components):
                    mu_mass_term += (
                        delta_chemical_potentials[comp_idx]
                        * csst.mass_jac[comp_idx, num_statevars + j]
                    )

                rhs_val += (cross_term - mu_mass_term) * delta_sitefracs[idx][j]

            equilibrium_soln[i] = rhs_val

        # Fixed-stable phase rows, if any
        row_offset = num_stable_phases
        for fixed_idx in range(spec.fixed_stable_compset_indices.shape[0]):
            idx = spec.fixed_stable_compset_indices[fixed_idx]
            csst = state.cs_states[idx]

            rhs_val = csst.hess[target_statevar_index, target_statevar_index]

            for j in range(csst.delta_y.shape[0]):
                cross_term = csst.hess[target_statevar_index, num_statevars + j]

                mu_mass_term = 0.0
                for comp_idx in range(num_components):
                    mu_mass_term += (
                        delta_chemical_potentials[comp_idx]
                        * csst.mass_jac[comp_idx, num_statevars + j]
                    )

                rhs_val += (cross_term - mu_mass_term) * delta_sitefracs[idx][j]

            equilibrium_soln[row_offset + fixed_idx] = rhs_val

        # --------------------------------------------------------------
        # 6. Mole-fraction condition rows.
        #
        #    First implementation: include known second site-fraction
        #    curvature and first-derivative product terms.
        # --------------------------------------------------------------
        row_offset = num_stable_phases + num_fixed_phases
        current_system_amount = state.system_amount

        for fixed_molefrac_cond_idx in range(num_fixed_mole_fraction_conditions):
            rhs_val = 0.0

            for comp_idx in range(num_components):
                prefactor = spec.prescribed_mole_fraction_coefficients[
                    fixed_molefrac_cond_idx,
                    comp_idx
                ]

                if prefactor == 0.0:
                    continue

                x_target = state.mole_fractions[comp_idx]

                K_prime = 0.0
                K_second_known = 0.0
                Z_prime = 0.0
                Z_second_known = 0.0

                for idx in range(len(state.compsets)):
                    csst = state.cs_states[idx]

                    phase_K_prime = 0.0
                    phase_K_second_known = 0.0
                    phase_Z_prime = 0.0
                    phase_Z_second_known = 0.0

                    for k in range(num_components):
                        for j in range(csst.delta_y.shape[0]):
                            phase_K_prime += (
                                csst.mass_jac[k, num_statevars + j]
                                * delta_sitefracs[idx][j]
                            )
                            phase_K_second_known += (
                                csst.mass_jac[k, num_statevars + j]
                                * known_delta2_sitefracs[idx][j]
                            )

                    for j in range(csst.delta_y.shape[0]):
                        phase_Z_prime += (
                            csst.mass_jac[comp_idx, num_statevars + j]
                            * delta_sitefracs[idx][j]
                        )
                        phase_Z_second_known += (
                            csst.mass_jac[comp_idx, num_statevars + j]
                            * known_delta2_sitefracs[idx][j]
                        )

                    K_prime += (
                        delta_phase_amounts[idx] * csst.moles_normalization
                        + state.phase_amt[idx] * phase_K_prime
                    )

                    K_second_known += (
                        2.0 * delta_phase_amounts[idx] * phase_K_prime
                        + state.phase_amt[idx] * phase_K_second_known
                    )

                    Z_prime += (
                        delta_phase_amounts[idx] * csst.masses[comp_idx, 0]
                        + state.phase_amt[idx] * phase_Z_prime
                    )

                    Z_second_known += (
                        2.0 * delta_phase_amounts[idx] * phase_Z_prime
                        + state.phase_amt[idx] * phase_Z_second_known
                    )

                rhs_val += -prefactor * (
                    (Z_second_known - x_target * K_second_known)
                    / current_system_amount
                )

            equilibrium_soln[row_offset + fixed_molefrac_cond_idx] = rhs_val

        # --------------------------------------------------------------
        # 7. System amount row.
        #
        #    Total amount is fixed, so the known curvature terms go to RHS.
        # --------------------------------------------------------------
        row_idx = row_offset + num_fixed_mole_fraction_conditions
        rhs_val = 0.0

        for idx in range(len(state.compsets)):
            csst = state.cs_states[idx]

            phase_K_prime = 0.0
            phase_K_second_known = 0.0

            for comp_idx in range(num_components):
                for j in range(csst.delta_y.shape[0]):
                    phase_K_prime += (
                        csst.mass_jac[comp_idx, num_statevars + j]
                        * delta_sitefracs[idx][j]
                    )
                    phase_K_second_known += (
                        csst.mass_jac[comp_idx, num_statevars + j]
                        * known_delta2_sitefracs[idx][j]
                    )

            rhs_val -= (
                2.0 * delta_phase_amounts[idx] * phase_K_prime
                + state.phase_amt[idx] * phase_K_second_known
            )

        equilibrium_soln[row_idx] = rhs_val

        # --------------------------------------------------------------
        # 8. Reserved final row:
        #
        #    d²a/da² = 0
        #
        #    The target state variable is the last free state-variable
        #    column because we appended it above.
        # --------------------------------------------------------------
        equilibrium_matrix[-1, -1] = 1.0
        equilibrium_soln[-1] = 0.0

        lstsq_check_infeasible(equilibrium_matrix, equilibrium_soln, equilibrium_soln)

        # --------------------------------------------------------------
        # 9. Unpack solution
        # --------------------------------------------------------------
        for i in range(spec.free_chemical_potential_indices.shape[0]):
            chempot_idx = spec.free_chemical_potential_indices[i]
            delta2_chemical_potentials[chempot_idx] = equilibrium_soln[i]

        for i in range(state.free_stable_compset_indices.shape[0]):
            cs_idx = state.free_stable_compset_indices[i]
            delta2_phase_amounts[cs_idx] = equilibrium_soln[
                spec.free_chemical_potential_indices.shape[0] + i
            ]

        for i in range(spec.free_statevar_indices.shape[0]):
            statevar_idx = spec.free_statevar_indices[i]
            delta2_statevars[statevar_idx] = equilibrium_soln[
                spec.free_chemical_potential_indices.shape[0]
                + state.free_stable_compset_indices.shape[0]
                + i
            ]

        # --------------------------------------------------------------
        # 10. Complete d²Y/da²:
        #
        #     y'' = y''_known + C_component * mu'' + C_statevars * statevar''
        #
        #     For d²T/dT², the solved target statevar'' should be zero,
        #     but this keeps the expression general.
        # --------------------------------------------------------------
        for idx in range(len(state.compsets)):
            csst = state.cs_states[idx]

            for i in range(csst.delta_y.shape[0]):
                delta2_sitefracs[idx][i] = known_delta2_sitefracs[idx][i]

                for statevar_idx in range(delta2_statevars.shape[0]):
                    delta2_sitefracs[idx][i] += (
                        csst.c_statevars[i, statevar_idx]
                        * delta2_statevars[statevar_idx]
                    )

                for chempot_idx in range(delta2_chemical_potentials.shape[0]):
                    delta2_sitefracs[idx][i] += (
                        csst.c_component[chempot_idx, i]
                        * delta2_chemical_potentials[chempot_idx]
                    )

        return (
            np.asarray(delta2_chemical_potentials),
            np.asarray(delta2_statevars),
            np.asarray(delta2_phase_amounts),
            delta2_sitefracs,
        )

    finally:
        spec.fixed_statevar_indices = orig_fixed_statevar_indices
        spec.free_statevar_indices = orig_free_statevar_indices

cpdef fixed_component_second_differential(SystemSpecification spec, SystemState state,
                                           int j_global, int k_global):
    """d²μ/dx_j dx_k at constrained single-phase equilibrium — analytical second-order Jansson.

    Extends fixed_component_differential to the composition-composition mixed second derivative.
    Unlike state_variable_second_differential_TT, composition does not appear as a phase DOF.
    The site-fraction curvature (known part) is computed from the formulathird contraction alone:
      Σ_{b,c} G'''[sv+i, sv+b, sv+c] × δ¹Y_j[b] × δ¹Y_k[c]
    No additional Lagrange-multiplier correction is needed: for constant-stoichiometry CEF phases
    (the typical case), G'''_contraction[k] - G'''_contraction[dep] = G'''_composition exactly,
    so the composition-constraint RHS evaluates to G'''/G″ without any adjustment.
    The phase-equilibrium row RHS is -G″ (second-order Gibbs-Duhem source), not zero.
    The formulamole_hess term (second derivative of mole model w.r.t. site fractions) is omitted;
    it is identically zero for single-sublattice models and negligible for most CEF phases.

    Args:
        spec: SystemSpecification (single-phase, composition-fixed).
        state: Converged SystemState at the equilibrium composition.
        j_global: Global component index for the first composition direction.
        k_global: Global component index for the second composition direction.

    Returns:
        (delta2_chemical_potentials, delta2_statevars, delta2_phase_amounts) — same layout
        as fixed_component_differential but representing d²/dx_j dx_k.
    """
    cdef int i, j, b, c, idx, cs_idx, comp_idx
    cdef int chempot_idx, statevar_idx, fixed_molefrac_cond_idx
    cdef int row_offset, row_idx, num_phase_dof, _total_dof, _k
    cdef int num_stable_phases = state.free_stable_compset_indices.shape[0]
    cdef int num_fixed_phases  = spec.fixed_stable_compset_indices.shape[0]
    cdef int num_fixed_mole_fraction_conditions = spec.prescribed_mole_fraction_rhs.shape[0]
    cdef int num_statevars  = spec.num_statevars
    cdef int num_components = spec.num_components
    cdef double rhs_val, phase_K_prime_j, phase_K_prime_k, phase_K_second_known
    cdef double phase_Z_prime_j, phase_Z_prime_k, phase_Z_second_known
    cdef double K_second_known, Z_second_known, prefactor, x_target, rhs_phase
    cdef int stable_idx
    cdef double current_system_amount
    cdef double[::1] delta_mu_j, delta_mu_k, delta_sv_j, delta_sv_k
    cdef double[::1] delta_NP_j, delta_NP_k
    cdef double[::1] delta2_mu     = np.zeros(num_components)
    cdef double[::1] delta2_sv     = np.zeros(spec.num_statevars)
    cdef double[::1] delta2_NP     = np.zeros(len(state.compsets))
    cdef double[::1,:] equilibrium_matrix
    cdef double[::1] equilibrium_soln
    cdef list delta_Y_j = []
    cdef list delta_Y_k = []
    cdef list known_delta2_Y = []
    cdef CompsetState csst
    cdef CompositionSet compset

    # ── Step 1: First-order sensitivities ──────────────────────────────────────
    delta_mu_j, delta_sv_j, delta_NP_j = fixed_component_differential(spec, state, j_global)
    delta_mu_k, delta_sv_k, delta_NP_k = fixed_component_differential(spec, state, k_global)

    # ── Step 2: Site-fraction first differentials ───────────────────────────────
    for idx in range(len(state.compsets)):
        csst = state.cs_states[idx]
        dy_j = np.asarray(site_fraction_differential(csst,
                                                      np.asarray(delta_mu_j),
                                                      np.asarray(delta_sv_j)))
        dy_k = np.asarray(site_fraction_differential(csst,
                                                      np.asarray(delta_mu_k),
                                                      np.asarray(delta_sv_k)))
        delta_Y_j.append(dy_j)
        delta_Y_k.append(dy_k)
        known_delta2_Y.append(np.zeros(csst.delta_y.shape[0], dtype=np.float64))

    # ── Step 3: Second-order site-fraction curvature (known part) ─────────────
    for i in range(num_stable_phases):
        idx = state.free_stable_compset_indices[i]
        csst = state.cs_states[idx]
        compset = state.compsets[idx]
        num_phase_dof = csst.delta_y.shape[0]
        _total_dof = num_statevars + num_phase_dof

        _third_tensor = np.zeros((_total_dof, _total_dof, _total_dof), dtype=np.float64)
        compset.phase_record.formulathird(_third_tensor, np.asarray(state.dof[idx]))

        known_vec = np.zeros(num_phase_dof, dtype=np.float64)
        for b in range(num_phase_dof):
            for c in range(num_phase_dof):
                for _k in range(num_phase_dof):
                    # Term 1: G'''[sv+_k, sv+b, sv+c] × δ¹Y_j[b] × δ¹Y_k[c]
                    known_vec[_k] += (
                        _third_tensor[num_statevars + _k, num_statevars + b, num_statevars + c]
                        * delta_Y_j[idx][b]
                        * delta_Y_k[idx][c]
                    )

        # Apply inverse phase matrix: known_delta2_Y = -full_e_matrix @ known_vec
        for _k in range(num_phase_dof):
            for j in range(num_phase_dof):
                known_delta2_Y[idx][_k] -= csst.full_e_matrix[_k, j] * known_vec[j]

    # ── Step 4: Build second-order equilibrium system ──────────────────────────
    # Get a fresh copy of K (fixed_component_differential overwrites it in-place).
    # construct_equilibrium_system also fills equilibrium_soln with the first-order
    # residuals; we zero it and replace with second-order RHS.
    equilibrium_matrix, equilibrium_soln = construct_equilibrium_system(spec, state, 0)
    equilibrium_soln[:] = 0.0

    # Phase equilibrium rows: second-order Gibbs-Duhem source.
    # Differentiating the phase-stability condition G_m − Σ_i μ_i x_i = 0 twice
    # w.r.t. x_j and x_k gives (at fixed T, P, with δ²x_i = 0):
    #
    #   Σ_i x_i δ²μ_i = −Σ_i δμ_j[i] × Σ_b mass_jac[i,b] × δY_k[b]
    #
    # Setting this to zero (the previous code) is correct only when the
    # first-order δμ_j are identically zero — which they are not.  The missing
    # source term equals −G″(δy_j, δy_k) and is the root cause of the
    # systematic −1/x_j factor observed in the analytical G‴ output.
    for stable_idx in range(num_stable_phases):
        idx = state.free_stable_compset_indices[stable_idx]
        csst = state.cs_states[idx]
        num_phase_dof = csst.delta_y.shape[0]
        rhs_phase = 0.0
        for comp_idx in range(num_components):
            for b in range(num_phase_dof):
                rhs_phase -= (
                    delta_mu_j[comp_idx]
                    * csst.mass_jac[comp_idx, num_statevars + b]
                    * delta_Y_k[idx][b]
                )
        equilibrium_soln[stable_idx] = rhs_phase
    for i in range(num_fixed_phases):
        idx = spec.fixed_stable_compset_indices[i]
        csst = state.cs_states[idx]
        num_phase_dof = csst.delta_y.shape[0]
        rhs_phase = 0.0
        for comp_idx in range(num_components):
            for b in range(num_phase_dof):
                rhs_phase -= (
                    delta_mu_j[comp_idx]
                    * csst.mass_jac[comp_idx, num_statevars + b]
                    * delta_Y_k[idx][b]
                )
        equilibrium_soln[num_stable_phases + i] = rhs_phase

    # ── Step 5: Composition constraint rows ────────────────────────────────────
    row_offset = num_stable_phases + num_fixed_phases
    current_system_amount = state.system_amount

    for fixed_molefrac_cond_idx in range(num_fixed_mole_fraction_conditions):
        rhs_val = 0.0

        for comp_idx in range(num_components):
            prefactor = spec.prescribed_mole_fraction_coefficients[
                fixed_molefrac_cond_idx, comp_idx
            ]
            if prefactor == 0.0:
                continue

            x_target = state.mole_fractions[comp_idx]
            K_second_known = 0.0
            Z_second_known = 0.0

            for idx in range(len(state.compsets)):
                csst = state.cs_states[idx]
                num_phase_dof = csst.delta_y.shape[0]

                # phase_K_prime_j, phase_K_prime_k: how phase composition changes with x_j, x_k
                phase_K_prime_j = 0.0
                phase_K_prime_k = 0.0
                phase_K_second_known = 0.0
                phase_Z_prime_j = 0.0
                phase_Z_prime_k = 0.0
                phase_Z_second_known = 0.0

                for b in range(num_phase_dof):
                    phase_K_prime_j += csst.mass_jac[comp_idx, num_statevars + b] * delta_Y_j[idx][b]
                    phase_K_prime_k += csst.mass_jac[comp_idx, num_statevars + b] * delta_Y_k[idx][b]
                    phase_K_second_known += csst.mass_jac[comp_idx, num_statevars + b] * known_delta2_Y[idx][b]

                for k_comp in range(num_components):
                    for b in range(num_phase_dof):
                        phase_Z_prime_j += csst.mass_jac[k_comp, num_statevars + b] * delta_Y_j[idx][b]
                        phase_Z_prime_k += csst.mass_jac[k_comp, num_statevars + b] * delta_Y_k[idx][b]
                        phase_Z_second_known += csst.mass_jac[k_comp, num_statevars + b] * known_delta2_Y[idx][b]

                # Cross terms: (δ¹NP_j × phase_K_prime_k + δ¹NP_k × phase_K_prime_j)
                # instead of 2× for identical perturbations (T-T case)
                K_second_known += (
                    delta_NP_j[idx] * phase_K_prime_k
                    + delta_NP_k[idx] * phase_K_prime_j
                    + state.phase_amt[idx] * phase_K_second_known
                )

                Z_second_known += (
                    delta_NP_j[idx] * phase_Z_prime_k
                    + delta_NP_k[idx] * phase_Z_prime_j
                    + state.phase_amt[idx] * phase_Z_second_known
                )

            # K_second_known = numerator (specific comp), Z_second_known = denominator (all comps).
            # Formula: -(K_num'' - x × K_denom'') / N (T-T code labels are inverted).
            rhs_val += -prefactor * (
                (K_second_known - x_target * Z_second_known) / current_system_amount
            )

        equilibrium_soln[row_offset + fixed_molefrac_cond_idx] = rhs_val

    # ── Step 6: Normalization row ───────────────────────────────────────────────
    row_idx = row_offset + num_fixed_mole_fraction_conditions
    rhs_val = 0.0

    for idx in range(len(state.compsets)):
        csst = state.cs_states[idx]
        num_phase_dof = csst.delta_y.shape[0]

        phase_K_prime_j = 0.0
        phase_K_prime_k = 0.0
        phase_K_second_known = 0.0

        for comp_idx in range(num_components):
            for b in range(num_phase_dof):
                phase_K_prime_j += csst.mass_jac[comp_idx, num_statevars + b] * delta_Y_j[idx][b]
                phase_K_prime_k += csst.mass_jac[comp_idx, num_statevars + b] * delta_Y_k[idx][b]
                phase_K_second_known += csst.mass_jac[comp_idx, num_statevars + b] * known_delta2_Y[idx][b]

        rhs_val -= (
            delta_NP_j[idx] * phase_K_prime_k
            + delta_NP_k[idx] * phase_K_prime_j
            + state.phase_amt[idx] * phase_K_second_known
        )

    equilibrium_soln[row_idx] = rhs_val

    # ── Step 7: Solve ──────────────────────────────────────────────────────────
    lstsq_check_infeasible(equilibrium_matrix, equilibrium_soln, equilibrium_soln)

    # ── Step 8: Unpack ─────────────────────────────────────────────────────────
    for i in range(spec.free_chemical_potential_indices.shape[0]):
        chempot_idx = spec.free_chemical_potential_indices[i]
        delta2_mu[chempot_idx] = equilibrium_soln[i]

    for i in range(state.free_stable_compset_indices.shape[0]):
        cs_idx = state.free_stable_compset_indices[i]
        delta2_NP[cs_idx] = equilibrium_soln[
            spec.free_chemical_potential_indices.shape[0] + i
        ]

    for i in range(spec.free_statevar_indices.shape[0]):
        statevar_idx = spec.free_statevar_indices[i]
        delta2_sv[statevar_idx] = equilibrium_soln[
            spec.free_chemical_potential_indices.shape[0]
            + state.free_stable_compset_indices.shape[0]
            + i
        ]

    return np.asarray(delta2_mu), np.asarray(delta2_sv), np.asarray(delta2_NP)


cpdef fixed_component_differential(SystemSpecification spec, SystemState state, int target_component_index):
    # Based on Sundman et al 2015, Eq. 74, with some modifications
    cdef double[::1,:] equilibrium_matrix  # Fortran ordering required by call into lapack
    cdef double[::1] equilibrium_soln, delta_chemical_potentials, delta_statevars, delta_phase_amounts
    cdef np.ndarray comparison_array = np.zeros(spec.prescribed_mole_fraction_coefficients.shape[1])
    comparison_array[target_component_index] = 1
    cdef int num_stable_phases = state.free_stable_compset_indices.shape[0]
    cdef int num_fixed_phases = spec.fixed_stable_compset_indices.shape[0]
    cdef int num_fixed_mole_fraction_conditions = spec.prescribed_mole_fraction_rhs.shape[0]
    cdef int chempot_idx, statevar_idx, cs_idx, i
    cdef bint component_was_fixed = False

    for i in range(spec.prescribed_mole_fraction_coefficients.shape[0]):
        if np.all(np.asarray(spec.prescribed_mole_fraction_coefficients[i]) == comparison_array):
            component_was_fixed = True
    if not component_was_fixed:
        raise ValueError('Target component was not fixed in the present calculation')

    delta_chemical_potentials = np.zeros(spec.num_components)
    delta_statevars = np.zeros(spec.num_statevars)
    delta_phase_amounts = np.zeros(len(state.compsets))

    equilibrium_matrix, equilibrium_soln = construct_equilibrium_system(spec, state, 0)
    equilibrium_soln[:] = 0

    # delta mole fractions must sum to zero; we have degrees of freedom to decide how to distribute
    # for now, specify one dependent component
    for i in range(spec.prescribed_mole_fraction_coefficients.shape[0]):
        if np.all(np.asarray(spec.prescribed_mole_fraction_coefficients[i]) == comparison_array):
            equilibrium_soln[num_stable_phases + num_fixed_phases + i] = 1
        else:
            equilibrium_soln[num_stable_phases + num_fixed_phases + i] = 0
    lstsq_check_infeasible(equilibrium_matrix, equilibrium_soln, equilibrium_soln)
    for i in range(spec.free_chemical_potential_indices.shape[0]):
        chempot_idx = spec.free_chemical_potential_indices[i]
        delta_chemical_potentials[chempot_idx] = equilibrium_soln[i]
    for i in range(state.free_stable_compset_indices.shape[0]):
        cs_idx = state.free_stable_compset_indices[i]
        delta_phase_amounts[cs_idx] = equilibrium_soln[spec.free_chemical_potential_indices.shape[0] + i]
    for i in range(spec.free_statevar_indices.shape[0]):
        statevar_idx = spec.free_statevar_indices[i]
        delta_statevars[statevar_idx] = equilibrium_soln[spec.free_chemical_potential_indices.shape[0] +
                                                            state.free_stable_compset_indices.shape[0] + i]
    return np.asarray(delta_chemical_potentials), np.asarray(delta_statevars), np.asarray(delta_phase_amounts)

cpdef chemical_potential_differential(SystemSpecification spec, SystemState state, int target_component_index):
    # Sundman et al 2015, Eq. 74
    cdef double[::1,:] equilibrium_matrix  # Fortran ordering required by call into lapack
    cdef double[::1] equilibrium_soln, delta_chemical_potentials, delta_statevars, delta_phase_amounts
    cdef int[::1] orig_fixed_statevar_indices, orig_free_statevar_indices
    cdef int chempot_idx, statevar_idx, cs_idx, i
    cdef bint component_was_fixed = False

    for i in range(spec.fixed_chemical_potential_indices.shape[0]):
        if spec.fixed_chemical_potential_indices[i] == target_component_index:
            component_was_fixed = True
    if not component_was_fixed:
        raise ValueError('Target chemical potential was not fixed in the present calculation')

    # Release chemical potential condition
    orig_fixed_chemical_potential_indices = np.array(spec.fixed_chemical_potential_indices)
    orig_free_chemical_potential_indices = np.array(spec.free_chemical_potential_indices)
    delta_chemical_potentials = np.zeros(spec.num_components)
    delta_statevars = np.zeros(spec.num_statevars)
    delta_phase_amounts = np.zeros(len(state.compsets))
    spec.fixed_chemical_potential_indices = np.setdiff1d(spec.fixed_chemical_potential_indices, np.array(target_component_index))
    spec.free_chemical_potential_indices = np.append(spec.free_chemical_potential_indices, target_component_index).astype(np.int32)

    try:
        equilibrium_matrix, equilibrium_soln = construct_equilibrium_system(spec, state, 1)
        equilibrium_soln[:] = 0
        equilibrium_matrix[-1, target_component_index] = 1
        equilibrium_soln[-1] = 1
        lstsq_check_infeasible(equilibrium_matrix, equilibrium_soln, equilibrium_soln)
        for i in range(spec.free_chemical_potential_indices.shape[0]):
            chempot_idx = spec.free_chemical_potential_indices[i]
            delta_chemical_potentials[chempot_idx] = equilibrium_soln[i]
        for i in range(state.free_stable_compset_indices.shape[0]):
            cs_idx = state.free_stable_compset_indices[i]
            delta_phase_amounts[cs_idx] = equilibrium_soln[spec.free_chemical_potential_indices.shape[0] + i]
        for i in range(spec.free_statevar_indices.shape[0]):
            statevar_idx = spec.free_statevar_indices[i]
            delta_statevars[statevar_idx] = equilibrium_soln[spec.free_chemical_potential_indices.shape[0] +
                                                             state.free_stable_compset_indices.shape[0] + i]
        return np.asarray(delta_chemical_potentials), np.asarray(delta_statevars), np.asarray(delta_phase_amounts)
    finally:
        spec.fixed_chemical_potential_indices = orig_fixed_chemical_potential_indices
        spec.free_chemical_potential_indices = orig_free_chemical_potential_indices

cpdef site_fraction_differential(CompsetState csst, double[::1] delta_chempots, double[::1] delta_statevars):
    # Sundman et al 2015, Eq. 78
    cdef double[::1] delta_y = np.zeros(csst.delta_y.shape[0])
    cdef int chempot_idx, statevar_idex

    for i in range(delta_y.shape[0]):
        for statevar_idx in range(delta_statevars.shape[0]):
            delta_y[i] += csst.c_statevars[i, statevar_idx] * delta_statevars[statevar_idx]
        for chempot_idx in range(delta_chempots.shape[0]):
            delta_y[i] += csst.c_component[chempot_idx, i] * delta_chempots[chempot_idx]
    return np.asarray(delta_y)

cpdef solve_state(SystemSpecification spec, SystemState state):
    cdef double[::1,:] equilibrium_matrix  # Fortran ordering required by call into lapack
    cdef double[::1] equilibrium_soln
    cdef int chempot_idx, comp_idx, i, cs_idx
    cdef CompsetState csst

    state.previous_chemical_potentials[:] = state.chemical_potentials[:]
    state.recompute(spec)

    if spec.debugging_output:
        for i in range(state.free_stable_compset_indices.shape[0]):
            cs_idx = state.free_stable_compset_indices[i]
            csst = state.cs_states[cs_idx]
            print(state.compsets[cs_idx])
            print(f"phase matrix:\n{np.asarray(csst.phase_matrix)}")
            print(f"inv phase matrix:\n{np.asarray(csst.full_e_matrix)}")


    equilibrium_matrix, equilibrium_soln = construct_equilibrium_system(spec, state, 0)

    if spec.debugging_output:
        print(f"equilibrium matrix:\n{np.asarray(equilibrium_matrix)}")
        print(f"equilibrium rhs: {np.asarray(equilibrium_soln)}")

    lstsq(&equilibrium_matrix[0,0], equilibrium_matrix.shape[0], equilibrium_matrix.shape[1],
          &equilibrium_soln[0], 1e-16)

    if spec.debugging_output:
        print(f"equilibrium solution: {np.asarray(equilibrium_soln)}")

    # set the chemical potentials from the solution
    for i in range(spec.free_chemical_potential_indices.shape[0]):
        chempot_idx = spec.free_chemical_potential_indices[i]
        state.chemical_potentials[chempot_idx] = equilibrium_soln[i]

    # Force some chemical potentials to adopt their fixed values
    for chempot_idx in range(spec.fixed_chemical_potential_indices.shape[0]):
        comp_idx = spec.fixed_chemical_potential_indices[chempot_idx]
        state.chemical_potentials[comp_idx] = spec.initial_chemical_potentials[comp_idx]

    state.largest_chemical_potential_difference = -np.inf
    for comp_idx in range(spec.num_components):
        state.largest_chemical_potential_difference = max(state.largest_chemical_potential_difference, abs(state.chemical_potentials[comp_idx] - state.previous_chemical_potentials[comp_idx]))

    return equilibrium_soln


# TODO: should we store equilibrium_soln in the state(?)
cpdef advance_state(SystemSpecification spec, SystemState state, double[::1] equilibrium_soln, double step_size):
    # Apply linear corrections in phase amounts, state variables and site fractions
    cdef bint exceeded_bounds
    cdef double minimum_step_size, psc, phase_amt_step_size
    cdef int i, idx, cons_idx, compset_idx, statevar_idx, chempot_idx
    cdef int soln_index_offset = spec.free_chemical_potential_indices.shape[0]  # Chemical potentials handled after solving
    cdef double[::1] new_y, x
    cdef CompsetState csst

    cdef double MIN_PHASE_AMOUNT = 1e-16

    # 1. Step in phase amounts
    # Determine largest allowable step size such that the smallest phase amount is zero
    phase_amt_step_size = step_size
    for i in range(state.free_stable_compset_indices.shape[0]):
        compset_idx = state.free_stable_compset_indices[i]
        if state.phase_amt[compset_idx] + equilibrium_soln[soln_index_offset + i] < MIN_PHASE_AMOUNT:
            # Assuming:
            # 1. NP>0 (the phase would not be a free_stable_compset if not) and
            # 2. delta_NP<0 (must be true if assumption #1 is true and this condition is true)
            # The largest allowable step size satisfies the equation: (NP + step_size * delta_NP = MIN_PHASE_AMOUNT)
            if abs(equilibrium_soln[soln_index_offset + i]) > MIN_PHASE_AMOUNT:
                phase_amt_step_size = min(phase_amt_step_size, (MIN_PHASE_AMOUNT - state.phase_amt[compset_idx]) / equilibrium_soln[soln_index_offset + i])
    # Update the phase amounts using the largest allowable step size
    state.largest_phase_amt_change[0] = 0
    for i in range(state.free_stable_compset_indices.shape[0]):
        compset_idx = state.free_stable_compset_indices[i]
        state.phase_amt[compset_idx] += phase_amt_step_size * equilibrium_soln[soln_index_offset + i]
        state.largest_phase_amt_change[0] = max(state.largest_phase_amt_change[0], abs(phase_amt_step_size * equilibrium_soln[soln_index_offset + i]))
    soln_index_offset += state.free_stable_compset_indices.shape[0]

    # 2. Step in state variables
    state.largest_statevar_change[0] = 0
    state.delta_statevars[:] = 0
    for i in range(spec.free_statevar_indices.shape[0]):
        statevar_idx = spec.free_statevar_indices[i]
        state.delta_statevars[statevar_idx] = equilibrium_soln[soln_index_offset + i]
        if state.dof[0][statevar_idx] == 0:
            psc = np.inf
        else:
            psc = abs(state.delta_statevars[statevar_idx] / state.dof[0][statevar_idx])
        state.largest_statevar_change[0] = max(state.largest_statevar_change[0], psc)
    # Update state variables in the `x` array
    for idx in range(len(state.compsets)):
        x = state.dof[idx]
        for statevar_idx in range(state.delta_statevars.shape[0]):
            x[statevar_idx] += state.delta_statevars[statevar_idx]
        # We need real state variable bounds support

    # 3. Step in phase internal degrees of freedom
    state.largest_y_change[0] = 0.0
    for idx in range(len(state.compsets)):
        # TODO: Use better dof storage
        x = state.dof[idx]
        csst = state.cs_states[idx]

        # Construct delta_y from Eq. 43 in Sundman 2015
        csst.delta_y[:] = 0

        for i in range(csst.delta_y.shape[0]):
            csst.delta_y[i] += csst.c_G[i]
            for statevar_idx in range(state.delta_statevars.shape[0]):
                csst.delta_y[i] += csst.c_statevars[i, statevar_idx] * state.delta_statevars[statevar_idx]
            for chempot_idx in range(state.chemical_potentials.shape[0]):
                csst.delta_y[i] += csst.c_component[chempot_idx, i] * state.chemical_potentials[chempot_idx]
            for cons_idx in range(csst.internal_cons.shape[0]):
                csst.delta_y[i] -= csst.full_e_matrix[csst.delta_y.shape[0] + cons_idx, i] * csst.internal_cons[cons_idx]

        new_y = np.array(x)
        minimum_step_size = 1e-20 * step_size
        while step_size >= minimum_step_size:
            exceeded_bounds = False
            for i in range(spec.num_statevars, new_y.shape[0]):
                new_y[i] = x[i] + step_size * csst.delta_y[i - spec.num_statevars]
                if new_y[i] > 1:
                    if (new_y[i] - 1) > 1e-11:
                        # Allow some tolerance in the name of progress
                        exceeded_bounds = True
                    new_y[i] = 1
                elif new_y[i] < MIN_SITE_FRACTION:
                    if (MIN_SITE_FRACTION - new_y[i]) > 1e-11:
                        # Allow some tolerance in the name of progress
                        exceeded_bounds = True
                    # Reduce by two orders of magnitude, or MIN_SITE_FRACTION, whichever is larger
                    new_y[i] = max(x[i]/100, MIN_SITE_FRACTION)
            if exceeded_bounds:
                step_size *= 0.5
                continue
            break
        # Only allow stable or fixed phases can contribute to state.largest_y_change
        if (state.phase_amt[idx] > 0) or (<CompositionSet>state.compsets[idx]).fixed:
            for i in range(spec.num_statevars, new_y.shape[0]):
                state.largest_y_change[0] = max(state.largest_y_change[0], abs(x[i] - new_y[i]))
        x[:] = new_y


cdef bint remove_and_consolidate_phases(SystemSpecification spec, SystemState state):
    """Remove phases that have become unstable (phase amount <= 0) and consolidate composition sets in an artificial misicbility gap.

    Updates the state in place.
    """
    cdef int i, j, idx, idx2, cp_idx, comp_idx, dof_idx, phase_idx
    cdef CompositionSet compset, compset2
    cdef bint phases_changed = False
    cdef double composition_difference
    cdef double COMPSET_CONSOLIDATE_DISTANCE = 1e-4

    compset_indices_to_remove = set()
    for i in range(len(state.free_stable_compset_indices)):
        idx = state.free_stable_compset_indices[i]
        compset = state.compsets[idx]
        if compset.fixed:
            continue
        if idx in compset_indices_to_remove:
            continue
        # Remove unstable phases
        if state.phase_amt[idx] < 1e-10:
            compset_indices_to_remove.add(idx)
            state.phase_amt[idx] = 0
            continue
        for j in range(len(state.free_stable_compset_indices)):
            idx2 = state.free_stable_compset_indices[j]
            compset2 = state.compsets[idx2]
            if idx == idx2:
                continue
            if compset2.fixed:
                continue
            if compset.phase_record.phase_name != compset2.phase_record.phase_name:
                continue
            if idx2 in compset_indices_to_remove:
                continue
            # Detect if these compsets describe the same internal configuration inside a miscibility gap
            compsets_should_be_consolidated = True
            # Detected based on composition, we may miss gaps that have nearly
            # the same composition, but different site fractions (such as ordering)
            for comp_idx in range(spec.num_components):
                composition_difference = abs(state.phase_compositions[idx, comp_idx] - state.phase_compositions[idx2, comp_idx])
                if composition_difference > COMPSET_CONSOLIDATE_DISTANCE:
                    compsets_should_be_consolidated = False
                    break
            if compsets_should_be_consolidated:
                compset_indices_to_remove.add(idx2)
                if idx not in spec.fixed_stable_compset_indices:
                    # ensure that the consolidated phase is stable
                    state.phase_amt[idx] = max(state.phase_amt[idx] + state.phase_amt[idx2], 1e-8)
                state.phase_amt[idx2] = 0
    if len(compset_indices_to_remove) > 0:
        if len(compset_indices_to_remove) - len(state.free_stable_compset_indices) == 0:
            # Do not allow all phases to leave the system
            for phase_idx in state.free_stable_compset_indices:
                state.phase_amt[phase_idx] = 1
            state.chemical_potentials[:] = 0
            # Force some chemical potentials to adopt their fixed values
            for cp_idx in range(spec.fixed_chemical_potential_indices.shape[0]):
                comp_idx = spec.fixed_chemical_potential_indices[cp_idx]
                state.chemical_potentials[comp_idx] = spec.initial_chemical_potentials[comp_idx]
        else:
            state.free_stable_compset_indices = np.array(sorted(set(state.free_stable_compset_indices) - compset_indices_to_remove), dtype=np.int32)
            for idx in compset_indices_to_remove:
                state.times_compset_removed[idx] += 1
            phases_changed = True
    return phases_changed

cdef bint change_phases(SystemSpecification spec, SystemState state):
    cdef int idx, i, cs_idx, least_removed_cs_idx, smallest_df_cs_idx
    cdef double[::1] driving_forces = state.driving_forces()
    cdef double MIN_PHASE_AMOUNT = 1e-9
    cdef int MIN_REQUIRED_METASTABLE_PHASE_ITERATIONS_TO_ADD = 5
    cdef double MIN_DRIVING_FORCE_TO_ADD = 1e-5
    cdef int MAX_ALLOWED_TIMES_COMPSET_REMOVED = 4
    if state.free_stable_compset_indices.shape[0] > spec.max_num_free_stable_phases:
        # Gibbs phase rule is currently being violated
        # Try forcing phases with small amounts out of the equilibrium
        MIN_PHASE_AMOUNT = 1e-4
    phase_amt = state.phase_amt
    current_free_stable_compset_indices = state.free_stable_compset_indices
    compsets_to_remove = set()
    for i in range(current_free_stable_compset_indices.shape[0]):
        cs_idx = current_free_stable_compset_indices[i]
        if phase_amt[cs_idx] < MIN_PHASE_AMOUNT:
            compsets_to_remove.add(cs_idx)

    # Only add phases with positive driving force which have been metastable for at least 5 iterations, which have been removed fewer than 4 times
    compsets_to_add = set()
    for cs_idx in range(state.metastable_phase_iterations.shape[0]):
        should_add_compset = (
            (state.metastable_phase_iterations[cs_idx] >= MIN_REQUIRED_METASTABLE_PHASE_ITERATIONS_TO_ADD)
            and (driving_forces[cs_idx] > MIN_DRIVING_FORCE_TO_ADD)
            and (state.times_compset_removed[cs_idx] < MAX_ALLOWED_TIMES_COMPSET_REMOVED)
        )
        if should_add_compset:
            compsets_to_add.add(cs_idx)
    # Finally, remove all currently stable compsets as candidates
    compsets_to_add -= set(current_free_stable_compset_indices)
    max_allowed_to_add = spec.max_num_free_stable_phases + len(compsets_to_remove) - len(current_free_stable_compset_indices)
    # We must obey the Gibbs phase rule
    if len(compsets_to_add) > 0:
        if max_allowed_to_add < 1:
            # We are at the maximum number of allowed phases, yet there is still positive driving force
            # Destabilize one phase and add only one phase
            possible_phases_to_destabilize = sorted(set(current_free_stable_compset_indices) - compsets_to_add - compsets_to_remove)
            # Destabilize the one that has been removed the least
            least_removed_cs_idx = possible_phases_to_destabilize[0]
            for i in range(1, len(possible_phases_to_destabilize)):
                cs_idx = possible_phases_to_destabilize[i]
                if state.times_compset_removed[cs_idx] < state.times_compset_removed[least_removed_cs_idx]:
                    least_removed_cs_idx = cs_idx
            compsets_to_remove.add(least_removed_cs_idx)
            phase_amt[least_removed_cs_idx] = 0
        # Add the compset with least amount (but still positive) driving force
        possible_phases_to_add = sorted(compsets_to_add)
        smallest_df_cs_idx = possible_phases_to_add[0]
        for i in range(1, len(possible_phases_to_add)):
            cs_idx = possible_phases_to_add[i]
            if driving_forces[cs_idx] < driving_forces[smallest_df_cs_idx]:
                smallest_df_cs_idx = cs_idx
        compsets_to_add = {smallest_df_cs_idx}
    new_free_stable_compset_indices = np.array(sorted((set(current_free_stable_compset_indices) - compsets_to_remove)
                                                      | compsets_to_add
                                                      ),
                                               dtype=np.int32)
    removed_compset_indices = set(current_free_stable_compset_indices) - set(new_free_stable_compset_indices)
    for idx in removed_compset_indices:
        state.times_compset_removed[idx] += 1
    for idx in range(len(state.compsets)):
        if idx in new_free_stable_compset_indices:
            # Force some amount of newly stable phases
            if state.phase_amt[idx] < 1e-10:
                state.phase_amt[idx] = 1e-10
        # Force unstable phase amounts to zero
        else:
            state.phase_amt[idx] = 0
    state.free_stable_compset_indices = new_free_stable_compset_indices
    if set(current_free_stable_compset_indices) == set(new_free_stable_compset_indices):
        # feasible system, and no phases to add or remove
        phases_changed = False
    else:
        phases_changed = True
    return phases_changed
