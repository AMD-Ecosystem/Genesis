"""AMD-only register-resident pieces of the per-env monolith Newton iteration (see solver.func_solve_iter_per_env).

The generic path walks two per-iteration chains through global memory, one env per thread:
- the incremental factor (func_build_changed_row_list_per_env + func_rank1_flip_dense_block): every flipped row stages
  its working vector in nt_vec and every pivot of the rank-1 update reads it back and rewrites it;
- M @ search and J @ search of the line search (linesearch.func_mv_jv_dense_per_env): every mass-block entry and every
  row entry reads its search direction entry from global memory.
On gfx9-class AMDGPU a load also waits for every store issued before it (one vmcnt), so each of those round trips is a
full memory latency, which the monolith at one wave per SIMD cannot hide. On a single-island scene whose one island is
the dense block at offset 0, with a static dof count, the loops are unrolled here over the dof count: the working vector
and the search direction stay in registers, and the factor is read and written with constant offsets. The operations
and their order are the generic path's, held apart (func_hold) where fast-math reassociation could otherwise regroup
them, so the factor, the line search and the acceleration are bitwise unchanged.

The gradient solve stays generic: fast-math reassociation regroups its compiled substitution sums differently from one
kernel to the next, so no fixed unrolled order reproduces them.

The flag is decided once, at kernel compile time, from the static rigid config and the static shape of nt_H. Every other
backend, layout and island structure keeps the generic calls.
"""

import quadrants as qd

import genesis as gs
from genesis.engine.solvers.rigid.data import RigidInfo

from .data import ConstraintState

# Largest dof count whose factor update is unrolled into registers.
MONO_MAX_DOFS = 24
# Largest dof count whose M @ search is unrolled: the generic path's mass-block loop runs scalar below the vectorizer's
# threshold (observed 18 to 28 entries on gfx950 depending on the kernel), so the unrolled sequential sum is its sum.
MV_SCALAR_MAX_DOFS = 17


def mono_rank1_cap(rigid_config, nt_H):
    """Return the static dof count of the register-resident incremental factor update, or 0 for the generic one.

    It is compiled on AMDGPU for the Newton solver of a single-island scene whose Hessian (nt_H) is one dense block of a
    static dof count, in single precision, and not under the elliptic cone, whose factor is rebuilt every iteration on
    GPU.
    """
    if rigid_config.backend != gs.amdgpu or rigid_config.requires_grad:
        return 0
    if rigid_config.solver_type != gs.constraint_solver.Newton:
        return 0
    if not rigid_config.is_single_island or rigid_config.sparse_solve:
        return 0
    if rigid_config.enable_signorini_contact or rigid_config.enable_elliptic_friction:
        return 0
    if len(nt_H.shape) != 3:
        return 0
    n_dofs = nt_H.shape[1]
    if not isinstance(n_dofs, int) or n_dofs <= 0 or n_dofs > MONO_MAX_DOFS or nt_H.shape[2] != n_dofs:
        return 0
    if gs.qd_float != qd.f32:
        return 0
    return n_dofs


def mono_update_cap(rigid_config, nt_H):
    """Return the static dof count of the register-resident M @ search and J @ search of the line search, or 0.

    The path takes the pyramidal cone on a dense single island under the canonical layout, on AMDGPU alone.
    """
    n_dofs = mono_rank1_cap(rigid_config, nt_H)
    if n_dofs == 0:
        return 0
    if rigid_config.enable_constraint_env_first or rigid_config.enable_cooperative_constraint_kernels:
        return 0
    return n_dofs


def mono_mv_cap(rigid_config, nt_H):
    """Return the static dof count of func_mv_jv_dense_regs, or 0 above the scalar mass-block loop of the generic path."""
    n_dofs = mono_update_cap(rigid_config, nt_H)
    return n_dofs if n_dofs <= MV_SCALAR_MAX_DOFS else 0


def iter_rebase(rigid_config, nt_H):
    """Return whether each Newton iteration of the monolith addresses its env through func_iter_env.

    Only the kernels holding the register-resident passes take it. Elsewhere it frees no register and only reshapes the
    register allocation of the generic iteration, which on a scene of several islands made the gfx950 code spill the
    address of is_improved at the head of a loop exit block, ahead of its EXEC restore: no lane stored it, and the last
    write of the iteration went through a stale reload (memory aperture violation).
    """
    return mono_rank1_cap(rigid_config, nt_H) > 0


@qd.func
def func_hold(x: float, zero: int):
    """Return x unchanged (zero is 0) through an integer op the compiler cannot see through.

    It ends a floating-point chain so fast-math reassociation cannot regroup the sums across entries.
    """
    return qd.bit_cast(qd.bit_cast(x, qd.i32) ^ zero, qd.f32)


@qd.func
def func_opaque_zero(i_b: int, constraint_state: ConstraintState):
    """Return 0, computed from a row count loaded from memory that no loop or branch bounds.

    The equality-row count is never negative, so the result is 0, but the compiler can neither fold it nor any value
    held by it (func_hold) or address offset by it.
    """
    return qd.cast(constraint_state.n_rows_equality[i_b] < 0, qd.i32)


@qd.func
def func_iter_env(i_b: int, constraint_state: ConstraintState):
    """Return i_b, offset by a 0 read from memory inside the iteration.

    Under the batch-last layout every (array, dof) pair of the env is its own 64-bit address (the dof stride is the
    batch size, past any immediate offset), and the compiler hoists all of them out of the iteration loop of the
    monolith, which keeps several hundred registers live across it (one wave per SIMD, and spills once the unrolled
    passes add theirs). Offset by a value it cannot see through, the addresses are recomputed where they are used.
    """
    return i_b + qd.cast(constraint_state.n_rows[i_b] < 0, qd.i32)


@qd.func
def func_mass_blocks_full(i_b: int, rigid_info: RigidInfo, N: qd.template()):
    """Return whether the mass block of every dof spans the N dofs of the env (one kinematic tree holding every dof)."""
    is_full = True
    for i_d in qd.static(range(N)):
        is_full = is_full and rigid_info.dofs_mass_block_start[i_d] == 0 and rigid_info.dofs_mass_block_end[i_d] == N
    return is_full


@qd.func
def func_rank1_flip_dense_regs(
    i_b: int,
    i_row: int,
    zero: int,
    constraint_state: ConstraintState,
    rigid_info: RigidInfo,
    rigid_config: qd.template(),
    N: qd.template(),
) -> bool:
    """Fold the active-set flip of row i_row into the dense factor of the env, the working vector in registers.

    This is solver.func_rank1_flip_dense_block over the whole env (block [0, N)), with the same operations in the same
    order, the working vector held in registers instead of nt_vec. Returns True on a non-positive downdate pivot.
    """
    sign = 1.0 if constraint_state.is_active[i_row, i_b] else -1.0
    efc_D_sqrt = qd.sqrt(constraint_state.efc_D[i_row, i_b])
    vec = qd.Vector.zero(gs.qd_float, N)
    for i_d in qd.static(range(N)):
        vec[i_d] = constraint_state.jac[i_row, i_d, i_b] * efc_D_sqrt
    # Still 0, but now computed from the loads of this row: every factor address below depends on the row, so the
    # compiler cannot hoist the N^2 / 2 addresses of the factor of the env out of the loop over the flipped rows (which
    # spills).
    zero = qd.bit_cast(vec[0], qd.i32) & zero
    if qd.static(rigid_config.enable_jacobi_equilibration):
        for i_d in qd.static(range(N)):
            vec[i_d] = vec[i_d] * constraint_state.nt_jacobi[zero + i_d, i_b]
    EPS = rigid_info.EPS[None]
    is_degenerated = False
    for i_d in qd.static(range(N)):
        if not is_degenerated:
            L_ii = constraint_state.nt_H[i_b, zero + i_d, zero + i_d]
            vec_i = vec[i_d]
            if qd.abs(vec_i) > EPS * L_ii:
                L_ii_updated_sq = L_ii**2 + sign * vec_i**2
                if L_ii_updated_sq < EPS * L_ii**2:
                    is_degenerated = True
                else:
                    L_ii_updated = qd.sqrt(L_ii_updated_sq)
                    cos = L_ii_updated / L_ii
                    sin = vec_i / L_ii
                    constraint_state.nt_H[i_b, zero + i_d, zero + i_d] = L_ii_updated
                    # As the generic path's loops compile on AMDGPU: sin * sign formed once, each entry fused onto it
                    # and divided by cos (the product by 1 / cos folds into that quotient), the working vector then
                    # updated from the entry as stored (held, so the product by sin is not folded into the quotient).
                    sin_sign = sin * sign
                    # The column is loaded whole before its first entry is stored (a load issued after a store waits
                    # for it on AMDGPU, and the compiler cannot prove the entries apart)
                    L_col = qd.Vector.zero(gs.qd_float, N)
                    for j_d in qd.static(range(i_d + 1, N)):
                        L_col[j_d] = constraint_state.nt_H[i_b, zero + j_d, zero + i_d]
                    for j_d in qd.static(range(i_d + 1, N)):
                        L_ji = (L_col[j_d] + sin_sign * vec[j_d]) / cos
                        constraint_state.nt_H[i_b, zero + j_d, zero + i_d] = L_ji
                        L_ji = func_hold(L_ji, zero)
                        vec[j_d] = vec[j_d] * cos - sin * L_ji
    return is_degenerated


@qd.func
def func_factor_incremental_dense_regs(
    i_b: int, constraint_state: ConstraintState, rigid_info: RigidInfo, rigid_config: qd.template(), N: qd.template()
) -> bool:
    """Fold the rows of the env whose active state flipped into its dense factor, the working vector in registers.

    This is the single-island branch of func_hessian_and_cholesky_factor_incremental_per_env on GPU without the elliptic
    cone: the flipped rows in increasing order, each folded into the dense factor (func_rank1_flip_dense_regs), unless
    the prior factor carries a diagonal shift. The changed-row list is scratch read by nothing else, so it is not
    staged. Returns whether the factor must be rebuilt directly: some row flipped, and either the prior factor carries a
    shift or a downdate went indefinite.
    """
    zero = func_opaque_zero(i_b, constraint_state)
    is_changed = False
    is_degenerated = constraint_state.island.is_factor_shifted[0, i_b] != 0
    is_shifted = is_degenerated
    for i_row in range(constraint_state.n_rows[i_b]):
        if constraint_state.is_active[i_row, i_b] ^ constraint_state.was_active[i_row, i_b]:
            is_changed = True
            if not is_shifted:
                if func_rank1_flip_dense_regs(i_b, i_row, zero, constraint_state, rigid_info, rigid_config, N):
                    is_degenerated = True
    return is_changed and is_degenerated


@qd.func
def func_mv_jv_dense_regs(i_b: int, constraint_state: ConstraintState, rigid_info: RigidInfo, N: qd.template()):
    """Compute mv = M @ search and jv = J @ search of one env with the search direction loaded once into registers.

    This is linesearch.func_mv_jv_dense_per_env with the same terms in the same order: mv of every dof summed over its
    mass block (spanning the env, see func_mass_blocks_full) in increasing column order from zero, all of mv stored
    after all of it is formed, then jv a few rows at a time, each row summed in increasing dof order from zero.
    """
    # Rows of J @ search whose loads issue together.
    N_ROWS_CHUNK = qd.static(2)
    max_rows = qd.static(constraint_state.Jaref.shape[0])
    search = qd.Vector.zero(gs.qd_float, N)
    for i_d in qd.static(range(N)):
        search[i_d] = constraint_state.search[i_d, i_b]
    zero = func_opaque_zero(i_b, constraint_state)
    mv = qd.Vector.zero(gs.qd_float, N)
    for i_d in qd.static(range(N)):
        mv_i = gs.qd_float(0.0)
        for j_d in qd.static(range(N)):
            mv_i = func_hold(mv_i, zero)
            mv_i = mv_i + rigid_info.mass_mat[i_d, j_d, i_b] * search[j_d]
        mv[i_d] = mv_i
    for i_d in qd.static(range(N)):
        constraint_state.mv[i_d, i_b] = mv[i_d]
    n_rows = constraint_state.n_rows[i_b]
    for i_chunk_ in range((n_rows + N_ROWS_CHUNK - 1) // N_ROWS_CHUNK):
        rows_jac = qd.Matrix.zero(gs.qd_float, N_ROWS_CHUNK, N)
        for k in qd.static(range(N_ROWS_CHUNK)):
            i_row = qd.min(i_chunk_ * N_ROWS_CHUNK + k, max_rows - 1)
            for i_d in qd.static(range(N)):
                rows_jac[k, i_d] = constraint_state.jac[i_row, i_d, i_b]
        for k in qd.static(range(N_ROWS_CHUNK)):
            i_row = i_chunk_ * N_ROWS_CHUNK + k
            if i_row < n_rows:
                jv = gs.qd_float(0.0)
                for i_d in qd.static(range(N)):
                    jv = func_hold(jv, zero)
                    jv = jv + rows_jac[k, i_d] * search[i_d]
                constraint_state.jv[i_row, i_b] = jv
