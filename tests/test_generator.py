"""The structured MHN generator against its definition (loops) and Schill's Kronecker form."""
import math

import numpy as np
import jax.numpy as jnp

import smhn
from smhn.generator import max_exit_rate
from reference import build_Q_kron, build_Q_loops, random_model, state_matrix


def test_dense_generator_matches_definition_and_kronecker():
    for n, seed in ((3, 1), (5, 2)):
        lt, _, _ = random_model(n, seed)
        Q = smhn.dense_generator(lt)
        assert np.abs(Q - build_Q_loops(lt)).max() < 1e-13
        assert np.abs(Q - build_Q_kron(lt)).max() < 1e-13
        assert np.abs(Q.sum(axis=0)).max() < 1e-12                 # columns sum to zero
        assert np.abs(np.triu(Q, 1)).max() == 0                     # lower triangular in bitmask order


def test_batched_matvec_equals_dense_product():
    n = 6
    lt, _, _ = random_model(n, 3)
    Q = build_Q_loops(lt)
    V = np.random.default_rng(0).random((7, 2**n))
    R = smhn.mhn_rates(lt)
    assert np.abs(np.asarray(smhn.q_matvec(jnp.asarray(V), R)) - V @ Q.T).max() < 1e-12


def test_state_index_convention_matches_mhn():
    from mhn.full_state_space.ModelConstruction import build_q
    n = 4
    lt, _, _ = random_model(n, 4)
    assert np.abs(build_q(lt) - smhn.dense_generator(lt)).max() < 1e-12
    X = state_matrix(n)
    assert np.array_equal(smhn.state_index(X), np.arange(2**n))


def test_kappa_scales_base_rates_and_exit_rate_bound():
    n = 4
    lt, _, _ = random_model(n, 5)
    k = 2.7
    lt_k = lt.copy()
    lt_k[np.diag_indices(n)] += math.log(k)
    assert np.abs(smhn.dense_generator(lt_k) - k * smhn.dense_generator(lt)).max() < 1e-10
    assert abs(max_exit_rate(lt) - (-np.diag(build_Q_loops(lt))).max()) < 1e-12
