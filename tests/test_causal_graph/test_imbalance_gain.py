# Copyright 2021-2025 The DADApy Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Module for testing the Imbalance Gain computed by the CausalGraph class."""

import os
import sys

import numpy as np
import pytest
from jax import config

config.update("jax_platform_name", "cpu")
# two Rossler systems, X (variables 0, 1, 2) driving Y (variables 3, 4, 5)
filename = os.path.join(os.path.split(__file__)[0], "../rosslers_xtoy_trajectory.npy")


@pytest.mark.skipif(sys.version_info < (3, 9), reason="Requires python>=3.9")
def test_CausalGraph_imbalance_gain():
    """Test the Imbalance Gain between two Rossler systems, and the format of the outputs."""
    from dadapy import CausalGraph  # noqa: E402
    from dadapy.causal_graph import ImbalanceGainResults  # noqa: E402

    traj = np.load(filename)
    kwargs = dict(
        time_lags=[5, 10],
        num_samples=300,
        num_epochs=50,
        k=5,
        effect_params_groups=[1, 1, 1],  # one weight per effect variable
    )

    g = CausalGraph(time_series=traj, seed=0)
    results = g.return_diff_imbalance_gain(
        cause_variables=[0, 1, 2], effect_variables=[3, 4, 5], **kwargs
    )
    results_inverse = CausalGraph(time_series=traj, seed=0).return_diff_imbalance_gain(
        cause_variables=[3, 4, 5], effect_variables=[0, 1, 2], **kwargs
    )

    # X -> Y has a positive gain, Y -> X none
    assert results.imbalance_gains == pytest.approx([0.1625, 0.1692], abs=0.01)
    assert results_inverse.imbalance_gains == pytest.approx(
        [-0.0056, -0.0060], abs=0.01
    )

    # named tuple, unpacked as a tuple and stored in the attributes
    assert isinstance(results, ImbalanceGainResults)
    imbalance_gains, weights_final, imbs_training, imbs_final = results
    assert g.imbalance_gains is imbalance_gains
    assert g.weights_final_gain is weights_final
    assert g.imbs_training_gain is imbs_training
    assert g.imbs_final_gain is imbs_final

    # axes (time lag, space (baseline, joint), ...), with one weight for X and three for Y
    assert weights_final.shape == (2, 2, 4)
    assert imbs_training.shape == (2, 2, 51)
    assert imbs_final.shape == (2, 2)
    assert np.all(weights_final[:, 0, 0] == 0)  # no cause weight in the baseline
    assert imbalance_gains == pytest.approx(
        (imbs_final[:, 0] - imbs_final[:, 1]) / imbs_final[:, 0]
    )


@pytest.mark.skipif(sys.version_info < (3, 9), reason="Requires python>=3.9")
def test_CausalGraph_imbalance_gain_conditioning():
    """Test the conditioning variables, the untrained baseline and the selection of the samples."""
    from dadapy import CausalGraph  # noqa: E402

    traj = np.load(filename)
    kwargs = dict(
        cause_variables=[0],
        effect_variables=[3],
        num_samples=100,
        num_epochs=5,
        k=5,
        save_weights_train=True,
    )

    def gain(**options):
        return CausalGraph(time_series=traj, seed=0).return_diff_imbalance_gain(
            **kwargs, **options
        )

    # the conditioning set (Y, Z) at t=0 or at t=tau-1 coincides for tau=1
    present = gain(time_lags=[1, 5], conditioning_variables=[1, 2])
    tau_minus_1 = gain(
        time_lags=[1, 5], conditioning_variables=[1, 2], conditioning_time="tau-1"
    )
    assert present.imbalance_gains[0] == tau_minus_1.imbalance_gains[0]
    assert present.imbalance_gains[1] != tau_minus_1.imbalance_gains[1]
    assert present.weights_final.shape == (2, 2, 3)  # one weight for X, Y and Z

    # a baseline with a single weight is not trained: its DII is constant during the training
    single = gain(time_lags=[1, 5])
    assert single.imbs_training.shape == (2, 2, 6)
    assert np.all(single.imbs_training[:, 0] == single.imbs_training[:, 0, :1])

    # with the same time_lag_max, the samples (and the gains) do not depend on the other time lags
    subset = gain(time_lags=[1], time_lag_max=5)
    assert subset.imbalance_gains[0] == single.imbalance_gains[0]


@pytest.mark.skipif(sys.version_info < (3, 9), reason="Requires python>=3.9")
def test_CausalGraph_imbalance_gain_errors():
    """Test the checks on the arguments of the Imbalance Gain."""
    from dadapy import CausalGraph  # noqa: E402

    g = CausalGraph(time_series=np.load(filename), seed=0)
    kwargs = dict(time_lags=[1], num_samples=50, num_epochs=1)
    with pytest.raises(ValueError):
        g.return_diff_imbalance_gain([0], [0, 3], **kwargs)
    with pytest.raises(ValueError):
        g.return_diff_imbalance_gain([0], [3], conditioning_variables=[0], **kwargs)
    with pytest.raises(ValueError):
        g.return_diff_imbalance_gain([0], [3], conditioning_time="past", **kwargs)
    with pytest.raises(AssertionError):
        g.return_diff_imbalance_gain([0], [3], time_lag_max=0, **kwargs)


@pytest.mark.skipif(sys.version_info < (3, 9), reason="Requires python>=3.9")
def test_CausalGraph_imbalance_gain_embeddings():
    """Test the default embedding of the future and the standardization flag given as a NumPy boolean."""
    from dadapy import CausalGraph  # noqa: E402

    traj = np.load(filename)
    kwargs = dict(
        cause_variables=[0],
        effect_variables=[3],
        time_lags=[5],
        num_samples=100,
        num_epochs=5,
        k=5,
        embedding_dim_present=2,
    )

    def gain(standardize=True, **options):
        graph = CausalGraph(time_series=traj, standardize=standardize, seed=0)
        return graph.return_diff_imbalance_gain(**kwargs, **options).imbalance_gains[0]

    # by default, the future of the effect has the embedding dimension of the present
    default = gain()
    assert default == gain(embedding_dim_future=2)
    assert default != gain(embedding_dim_future=1)

    # a NumPy boolean is read as a Python one
    assert gain(standardize=np.True_) == default
    with pytest.warns(UserWarning, match="not standardized"):
        assert gain(standardize=np.False_) != default


@pytest.mark.skipif(sys.version_info < (3, 9), reason="Requires python>=3.9")
def test_CausalGraph_imbalance_gain_shuffled_cause():
    """Test the control with the cause shuffled among the samples."""
    from dadapy import CausalGraph  # noqa: E402

    traj = np.load(filename)
    kwargs = dict(
        cause_variables=[0, 1, 2],
        effect_variables=[3, 4, 5],
        time_lags=[5, 10],
        num_samples=300,
        num_epochs=50,
        k=5,
        embedding_dim_present=2,
    )

    def gain(**options):
        graph = CausalGraph(time_series=traj, seed=0)
        return graph.return_diff_imbalance_gain(**kwargs, **options)

    results, control = gain(), gain(shuffle_cause_seed=1)
    # the cause is not part of the baseline, which is unchanged
    assert np.all(control.imbs_final[:, 0] == results.imbs_final[:, 0])
    # X -> Y has a positive gain, which the shuffled cause does not reproduce
    assert np.all(results.imbalance_gains > 0.05)
    assert np.all(control.imbalance_gains < 0.01)

    # same seed, same control
    assert np.all(gain(shuffle_cause_seed=1).imbalance_gains == control.imbalance_gains)
    assert np.any(gain(shuffle_cause_seed=2).imbalance_gains != control.imbalance_gains)


@pytest.mark.skipif(sys.version_info < (3, 9), reason="Requires python>=3.9")
def test_CausalGraph_imbalance_gain_spaces():
    """Test the spaces built by the method against the DiffImbalance class on arrays built here."""
    from dadapy import CausalGraph, DiffImbalance  # noqa: E402

    # variables 0 and 3 are turned into unwrapped angles (in degrees): mixed periodic and nonperiodic spaces
    traj = np.load(filename).copy()
    traj[:, [0, 3]] *= 40
    periods = np.array([360.0, 0, 0, 360.0, 0, 0])
    cause, effect = [0, 1], [3, 4]
    emb_present, emb_future, emb_time, tau = 2, 3, 2, 5
    options = dict(k=5, num_epochs=10, batches_per_epoch=2)

    def embed(data, variables, shifts):
        # columns ordered by variable and then by time-delay component; data has shape (n_samples, n_times, D)
        return np.column_stack([data[:, s, v] for v in variables for s in shifts])

    def expected(data, t0):
        # baseline Y(0) -> Y(tau) with one weight per variable (trained), and joint space (X(0), Y(0)) -> Y(tau)
        shifts_present = t0 - emb_time * np.arange(emb_present)
        shifts_future = t0 + tau - emb_time * np.arange(emb_future)
        X0, Y0 = embed(data, cause, shifts_present), embed(data, effect, shifts_present)
        Ytau = embed(data, effect, shifts_future)
        imbs = []
        for data_A, periods_A, groups in (
            (Y0, [360, 360, 0, 0], [2, 2]),
            (np.hstack([X0, Y0]), [360, 360, 0, 0, 360, 360, 0, 0], [4, 2, 2]),
        ):
            dii = DiffImbalance(
                data_A=data_A,
                data_B=Ytau,
                periods_A=periods_A,
                periods_B=[360, 360, 360, 0, 0, 0],
                params_groups=groups,
                seed=1,
                discard_close_ind=2,
                **options,
            )
            dii.train()
            imbs.append(float(dii.return_final_dii()))
        return imbs

    kwargs = dict(
        cause_variables=cause,
        effect_variables=effect,
        time_lags=[tau],
        embedding_dim_present=emb_present,
        embedding_dim_future=emb_future,
        embedding_time=emb_time,
        effect_params_groups=[2, 2],
        **options,
    )
    # the first sample time leaves room for the longer of the two time-delay embeddings
    t_first = (emb_future - 1) * emb_time

    # time series: 150 samples every 6 time steps; discard_close_ind is in time steps
    series = traj[: t_first + 6 * 149 + tau + 1]
    g = CausalGraph(time_series=series, periods=periods, standardize=False, seed=1)
    results = g.return_diff_imbalance_gain(
        num_samples=150, discard_close_ind=12, **kwargs
    )
    windows = np.stack(
        [series[t - t_first : t + tau + 1] for t in t_first + 6 * np.arange(150)]
    )
    assert results.imbs_final[0] == pytest.approx(expected(windows, t_first), abs=1e-12)

    # ensemble of trajectories: one sample per trajectory; discard_close_ind is in samples
    ensemble = traj[:990].reshape(90, 11, 6)
    g = CausalGraph(
        time_series_ensemble=ensemble, periods=periods, standardize=False, seed=1
    )
    results = g.return_diff_imbalance_gain(discard_close_ind=2, **kwargs)
    assert results.imbs_final[0] == pytest.approx(
        expected(ensemble, t_first), abs=1e-12
    )

    # the weights saved during the training are not left over from a previous call
    g.return_diff_imbalance_gain(save_weights_train=True, **kwargs)
    assert g.weights_training_gain.shape == (1, 2, 11, 3)
    g.return_diff_imbalance_gain(**kwargs)
    assert g.weights_training_gain is None


@pytest.mark.skipif(sys.version_info < (3, 9), reason="Requires python>=3.9")
def test_CausalGraph_imbalance_gain_conditioning_time():
    """Test the times of the conditioning set and the default embedding of the future for each of them."""
    from dadapy import CausalGraph, DiffImbalance  # noqa: E402

    traj = np.load(filename)
    cause, effect, conditioning = [0], [3], [1, 2]
    emb_present, emb_time, tau = 2, 2, 7
    options = dict(k=5, num_epochs=10)

    def embed(variables, times, emb_dim):
        # columns ordered by variable and then by time-delay component
        return np.column_stack(
            [traj[times - emb_time * i, v] for v in variables for i in range(emb_dim)]
        )

    def compare(conditioning_time, emb_future, emb_future_used):
        # 150 samples every 6 time steps, the first one after the longer of the two time-delay embeddings
        t_first = (max(emb_present, emb_future_used) - 1) * emb_time
        t0s = t_first + 6 * np.arange(150)
        g = CausalGraph(
            time_series=traj[: t0s[-1] + tau + 1], standardize=False, seed=1
        )
        results = g.return_diff_imbalance_gain(
            cause_variables=cause,
            effect_variables=effect,
            conditioning_variables=conditioning,
            conditioning_time=conditioning_time,
            time_lags=[tau],
            num_samples=150,
            embedding_dim_present=emb_present,
            embedding_dim_future=emb_future,
            embedding_time=emb_time,
            **options,
        )
        # baseline (Y, Z) -> Y(tau) and joint space (X(0), Y, Z) -> Y(tau), with Y and Z at t=0 or at t=tau-1
        t_conditioning = t0s + (tau - 1 if conditioning_time == "tau-1" else 0)
        X0 = embed(cause, t0s, emb_present)
        YZ = embed(effect + conditioning, t_conditioning, emb_present)
        Ytau = embed(effect, t0s + tau, emb_future_used)
        imbs = []
        for data_A, groups in ((YZ, [2, 4]), (np.hstack([X0, YZ]), [2, 2, 4])):
            dii = DiffImbalance(
                data_A=data_A, data_B=Ytau, params_groups=groups, seed=1, **options
            )
            dii.train()
            imbs.append(float(dii.return_final_dii()))
        assert results.imbs_final[0] == pytest.approx(imbs, abs=1e-12)
        return imbs

    # by default Y(tau) is embedded as the present with "present", and is not embedded with "tau-1"
    imbs_present = compare("present", None, emb_present)
    imbs_tau_minus_1 = compare("tau-1", None, 1)
    # an embedding of the future given explicitly is used with both conditioning times
    assert compare("present", 3, 3)[0] != pytest.approx(imbs_present[0])
    assert compare("tau-1", 3, 3)[0] != pytest.approx(imbs_tau_minus_1[0])
    assert compare("tau-1", emb_present, emb_present)[0] != pytest.approx(
        imbs_tau_minus_1[0]
    )
