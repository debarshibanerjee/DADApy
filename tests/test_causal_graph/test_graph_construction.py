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

"""Module for testing methods of the CausalGraph class."""

import os

import numpy as np
import pytest
from jax import config

config.update("jax_platform_name", "cpu")
filename = os.path.join(os.path.split(__file__)[0], "../rosslers_xtoy_trajectory.npy")


def test_CausalGraph_optimization():
    """Test CausalGraph optimization function."""
    from dadapy import CausalGraph  # noqa: E402

    # generate test data
    traj = np.load(filename)

    expected_weights = [0.4423, 0.46, 0.3371, 0.4362, 0.3505, 0.3866]
    expected_imbs_last_epoch = [0.3189, 0.3706, 0.4485, 0.3384, 0.3644, 0.5043]

    # train the DII
    num_samples = 50
    num_epochs = 10
    batches_per_epoch = 1
    k = 5
    time_lags = [5]  # time lags tested

    g = CausalGraph(time_series=traj, seed=0)  # object of the class CausalGraph

    weights_final, imbs_training, _ = g.optimize_present_to_future(
        time_lags=time_lags,
        num_samples=num_samples,
        target_variables="all",
        save_weights_train=False,
        embedding_dim_present=1,
        embedding_dim_future=1,
        embedding_time=1,
        num_epochs=num_epochs,
        batches_per_epoch=batches_per_epoch,
        l1_strength=0.0,
        point_adapt_lambda=True,
        k=k,
        lambda_factor=0.1,
        params_init=None,
        optimizer_name="adam",
        learning_rate=1e-2,
        learning_rate_decay="cos",
        compute_imb_final=False,
        discard_close_ind=0,
    )

    # the DII is invariant under a sign change of each weight
    assert np.abs(weights_final[:, 0, 0]) == pytest.approx(expected_weights, abs=0.01)
    assert imbs_training[:, 0, -1] == pytest.approx(expected_imbs_last_epoch, abs=0.01)


def test_CausalGraph_periods_standardization():
    """Test that the periodic variables are not rescaled by the standardization, whatever their wrapping."""
    import warnings  # noqa: E402

    from dadapy import CausalGraph  # noqa: E402

    # two coupled phases in degrees (the second follows the first) and a nonperiodic variable
    rng = np.random.default_rng(0)
    n_times = 2000
    series = np.zeros((n_times, 3))
    for t in range(1, n_times):
        series[t, 0] = series[t - 1, 0] + 20 + 10 * rng.standard_normal()
        series[t, 1] = (
            series[t - 1, 1]
            + 20
            + 30 * np.sin(np.deg2rad(series[t - 1, 0] - series[t - 1, 1]))
            + 5 * rng.standard_normal()
        )
        series[t, 2] = 0.8 * series[t - 1, 2] + rng.standard_normal()
    series[:, :2] = np.mod(series[:, :2], 360.0)
    periods = np.array([360.0, 360.0, 0.0])
    std = np.std(series, ddof=1, axis=0)

    kwargs = dict(
        time_lags=[1],
        num_samples=200,
        target_variables="all",
        save_weights_train=False,
        num_epochs=10,
        k=5,
    )
    # variables standardized by the class: only the nonperiodic one is divided by its standard deviation
    g = CausalGraph(time_series=series, periods=periods, seed=0)
    assert g.periods == pytest.approx(periods)
    assert np.all(g.time_series[:, :2] == series[:, :2])
    assert g.time_series[:, 2] == pytest.approx(series[:, 2] / std[2])
    # a NumPy boolean is read as a Python one
    g_numpy = CausalGraph(time_series=series, periods=periods, standardize=np.True_)
    assert np.all(g_numpy.time_series == g.time_series)
    weights, imbs, _ = g.optimize_present_to_future(**kwargs)

    # same variables, with the nonperiodic one standardized by hand: no warning
    by_hand = series / np.array([1.0, 1.0, std[2]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g_ref = CausalGraph(
            time_series=by_hand, periods=periods, standardize=False, seed=0
        )
    weights_ref, imbs_ref, _ = g_ref.optimize_present_to_future(**kwargs)
    assert weights == pytest.approx(weights_ref, abs=1e-6)
    assert imbs == pytest.approx(imbs_ref, abs=1e-6)

    # same angles wrapped in [-180, 180) instead of [0, 360): same result
    wrapped = series.copy()
    wrapped[:, :2] = np.mod(wrapped[:, :2] + 180.0, 360.0) - 180.0
    assert np.std(wrapped[:, 0], ddof=1) != pytest.approx(std[0], rel=1e-3)
    g_wrapped = CausalGraph(time_series=wrapped, periods=periods, seed=0)
    weights_wrapped, imbs_wrapped, _ = g_wrapped.optimize_present_to_future(**kwargs)
    assert weights_wrapped == pytest.approx(weights, abs=1e-6)
    assert imbs_wrapped == pytest.approx(imbs, abs=1e-6)

    # ensemble of trajectories: same standardization, over all trajectories and times
    ensemble = series.reshape(20, 100, 3)
    g_ensemble = CausalGraph(time_series_ensemble=ensemble, periods=periods, seed=0)
    assert np.all(g_ensemble.time_series_ensemble[:, :, :2] == ensemble[:, :, :2])
    assert g_ensemble.time_series_ensemble[:, :, 2] == pytest.approx(
        ensemble[:, :, 2] / std[2]
    )
    assert np.shares_memory(ensemble, series)  # the check below covers both inputs

    # the input arrays are not modified; a nonperiodic variable that is not standardized raises a warning
    assert periods == pytest.approx([360.0, 360.0, 0.0])
    assert series[:, 2] == pytest.approx(by_hand[:, 2] * std[2])
    with pytest.warns(UserWarning, match="not standardized"):
        g_raw = CausalGraph(time_series=series, periods=periods, standardize=False)
    assert g_raw.periods == pytest.approx(periods)


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_CausalGraph_graph_pipeline():
    """Test the adjacency matrix, the communities and the (refined) community graph against the true links."""
    import matplotlib.pyplot as plt  # noqa: E402

    from dadapy import CausalGraph  # noqa: E402

    plt.switch_backend("Agg")  # the graphs are drawn, but not shown

    # deterministic dynamics: Ikeda map x0 <-> x1 (community A), driving x0 -> x2 (B), x2 -> x3 (C), and
    # x2 -> x4 together with a direct link x0 -> x4 (D)
    series = np.zeros((3100, 5))
    series[0, :2] = np.random.default_rng(0).uniform(-0.1, 0.1, 2)
    for t in range(1, len(series)):
        x0, x1, x2, x3, x4 = series[t - 1]
        phase = 0.4 - 6 / (1 + x0**2 + x1**2)
        series[t] = [
            1 + 0.9 * (x0 * np.cos(phase) - x1 * np.sin(phase)),
            0.9 * (x0 * np.sin(phase) + x1 * np.cos(phase)),
            0.5 * x2 + np.sin(2 * x0),
            0.5 * x3 + np.sin(2 * x2),
            0.3 * x4 + x2 + np.sin(2 * x0),
        ]
    g = CausalGraph(time_series=series[100:], seed=0)  # transient discarded
    options = dict(num_samples=300, num_epochs=200, learning_rate=0.05, k=5)

    # links X_i(0) -> X_j(1), adj[i, j] = 1
    weights = g.optimize_present_to_future(time_lags=[1], **options).weights_final
    adj = g.compute_adj_matrix(weights, threshold=0.1)
    assert np.all(
        adj
        == [
            [1, 1, 1, 0, 1],
            [1, 1, 0, 0, 0],
            [0, 0, 1, 1, 1],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
        ]
    )

    # communities A = {x0, x1} (level 0), B = {x2} (level 1), C = {x3} and D = {x4} (level 2); in the community
    # graph, A -> D is removed, as explained by A -> B -> D
    communities = g.find_communities(adj)
    assert communities == {(0, 0): [0, 1], (1, 1): [2], (2, 2): [3], (3, 2): [4]}
    graph = g.community_graph_visualization(communities, adj)
    assert set(graph.edges) == {("A", "B"), ("B", "C"), ("B", "D")}

    # refinement at tau=2: A -> C is not tested, as it has no link in adj...
    refine = g.find_direct_links_communities(
        adj, graph, communities, time_lags=[2], **options
    )
    assert list(refine.weights_final) == [("A", "D")]
    names, times = refine.communities_and_lags["A", "D"]
    assert list(names) == ["A", "D", "B"]
    assert list(times) == ["t=0", "t=tau-1", "t=tau-1"]
    # ...unless no adjacency matrix is given; then A -> D is found to be direct, and A -> C indirect
    refine = g.find_direct_links_communities(
        None, graph, communities, time_lags=[2], **options
    )
    refined_graph = g.community_graph_visualization(
        communities,
        adj,
        weights_refine=refine.weights_final,
        communities_and_lags=refine.communities_and_lags,
        threshold_refine=0.1,
    )
    assert set(refined_graph.edges) == {("A", "B"), ("B", "C"), ("B", "D"), ("A", "D")}
    plt.close("all")
