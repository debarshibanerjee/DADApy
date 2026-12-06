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
