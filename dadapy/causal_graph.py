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

"""
The *causal_graph* module contains the *CausalGraph* class, which uses the *DiffImbalance* class to optimize the DII.

By default, JAX runs the code on GPU when one is available. A specific platform can be selected, before any
JAX computation, with the command
    jax.config.update('jax_platforms', 'cpu')  # set 'cpu' or 'cuda'
or with the environment variable JAX_PLATFORMS=cpu.
"""

import itertools
import string
import warnings
from typing import NamedTuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from dadapy.diff_imbalance import DiffImbalance


def symbol_generator():
    """Generate the alphanumeric strings used to label the dynamical communities."""
    yield from string.ascii_uppercase
    for i in itertools.count(1):
        for c in string.ascii_uppercase:
            yield f"{c}{i}"


def _name_communities(community_dictionary, variable_names=None, verbose=True):
    """Name the communities with the strings of symbol_generator, in the order of the dictionary, and print the names.

    Args:
        community_dictionary (dict): dictionary with pairs (comm_id, level) as keys and lists containing the indices
            of the variables in each community as values (see the method 'find_communities').
        variable_names (np.ndarray(str)): array of shape (D,) containing the names of the D variables, printed
            instead of their indices. Default is None.
        verbose (bool): whether to print the names of the communities. Default is True.

    Returns:
        community_to_name (dict): name of each community, with the tuple of the indices of its variables as key.
        level_to_communities (dict): list of the communities (lists of variables) at each level, with the level as key.
    """
    community_to_name, level_to_communities = {}, {}
    if verbose:
        print("Conversion labels - communities:")
    for ((_, level), community), name in zip(
        community_dictionary.items(), symbol_generator()
    ):
        community_to_name[tuple(community)] = name
        level_to_communities.setdefault(level, []).append(community)
        if verbose:
            variables = (
                tuple(community)
                if variable_names is None
                else variable_names[list(community)]
            )
            print(
                f"Community {name} ({len(community)} variables, level {level}): {variables}"
            )
    return community_to_name, level_to_communities


def _print_outputs(outputs, note):
    """Print the shape and the meaning of the axes of the output arrays of a method, followed by a note.

    Args:
        outputs (dict): name of each output array, as key, and pair (array, list of the names of its axes), as value.
        note (str): text printed after the list of the arrays.
    """
    print("Output arrays (also accessible as attributes of the CausalGraph object):")
    for name, (array, axes) in outputs.items():
        print(f"- {name}: shape {array.shape} = ({', '.join(axes)})")
    print(note)


def _warn_if_negative(weights):
    """Warn that only the absolute values of the weights are used, if some weights are negative.

    Args:
        weights (iterable): arrays of weights.
    """
    if any((np.asarray(w) < 0).any() for w in weights):
        warnings.warn(
            "Some weights are negative: since the DII is invariant under a sign change of each weight, only "
            + "their absolute values are considered.",
            stacklevel=3,
        )


def _warn_if_leakage(time_lags, last_times_A, shifts_B):
    """Warn about the time lags tau for which space B has frames at times <= the last time of space A.

    Args:
        time_lags (list(int), np.ndarray(int)): time lags tau.
        last_times_A (int, np.ndarray(int)): last time of the frames of space A, for each time lag.
        shifts_B (np.ndarray(int)): time shifts of the frames of space B with respect to tau.
    """
    time_lags = np.asarray(time_lags)
    leaking = time_lags[time_lags + np.min(shifts_B) <= last_times_A]
    if leaking.size > 0:
        warnings.warn(
            f"Time lags {leaking.tolist()}: the future space B has frames at times earlier than or equal to "
            + "frames of space A (leakage between future and present). The first frame of space B, at time "
            + "tau - (embedding_dim_future - 1) * embedding_time, should follow the last frame of space A.",
            stacklevel=3,
        )


# OUTPUTS OF THE METHODS: named tuples, whose fields are accessed by name or by unpacking, as tuples
# ----------------------------------------------------------------------------------------------


class PresentToFutureResults(NamedTuple):
    """Output of the method 'optimize_present_to_future' of the CausalGraph class (see its 'Returns' section)."""

    weights_final: np.ndarray
    imbs_training: np.ndarray
    imbs_final: np.ndarray | None


class ImbalanceGainResults(NamedTuple):
    """Output of the method 'return_diff_imbalance_gain' of the CausalGraph class (see its 'Returns' section)."""

    imbalance_gains: np.ndarray
    weights_final: np.ndarray
    imbs_training: np.ndarray
    imbs_final: np.ndarray


class DirectLinksResults(NamedTuple):
    """Output of the method 'find_direct_links_communities' of the CausalGraph class (see its 'Returns' section)."""

    weights_final: dict
    communities_and_lags: dict
    imbs_training: dict
    imbs_final: dict


class CausalGraph:
    """Constructs a community causal graph where variables are grouped into single nodes.

    Attributes:
        time_series (np.array(float)): array of shape (N_times,D), where N_times is the length of
            trajectory and D is the number of dynamical variables. The sampling time is supposed to
            be constant along the trajectory and for all the variables.
        time_series_ensemble (np.array(float)): array of shape (N_trajs,N_times,D) containing N_trajs
            independent trajectories of the same dynamical process, sampled at the same N_times times; read
            only when time_series is None. Each trajectory provides one sample, taken at the same time t=0 for
            all the trajectories: t=0 is the first time along axis=1 or, if time-delay embeddings are employed,
            the time (max(embedding_dim_present, embedding_dim_future) - 1) * embedding_time, so that the
            embedding times before t=0 are available.
        periods (np.ndarray(float)): array of shape (D,) containing the periods of the dynamical variables,
            in the units of the input time series. The default is None, which means that the variables are
            treated as nonperiodic. If not all variables are periodic, the entries of the nonperiodic ones
            should be set to 0.
        standardize (bool): whether to standardize each of the nonperiodic variables, dividing by its standard
            deviation along the trajectory (or over all trajectories and times, for time_series_ensemble).
            The periodic variables are not rescaled, since the standard deviation of an angle depends on how its
            values are wrapped: provide them in units comparable to the standardized variables (e.g. radians).
            Default is True.
        seed (int): seed of JAX random generator.
    """

    def __init__(
        self,
        time_series=None,
        time_series_ensemble=None,
        periods=None,
        standardize=True,
        seed=0,
    ):
        """Initialise the CausalGraph object."""
        self.time_series = time_series
        self.time_series_ensemble = time_series_ensemble
        self.standardize = standardize
        self.num_variables, self.periods = self._check_and_initialize_args(periods)
        self.seed = seed

        # outputs
        self.imbs_training = None
        self.weights_training = None
        self.weights_final = None
        self.imbs_final = None
        self.adj_matrix = None
        self.community_dictionary = None

        # outputs for Imbalance Gain
        self.imbalance_gains = None
        self.weights_final_gain = None
        self.weights_training_gain = None
        self.imbs_training_gain = None
        self.imbs_final_gain = None

        # outputs for graph refinement (direct vs indirect links beteween communities)
        self.weights_final_refine = None
        self.communities_and_lags_refine = None
        self.imbs_training_refine = None
        self.imbs_final_refine = None

    def _check_and_initialize_args(self, periods):
        """Check input arguments to constructor of CausalGraph object."""
        if self.time_series is not None:
            if self.time_series_ensemble is not None:
                warnings.warn(
                    "You passed both 'time_series' and 'time_series_ensemble'; the latter will be ignored.",
                    stacklevel=2,
                )
                self.time_series_ensemble = None
            assert (
                self.time_series.ndim == 2
            ), f"'time_series' has shape {self.time_series.shape}, while the expected shape is (N_times, D)."
            data = self.time_series
        else:
            assert (
                self.time_series_ensemble is not None
            ), "Provide either 'time_series' or 'time_series_ensemble' to initialize the CausalGraph class."
            assert self.time_series_ensemble.ndim == 3, (
                f"'time_series_ensemble' has shape {self.time_series_ensemble.shape}, while the expected "
                + "shape is (N_trajs, N_times, D)."
            )
            data = self.time_series_ensemble
        num_variables = data.shape[-1]
        if periods is not None:
            periods = np.ones(num_variables) * np.array(periods)

        # standard deviation of each variable along the time series (or over all trajectories and times)
        std = np.std(data.reshape(-1, num_variables), ddof=1, axis=0)
        # the periodic variables are not rescaled: the standard deviation of an angle depends on how it is wrapped
        if periods is not None:
            std[periods > 0] = 1
        if self.standardize:
            # not in place, so that the input array is not modified
            if self.time_series is not None:
                self.time_series = self.time_series / std
            else:
                self.time_series_ensemble = self.time_series_ensemble / std
        elif not np.allclose(
            std, 1, rtol=1e-2
        ):  # tolerance: e.g. data standardized with ddof=0
            warnings.warn(
                "The nonperiodic variables of the input time series are not standardized.",
                stacklevel=2,
            )
        return num_variables, periods

    def _select_times(
        self,
        num_samples,
        time_lags,
        time_lag_max,
        embedding_dim_present,
        embedding_dim_future,
        embedding_time,
        discard_close_ind,
    ):
        """Select the times t=0 at which the samples in the present space are taken.

        The first selectable time is t_first = (max(embedding_dim_present, embedding_dim_future) - 1) *
        embedding_time, so that the times before t=0 needed by the time-delay embeddings are available. Along
        'time_series', the num_samples times are uniformly spaced by an integer number of time steps, starting
        from t_first; the unused times at the end of the allowed range are reported with a print.

        Args:
            num_samples (int): number of times selected along the time series; if None, all the available times
                are used. Ignored if the data are provided through 'time_series_ensemble', where the samples are the
                N_trajs trajectories.
            time_lags, time_lag_max, embedding_dim_present, embedding_dim_future, embedding_time, discard_close_ind:
                see the method 'optimize_present_to_future'.

        Returns:
            t0s (np.ndarray(int) or int): array of shape (num_samples,) containing the times selected along
                'time_series' or, for 'time_series_ensemble', the single time (along axis=1) at which all the
                trajectories are sampled.
            discard_close_samples (int): discard_close_ind converted into a distance between sample indices,
                as required by the DiffImbalance class (unchanged for 'time_series_ensemble').
        """
        if time_lag_max is None:
            time_lag_max = max(time_lags)
        assert time_lag_max >= max(time_lags), "time_lag_max < max(time_lags)."
        t_first = (
            max(embedding_dim_present, embedding_dim_future) - 1
        ) * embedding_time
        if self.time_series is not None:
            n_times = self.time_series.shape[0]
            t_last = (
                n_times - time_lag_max - 1
            )  # last time t=0 for which t=time_lag_max is available
            if num_samples is None:
                num_samples = t_last - t_first + 1
                warnings.warn(
                    f"You didn't set num_samples: num_samples is set automatically to {num_samples}, using all the "
                    + f"available times (from t={t_first} to t={t_last}).",
                    stacklevel=3,
                )
            assert 2 <= num_samples <= t_last - t_first + 1, (
                f"Cannot extract {num_samples} samples from a time series of length {n_times}, with maximum "
                + f"time lag {time_lag_max} and {t_first} initial times reserved for the time-delay "
                + f"embeddings. Choose a value of num_samples between 2 and {t_last - t_first + 1}."
            )
            step = (t_last - t_first) // (num_samples - 1)
            t0s = t_first + step * np.arange(num_samples)
            if t0s[-1] < t_last:
                print(
                    f"The {num_samples} samples are taken every {step} time steps, at t={t0s[0]}, {t0s[1]}, ..., "
                    + f"{t0s[-1]}; the possible times range from t={t_first} to t={t_last} "
                    + f"(N_times - {time_lag_max} - 1), so the last {t_last - t0s[-1]} are not used."
                )
            # samples m positions apart are m * step time steps apart
            return t0s, discard_close_ind // step
        if num_samples is not None:
            warnings.warn(
                "Argument 'num_samples' will be ignored, as the samples are the trajectories in "
                + "'time_series_ensemble'. To suppress this warning, do not set 'num_samples'.",
                stacklevel=3,
            )
        n_times = self.time_series_ensemble.shape[1]
        assert t_first + time_lag_max < n_times, (
            f"The trajectories in 'time_series_ensemble' have {n_times} times, while the maximum time lag "
            + f"({time_lag_max}) and the time-delay embeddings require at least {t_first + time_lag_max + 1}."
        )
        return t_first, discard_close_ind

    def _extract_samples(self, t0s, time_shifts, variables):
        """Extract the samples of some variables at the times t0s + time_shifts.

        Args:
            t0s (np.ndarray(int) or int): times t=0 returned by the method '_select_times'.
            time_shifts (np.ndarray(int)): array of shape (n_shifts,) containing the time shifts with respect
                to t=0 (e.g. tau, tau-1, ... for time-delay embeddings in the future).
            variables (list(int), np.ndarray(int)): indices of the extracted variables.

        Returns:
            samples (np.ndarray(float)): array of shape (num_samples, n_variables * n_shifts), with columns
                ordered as (variable_1, shift_1), (variable_1, shift_2), ..., (variable_2, shift_1), ...
        """
        if self.time_series is not None:
            samples = self.time_series[
                np.add.outer(t0s, time_shifts)
            ]  # has shape (num_samples, n_shifts, D)
        else:
            samples = self.time_series_ensemble[
                :, t0s + time_shifts
            ]  # has shape (N_trajs, n_shifts, D)
        samples = np.transpose(
            samples[:, :, variables], axes=[0, 2, 1]
        )  # convert to shape (num_samples, n_variables, n_shifts)
        return samples.reshape((samples.shape[0], -1))

    def _optimize_dii(
        self, t0s, blocks_A, block_B, bar_label, compute_imb_final, **dii_kwargs
    ):
        """Optimize the DII from space A to space B, both made of blocks of variables at given time shifts.

        The columns of each block (variables, time_shifts) are the variables at the times t0s + time_shifts, ordered
        as in the method '_extract_samples'; space A is the concatenation of the blocks in blocks_A. The weights are
        shared according to the argument 'params_groups' of the DiffImbalance class, and the seed is the one of the
        CausalGraph object.

        Args:
            t0s (np.ndarray(int) or int): times t=0 returned by the method '_select_times'.
            blocks_A (list(tuple)): blocks (variables, time_shifts) of space A; a block (variables, time_shifts,
                permutation) has its samples reordered by the array of indices 'permutation'.
            block_B (tuple): block (variables, time_shifts) of space B.
            bar_label (str): label on the tqdm training bar.
            compute_imb_final (bool): whether to compute the final DII over the full data set.
            **dii_kwargs: other arguments of the DiffImbalance class (num_epochs, params_groups, ...).

        Returns:
            weights_training (np.ndarray(float)): array of shape (num_epochs+1, n_params), weights during training.
            imbs_training (np.ndarray(float)): array of shape (num_epochs+1,), DII during training.
            weights_final (np.ndarray(float)): array of shape (n_params,), final weights.
            imb_final (float): final DII over the full data set, None if compute_imb_final is False.
        """

        def extract(variables, time_shifts, permutation=None):
            samples = self._extract_samples(t0s, np.asarray(time_shifts), variables)
            if permutation is not None:  # the samples of this block in another order
                samples = samples[permutation]
            if self.periods is None:
                return samples, None
            return samples, np.repeat(self.periods[variables], len(time_shifts))

        data_A, periods_A = zip(*(extract(*block) for block in blocks_A))
        data_B, periods_B = extract(*block_B)
        dii = DiffImbalance(
            data_A=np.concatenate(data_A, axis=1),
            data_B=data_B,
            periods_A=None if self.periods is None else np.concatenate(periods_A),
            periods_B=periods_B,
            seed=self.seed,
            **dii_kwargs,
        )
        weights_training, imbs_training = dii.train(bar_label=bar_label)
        imb_final = dii.return_final_dii() if compute_imb_final else None
        return weights_training, imbs_training, np.asarray(dii.params_final), imb_final

    def optimize_present_to_future(  # noqa: C901
        self,
        time_lags,
        num_samples=None,
        time_lag_max=None,
        embedding_dim_present=1,
        embedding_dim_future=1,
        embedding_time=1,
        share_embedding_weights=False,
        target_variables="all",
        save_weights_train=False,
        num_epochs=200,
        batches_per_epoch=1,
        track_full_loss=False,
        l1_strength=0.0,
        point_adapt_lambda=True,
        k=1,
        lambda_factor=0.1,
        params_init=None,
        optimizer_name="adam",
        learning_rate=1e-2,
        learning_rate_decay=None,
        learning_rate_final=None,
        compute_imb_final=False,
        discard_close_ind=0,
        num_epochs_average=1,
    ):
        """Optimize the DII iteratively from the full space in the present to a target space in the future.

        Argument 'num_samples' is read only when data are provided to the CausalGraph object through the argument
        'time_series'; with 'time_series_ensemble', the samples are the N_trajs trajectories.

        Args:
            time_lags (list(int), np.ndarray(int)): tested time lags between 'present' and 'future'.
            num_samples (int): number of samples harvested from the full time series at uniformly spaced times,
                interpreted as independent initial conditions of the same dynamical process. Default is None, for
                which all the available times are used (with a warning). Ignored if the data are provided through
                'time_series_ensemble'.
            time_lag_max (int): largest time lag considered when selecting the samples, which depend on it. Meant for
                time lags computed in separate runs (e.g. parallel jobs), which use the same samples if they have the
                same time_lag_max. Default is None, for which it is max(time_lags).
            embedding_dim_present (int): dimension of the time-delay embedding vectors built in the present
                space (t=0, t=-1, ...). Default is 1, which means the time-delay embeddings are not employed.
            embedding_dim_future (int): dimension of the time-delay embedding vectors built in the space of
                the target variable (t=tau, t=tau-1, ...). Default is 1.
            embedding_time (int): lag between consecutive samples in the time-delay embedding vectors of each
                variable.  Default is 1.
            share_embedding_weights (bool): whether all the time-delay components of each variable in the present
                space (t=0, t=-1, ...) share the same weight, so that a single weight per variable is optimized.
                Read only if embedding_dim_present > 1. Default is False.
            target_variables (str or list(int), np.array(int)): list or np.array of the target variables
                defining the distance space in the future. Default is "all", for which the optimization is
                iterated over all variables as target.
            save_weights_train (bool): whether to save or not the weights during training, rather than only the final
                weights. If True, weights are saved in the attribute 'weights_training' of the CausalGraph object,
                which is an array of shape (n_target_variables, n_time_lags, num_epochs+1, D), or
                (n_target_variables, n_time_lags, num_epochs+1, D, embedding_dim_present) if embedding_dim_present > 1
                and share_embedding_weights is False. Default is False.
            num_epochs (int): number of training epochs. Default is 200.
            batches_per_epoch (int): number of minibatches. Each weight update is carried out by computing the DII
                gradient over n_points // batches_per_epoch points, where n_points is num_samples (or N_trajs, for
                'time_series_ensemble'). If n_points is not a multiple of batches_per_epoch, the last
                (n_points % batches_per_epoch) points are discarded, with a warning. Default is 1, which means that
                the gradient is computed over all the available points (batch GD).
            track_full_loss (bool): whether to compute the training DII on the full data set at each training epoch,
                if minibatches are used (batches_per_epoch > 1). This can be computationally demanding for large
                data sets, but helps monitoring the convergence of the DII, as its calculation on small minibatches
                may be affected by large fluctuations. Default is False.
            l1_strength (float): strength of the L1 regularization (LASSO) term, currently supported only with
                optimizer_name='sgd' (if 'adam' is set, the optimizer is changed to 'sgd' with a warning).
                Default is 0.
            point_adapt_lambda (bool): whether to use a global smoothing parameter lambda for the c_ij coefficients
                in the DII (if False), or a different parameter for each point (if True). Default is True.
            k (int): distance rank of neighbors used to set lambda. Ranks are defined starting from 1. If
                batches_per_epoch > 1, neighbors are recomputed within each mini-batch. Default is 1.
            lambda_factor (float): factor defining the scale of lambda. Default is 0.1.
            params_init (np.array(float), jnp.array(float)): array of shape (n_params,) containing the initial
                values of the scaling weights to be optimized, where n_params = D * embedding_dim_present, or
                n_params = D if share_embedding_weights is True. If None, the initial weights are all equal, with unit
                norm: [1, 1, ..., 1] / sqrt(n_params). The norm of the weights is kept fixed during the training.
            optimizer_name (str): name of the optimizer, calling the Optax library. Possible choices are 'adam'
                (default) and 'sgd'. If l1_strength is not 0, only 'sgd' is supported. See
                https://optax.readthedocs.io/en/latest/api/optimizers.html for additional details.
            learning_rate (float): value of the learning rate. Default is 1e-2.
            learning_rate_decay (str): schedule to damp the learning rate to zero (or to learning_rate_final, if not
                None) starting from the value provided with the attribute learning_rate. The available schedules are:
                cosine decay ("cos"), or constant learning rate (None). Default is None (constant learning rate).
            learning_rate_final (float): final value of the learning rate when the "cos" decay schedule is applied.
                Default is None, for which the learning rate is damped to zero. If learning_rate_decay=None, this
                argument is ignored.
            compute_imb_final (bool): whether to compute the final DII over the full data set (see the method
                'return_final_dii' of the DiffImbalance class). Default is False.
            discard_close_ind (int): defines the "close" samples, which are known to be significantly correlated.
                With 'time_series', it is a number of time steps of the time series (a common choice is its
                autocorrelation time): the pairs of samples taken at times t_i and t_j with
                |t_i - t_j| <= discard_close_ind are discarded both during the training and when computing the
                final DII (see the argument 'discard_close_ind' of the DiffImbalance class). With
                'time_series_ensemble', the pairs of trajectories (i, j) along axis=0 with |i - j| <= discard_close_ind
                are discarded, and the value is usually 0 for independent trajectories. Default is 0, for which no
                pairs are discarded.
            num_epochs_average (int): number of final training epochs over which the (signed) weights are averaged
                to define the final weights, so that the weights oscillating around zero at convergence are
                suppressed (see the argument 'num_epochs_average' of the DiffImbalance class). Meaningful with a
                constant learning rate (learning_rate_decay=None). Default is 1 (weights at the end of the training).

        Returns:
            results (PresentToFutureResults): named tuple with the fields below, which can be accessed by name (e.g.
                results.weights_final) or unpacked as weights_final, imbs_training, imbs_final = results.
            weights_final (np.array(float)): array of shape (n_target_variables, n_time_lags, D) containing the
                D final scaling weights for each optimization, where D is the number of variables in the time series.
                If embedding_dim_present > 1 and share_embedding_weights is False, the shape is
                (n_target_variables, n_time_lags, D, embedding_dim_present). Since the DII is invariant under a sign
                change of each weight, only the absolute values of the weights are meaningful.
                Also accessible as attribute of the CausalGraph object.
            imbs_training (np.array(float)): array of shape (n_target_variables, n_time_lags, num_epochs+1)
                containing the DII during the trainings. Also accessible as attribute of the CausalGraph object.
            imbs_final (np.array(float)): array of shape (n_target_variables, n_time_lags) containing the DII at
                the end of each training computed over the full data set. If 'compute_imb_final' is False, imbs_final
                is set to None. Also accessible as attribute of the CausalGraph object.
        """
        t0s, discard_close_samples = self._select_times(
            num_samples,
            time_lags,
            time_lag_max,
            embedding_dim_present,
            embedding_dim_future,
            embedding_time,
            discard_close_ind,
        )
        # present space: all variables at times t=0, -1, ... (time-delay embeddings); future space: target variable
        # at times t=tau, tau-1, ...
        block_present = (
            np.arange(self.num_variables),
            -embedding_time * np.arange(embedding_dim_present),
        )
        shifts_future = -embedding_time * np.arange(embedding_dim_future)
        _warn_if_leakage(time_lags, 0, shifts_future)  # last time of space A: t=0

        if isinstance(target_variables, str) and target_variables == "all":
            target_variables = np.arange(self.num_variables)

        # shape of the weights of each optimization: one weight per variable and time-delay component, or one
        # weight per variable if its time-delay components share the same weight (adjacent columns in space A)
        params_groups = None
        weights_shape = (self.num_variables,)
        if embedding_dim_present > 1:
            if share_embedding_weights:
                params_groups = [embedding_dim_present] * self.num_variables
            else:
                weights_shape = (self.num_variables, embedding_dim_present)

        # initialize output variables
        imbs_training = np.zeros(
            (len(target_variables), len(time_lags), num_epochs + 1)
        )
        weights_final = np.zeros(
            (len(target_variables), len(time_lags)) + weights_shape
        )
        if save_weights_train:
            weights_training = np.zeros(
                (len(target_variables), len(time_lags), num_epochs + 1) + weights_shape
            )
        imbs_final = None
        if compute_imb_final:
            imbs_final = np.zeros((len(target_variables), len(time_lags)))

        # arguments of the DiffImbalance class shared by all the optimizations
        dii_kwargs = dict(
            num_epochs=num_epochs,
            batches_per_epoch=batches_per_epoch,
            track_full_loss=track_full_loss,
            l1_strength=l1_strength,
            point_adapt_lambda=point_adapt_lambda,
            k=k,
            lambda_factor=lambda_factor,
            params_init=params_init,
            params_groups=params_groups,
            optimizer_name=optimizer_name,
            learning_rate=learning_rate,
            learning_rate_decay=learning_rate_decay,
            learning_rate_final=learning_rate_final,
            discard_close_ind=discard_close_samples,
            num_epochs_average=num_epochs_average,
        )

        # loop over target variables and time lags
        for i_var, target_var in enumerate(target_variables):
            for j_tau, tau in enumerate(time_lags):
                w_train, imbs_training[i_var, j_tau], w_final, imb = self._optimize_dii(
                    t0s,
                    [block_present],
                    ([target_var], tau + shifts_future),
                    bar_label=f"target_var={target_var}, tau={tau}",
                    compute_imb_final=compute_imb_final,
                    **dii_kwargs,
                )
                weights_final[i_var, j_tau] = w_final.reshape(weights_shape)
                if compute_imb_final:
                    imbs_final[i_var, j_tau] = imb
                if save_weights_train:
                    weights_training[i_var, j_tau] = w_train.reshape(
                        (num_epochs + 1,) + weights_shape
                    )

        self.weights_final = weights_final
        self.imbs_training = imbs_training
        self.weights_training = None  # not left over from a previous call
        if save_weights_train:
            self.weights_training = weights_training
        self.imbs_final = imbs_final

        # recall the meaning of the axes of the output arrays
        axes_weights = ["variable in the present"] + (
            ["time-delay component (t=0, -embedding_time, ...)"]
            if len(weights_shape) == 2
            else []
        )
        outputs = {
            "weights_final": (
                weights_final,
                ["target variable", "time lag"] + axes_weights,
            ),
            "imbs_training": (imbs_training, ["target variable", "time lag", "epoch"]),
        }
        if save_weights_train:
            outputs["weights_training"] = (
                weights_training,
                ["target variable", "time lag", "epoch"] + axes_weights,
            )
        if compute_imb_final:
            outputs["imbs_final"] = (imbs_final, ["target variable", "time lag"])
        _print_outputs(
            outputs,
            "The axes 'target variable' and 'time lag' follow the order of 'target_variables' and 'time_lags'; "
            + "epoch 0 corresponds to the initial weights.",
        )
        return PresentToFutureResults(weights_final, imbs_training, imbs_final)

    def return_diff_imbalance_gain(  # noqa: C901
        self,
        cause_variables,
        effect_variables,
        time_lags,
        conditioning_variables=None,
        conditioning_time="present",
        num_samples=None,
        time_lag_max=None,
        embedding_dim_present=1,
        embedding_dim_future=1,
        embedding_time=1,
        cause_params_groups=None,
        effect_params_groups=None,
        conditioning_params_groups=None,
        shuffle_cause_seed=None,
        save_weights_train=False,
        num_epochs=200,
        batches_per_epoch=1,
        track_full_loss=False,
        l1_strength=0.0,
        point_adapt_lambda=True,
        k=1,
        lambda_factor=0.1,
        params_init=None,
        optimizer_name="adam",
        learning_rate=1e-2,
        learning_rate_decay=None,
        learning_rate_final=None,
        discard_close_ind=0,
        num_epochs_average=1,
    ):
        """Compute the Imbalance Gain from the cause variables to the effect variables, using the DII.

        The Imbalance Gain (Del Tatto et al., PNAS 2024) quantifies how much the present of a putative cause X improves
        the prediction of the future of an effect Y, with respect to the present of Y alone:
            gain = (DII(Y(0) -> Y(tau)) - DII((X(0), Y(0)) -> Y(tau))) / DII(Y(0) -> Y(tau)),
        where the weights of X(0) and Y(0) in the joint space are optimized. The baseline DII(Y(0) -> Y(tau)) is
        optimized only if Y(0) has more than one weight, as a single weight does not change the DII. X(0) and Y(0)
        contain each variable at times t=0, -embedding_time, ..., and Y(tau) at times t=tau, tau-embedding_time, ...
        (time-delay embeddings); the samples are the same for all the time lags. Since the weights are optimized and
        scored on the same samples, a cause carrying no information can yield a small positive gain, which can be
        estimated by shuffling the cause among the samples (argument 'shuffle_cause_seed'); the gain can also be
        slightly negative.

        With conditioning variables Z, the conditioning set (Y, Z) replaces Y(0) in both spaces:
            gain = (DII((Y, Z) -> Y(tau)) - DII((X(0), Y, Z) -> Y(tau))) / DII((Y, Z) -> Y(tau)),
        with Y and Z taken at the times set by 'conditioning_time'. With conditioning_time="present", Y=Y(0) and Z=Z(0);
        with conditioning_time="tau-1", Y=Y(tau-1) and Z=Z(tau-1). Option conditioning_time="tau-1" is meant to test
        for a direct link X->Y given Z, as in the refinement step of the method 'find_direct_links_communities'.

        Args:
            cause_variables (list(int), np.ndarray(int)): indices of the variables of the putative cause X.
            effect_variables (list(int), np.ndarray(int)): indices of the variables of the effect Y.
            conditioning_variables (list(int), np.ndarray(int)): indices of the conditioning variables Z. The cause,
                effect and conditioning variables must be disjoint. Default is None (no conditioning variables).
            conditioning_time (str): times of the conditioning set (Y, Z): "present" for t=0, -embedding_time, ...,
                as X(0); "tau-1" for t=tau-1, tau-1-embedding_time, ... Default is "present".
            cause_params_groups (list(int)): number of consecutive columns of X(0) sharing each weight, with the
                columns ordered by variable and then by time-delay component; for example,
                [embedding_dim_present] * len(cause_variables) optimizes one weight per variable. Default is None, for
                which all the columns of X(0) share a single weight.
            effect_params_groups (list(int)): same as cause_params_groups, for Y in the conditioning set.
            conditioning_params_groups (list(int)): same as cause_params_groups, for Z.
            shuffle_cause_seed (int, list(int)): if not None, the samples of X(0) are assigned to the other samples in
                random order, drawn with numpy.random.default_rng(shuffle_cause_seed) and equal for all the time lags.
                The time-delay vector of each sample stays whole, and X(0) loses any relation with the other spaces:
                the result estimates the gain of a cause carrying no information. Default is None (no shuffling).
            save_weights_train (bool): whether to save the weights during the training in the attribute
                'weights_training_gain', of shape (n_time_lags, 2, num_epochs+1, n_weights). Default is False.
            params_init (np.ndarray(float)): array of shape (n_weights,) containing the initial weights of the joint
                space, ordered as cause, effect and conditioning groups, with n_weights the total number of groups. It
                is rescaled to unit norm, and the baseline starts from the weights of the effect and conditioning
                groups; a weight initialized to 0 is never updated. Default is None, for which the weights are all
                equal.
            embedding_dim_future (int): dimension of the time-delay embedding vectors of each variable in the future
                space Y(tau). Default is 1.
            time_lags, num_samples, time_lag_max, embedding_dim_present, embedding_time, discard_close_ind: see the
                method 'optimize_present_to_future'.
            num_epochs, batches_per_epoch, track_full_loss, num_epochs_average: see the method
                'optimize_present_to_future'.
            k, lambda_factor, point_adapt_lambda, l1_strength: see the method 'optimize_present_to_future'.
            optimizer_name, learning_rate, learning_rate_decay, learning_rate_final: see the method
                'optimize_present_to_future'.

        Returns:
            results (ImbalanceGainResults): named tuple with the fields below, which can be accessed by name (e.g.
                results.imbalance_gains) or unpacked as imbalance_gains, weights_final, imbs_training, imbs_final =
                results.
            imbalance_gains (np.ndarray(float)): array of shape (n_time_lags,) containing the Imbalance Gain for each
                time lag. Also accessible as attribute of the CausalGraph object.
            weights_final (np.ndarray(float)): array of shape (n_time_lags, 2, n_weights) containing the final weights
                of the baseline (index 0 along axis 1) and of the joint space (index 1), ordered as cause, effect and
                conditioning groups; the weights of the cause groups are 0 in the baseline. Also accessible as attribute
                'weights_final_gain'.
            imbs_training (np.ndarray(float)): array of shape (n_time_lags, 2, num_epochs+1) containing the DII of
                the baseline and of the joint space during the training (constant for a baseline that is not
                optimized). Also accessible as attribute 'imbs_training_gain'.
            imbs_final (np.ndarray(float)): array of shape (n_time_lags, 2) containing the final DII of the baseline
                and of the joint space, computed over the full data set. Also accessible as attribute
                'imbs_final_gain'.
        """
        # variables of X, Y and Z (if any)
        variables = [np.atleast_1d(cause_variables), np.atleast_1d(effect_variables)]
        if conditioning_variables is not None:
            variables.append(np.atleast_1d(conditioning_variables))
        all_variables = np.concatenate(variables)
        if len(np.unique(all_variables)) < len(all_variables):
            raise ValueError(
                "cause_variables, effect_variables and conditioning_variables must be disjoint."
            )
        if conditioning_time not in ("present", "tau-1"):
            raise ValueError('conditioning_time must be "present" or "tau-1".')
        t0s, discard_close_samples = self._select_times(
            num_samples,
            time_lags,
            time_lag_max,
            embedding_dim_present,
            embedding_dim_future,
            embedding_time,
            discard_close_ind,
        )

        # time shifts of X(0), and of Y and Z for conditioning_time="present": t=0, -embedding_time, ...; time shifts
        # of Y(tau) with respect to tau: t=tau, tau-embedding_time, ...
        shifts_present = -embedding_time * np.arange(embedding_dim_present)
        shifts_future = -embedding_time * np.arange(embedding_dim_future)
        # last time of space A: t=0, or t=tau-1 with the conditioning set at tau-1 (t=0 of X(0), if tau=0)
        last_times_A = np.maximum(np.asarray(time_lags) - 1, 0)
        _warn_if_leakage(
            time_lags,
            last_times_A if conditioning_time == "tau-1" else 0,
            shifts_future,
        )
        # weight groups of X, Y and Z (by default, a single weight for each of them), for the baseline (Y, Z) and for
        # the joint space (X, Y, Z)
        groups = [
            [len(v) * len(shifts_present)] if g is None else list(g)
            for v, g in zip(
                variables,
                [cause_params_groups, effect_params_groups, conditioning_params_groups],
            )
        ]
        groups_baseline = sum(groups[1:], [])
        groups_joint = groups[0] + groups_baseline
        n_weights = len(groups_joint)

        # initial weights with unit norm, for the baseline and for the joint space
        inits = [None, None]
        if params_init is not None:
            params_init = np.asarray(params_init, dtype=float)
            inits = [
                w / np.linalg.norm(w)
                for w in (params_init[len(groups[0]) :], params_init)
            ]
        dii_kwargs = dict(
            batches_per_epoch=batches_per_epoch,
            track_full_loss=track_full_loss,
            l1_strength=l1_strength,
            point_adapt_lambda=point_adapt_lambda,
            k=k,
            lambda_factor=lambda_factor,
            optimizer_name=optimizer_name,
            learning_rate=learning_rate,
            learning_rate_decay=learning_rate_decay,
            learning_rate_final=learning_rate_final,
            discard_close_ind=discard_close_samples,
        )
        # baseline (index 0) and joint space (index 1): label, index of the first block (X, Y, Z) of space A, weight
        # groups, initial weights and whether to optimize the weights (the baseline only if it has more than one)
        spaces = [
            ("baseline", 1, groups_baseline, inits[0], len(groups_baseline) > 1),
            ("joint space", 0, groups_joint, inits[1], True),
        ]

        # initialize output variables
        weights_final = np.zeros((len(time_lags), 2, n_weights))
        imbs_training = np.zeros((len(time_lags), 2, num_epochs + 1))
        imbs_final = np.zeros((len(time_lags), 2))
        if save_weights_train:
            weights_training = np.zeros((len(time_lags), 2, num_epochs + 1, n_weights))

        # control: the samples of X(0) in random order, the same for all the time lags
        permutation = None
        if shuffle_cause_seed is not None:
            num_samples_used = (
                len(t0s)
                if self.time_series is not None
                else len(self.time_series_ensemble)
            )
            permutation = np.random.default_rng(shuffle_cause_seed).permutation(
                num_samples_used
            )

        for j_tau, tau in enumerate(time_lags):
            # blocks X(0), Y, Z, with Y and Z at the times set by conditioning_time
            shift_conditioning = tau - 1 if conditioning_time == "tau-1" else 0
            blocks = [(variables[0], shifts_present, permutation)] + [
                (v, shifts_present + shift_conditioning) for v in variables[1:]
            ]
            for i_space, (label, i_first, groups_A, init, trained) in enumerate(spaces):
                w_train, imbs, w_final, imb = self._optimize_dii(
                    t0s,
                    blocks[i_first:],
                    (variables[1], tau + shifts_future),
                    bar_label=f"{label}, tau={tau}",
                    compute_imb_final=True,
                    params_groups=groups_A,
                    params_init=init,
                    num_epochs=num_epochs if trained else 0,
                    num_epochs_average=num_epochs_average if trained else 1,
                    **dii_kwargs,
                )
                # the weights of the baseline are those of the last (effect and conditioning) groups; an untrained
                # baseline has a single training step, repeated for all the epochs
                weights_final[j_tau, i_space, -len(groups_A) :] = w_final
                imbs_training[j_tau, i_space] = imbs
                imbs_final[j_tau, i_space] = imb
                if save_weights_train:
                    weights_training[j_tau, i_space, :, -len(groups_A) :] = w_train
        imbalance_gains = (imbs_final[:, 0] - imbs_final[:, 1]) / imbs_final[:, 0]

        self.imbalance_gains = imbalance_gains
        self.weights_final_gain = weights_final
        self.imbs_training_gain = imbs_training
        self.imbs_final_gain = imbs_final
        self.weights_training_gain = None  # not left over from a previous call
        axes = ["time lag", "space (baseline, joint)"]
        outputs = {
            "imbalance_gains": (imbalance_gains, ["time lag"]),
            "weights_final_gain": (weights_final, axes + ["weight"]),
            "imbs_training_gain": (imbs_training, axes + ["epoch"]),
            "imbs_final_gain": (imbs_final, axes),
        }
        if save_weights_train:
            self.weights_training_gain = weights_training
            outputs["weights_training_gain"] = (
                weights_training,
                axes + ["epoch", "weight"],
            )
        _print_outputs(
            outputs,
            "The axis 'time lag' follows the order of 'time_lags'; the weights are ordered as the cause, effect and "
            + "conditioning groups; epoch 0 corresponds to the initial weights.",
        )
        return ImbalanceGainResults(
            imbalance_gains, weights_final, imbs_training, imbs_final
        )

    def compute_adj_matrix(self, weights, threshold):
        """Compute the adjacency matrix from the optimal weights returned by optimize_present_to_future.

        As a preliminary step before applying the threshold, the maximum weight over the tested time lags is
        taken for each pair X_i(0) -> X_j(tau) (i,j=1,...,D). If the weights are referred to time-delay
        embeddings, the maximum is also taken along the embedding dimension.

        Args:
            weights (np.ndarray(float)): array of shape (D, n_time_lags, D) containing the optimal scaling
                weights produced by optimize_present_to_future with the option target_variables="all". If the
                optimization was carried out with embedding_dim_present > 1 and share_embedding_weights=False, the
                array should have an additional dimension, i.e. shape (D, n_time_lags, D, embedding_dim_present).
            threshold (float): value of the threshold used to construct the adjacency matrix. If a weight is
                smaller than the threshold the corresponding entry in the adjacency matrix is set to 0, otherwise
                it is set to 1. The threshold is applied to the absolute values of the weights, since the DII is
                invariant under a sign change of each weight (a warning is raised if some weights are negative).

        Returns:
            adj_matrix (np.ndarray(float)): array of shape (D,D) defining the adjacency matrix of a directed
                graph, where each arrow defines a direct or indirect link. Also accessible as attribute of the
                CausalGraph object.
        """
        assert weights is not None, (
            "To call this method, provide the weights obtained with the method optimize_present_to_future, "
            + "with the option target_variables='all'"
        )
        assert weights.ndim in (3, 4), (
            "The array of weight must have shape (D,n_time_lags,D), or (D,n_time_lags,D,embedding_dim_present). "
            + "If you are testing a single time lag, reshape this input as weights[:,np.newaxis,:]."
        )
        assert weights.shape[0] == weights.shape[2], (
            "The array of weight must have shape (D,n_time_lags,D), or (D,n_time_lags,D,embedding_dim_present), "
            + "where D is the number of variables."
        )
        _warn_if_negative([weights])
        # maximum over all tested time lags (and embedding components)
        weights_max = np.abs(weights).max(axis=(1, 3) if weights.ndim == 4 else 1)
        self.adj_matrix = np.where(weights_max.T > threshold, 1.0, 0.0)
        return self.adj_matrix

    def find_communities(self, adj_matrix):
        """Find dynamical communities, i.e. groups of variables defining single nodes in the community causal graph.

        Args:
            adj_matrix (np.ndarray(float)): binary matrix of shape (D,D) defining the links of a directed
                graph with D nodes.

        Returns:
            community_dictionary (dict): dictionary with pairs (comm_id, level) as keys and lists containing
                the indices of the variables in each community as values. 'comm_id' is an integer number
                identifying the dynamical community, while 'level' is an integer identifying the step of the
                algorithm at which the community is identified, namely its level of autonomy. The keys are sorted
                from the smallest to the largest level. Both 'comm_id' and 'level' start from 0.
        """
        # minimal autonomous set of each variable (the variable and its ancestors), from the smallest to the largest
        G = nx.DiGraph(adj_matrix)
        auto_sets = [sorted(nx.ancestors(G, var) | {var}) for var in range(len(G))]
        auto_sets_left = [auto_sets[i] for i in np.argsort([len(s) for s in auto_sets])]

        # the id of a new community is the number of communities already found
        community_dictionary = {}
        variables_assigned = []
        level = 0
        while auto_sets_left:
            # the smallest set is a community at the current level, together with the following sets that do not
            # share variables with the communities already found
            smallest = auto_sets_left.pop(np.argmin([len(s) for s in auto_sets_left]))
            community_dictionary[len(community_dictionary), level] = smallest
            variables_assigned.extend(smallest)
            auto_sets_next = []
            for auto_set in auto_sets_left:
                if set(variables_assigned).isdisjoint(auto_set):
                    community_dictionary[len(community_dictionary), level] = auto_set
                    variables_assigned.extend(auto_set)
                else:
                    auto_sets_next.append(auto_set)
            # remove the assigned variables from the other sets, and delete the sets left empty
            auto_sets_left = [
                list(set(s).difference(variables_assigned)) for s in auto_sets_next
            ]
            auto_sets_left = [s for s in auto_sets_left if s]
            level += 1

        self.community_dictionary = community_dictionary
        return community_dictionary

    def community_graph_visualization(  # noqa: C901
        self,
        community_dictionary,
        adj_matrix,
        type="community",
        savefig_name=None,
        variable_names=None,
        weights_refine=None,
        communities_and_lags=None,
        threshold_refine=None,
        **kwargs,
    ):
        """Show the community causal graph, possibly refined, or the graph of all the variables grouped in communities.

        This function makes use of the library networkx (https://networkx.org/documentation/stable/index.html).
        The community causal graph has one node per dynamical community, named A, B, ..., Z, A1, ..., and an edge
        from a community to each community at a higher level whose variables are linked to its variables in
        adj_matrix; the edges explained by indirect paths are then removed (transitive reduction). If the outputs of
        the method 'find_direct_links_communities' are provided, the direct links found by the refinement step are
        added to the graph.

        Args:
            community_dictionary (dict): dictionary with pairs (comm_id, level) as keys and lists containing
                the indices of the variables in each dynamical community as values.
            adj_matrix (np.array(float)): matrix of shape (D,D) defining the links between the variables
                after thresholding the matrix of the optimized weights.
            type (str): type of graph, "community" (default) or "all-variable". If "community", the community
                causal graph is drawn, with one node per community. If "all-variable", the graph of the D variables
                of the time series is drawn, with the variables of each community close to each other and colored
                according to the level of their community.
            savefig_name (str): path at which the picture of the final graph is saved, in the format given by
                the file extension. If None (default), the figure is not saved.
            variable_names (np.array(str)): array of shape (D,) containing the names of the D variables.
                Used only if type="community", to show the variable names in the printout of each community.
            weights_refine (dict): final weights returned by the method 'find_direct_links_communities'. If not None,
                a link from a cause community to an effect community is added when at least one weight of the cause
                community is larger than threshold_refine in absolute value, at any time lag. Only with
                type="community". Default is None (no refinement).
            communities_and_lags (dict): communities and lags returned by the method 'find_direct_links_communities',
                required with weights_refine. Default is None.
            threshold_refine (float): weight threshold used with weights_refine (a warning is raised if some
                weights are negative, as only their absolute values are considered). Default is None.
            **kwargs: customizable arguments used by the networkx library. If type="all-variable", these
                include: 'scale','k1' and 'k2', 'cmap', 'width' and 'arrowsize'. If type="community", the
                possible arguments are: 'node_color', 'node_size', 'width', 'arrowstyle', 'arrowsize'.

        Returns:
            G (nx.DiGraph): community causal graph, including the links found by the refinement step if
                weights_refine is not None.
        """
        assert (
            adj_matrix is not None
        ), "Provide as intput the adjacency matrix computed with the method compute_adj_matrix"
        assert (
            community_dictionary is not None
        ), "Provide as intput the community dictionary computed with the method find_communities"
        if type not in ("community", "all-variable"):
            raise ValueError(
                f'Unknown graph type "{type}". Choose among "community" and "all-variable".'
            )
        if weights_refine is not None and (
            type != "community"
            or communities_and_lags is None
            or threshold_refine is None
        ):
            raise ValueError(
                "The refinement (weights_refine) requires type='community', communities_and_lags and "
                + "threshold_refine."
            )

        # names of the communities, printed only for the community graph
        community_to_name, level_to_communities = _name_communities(
            community_dictionary, variable_names, verbose=type == "community"
        )
        # community causal graph: an edge from each community to each community at a higher level, if at least a
        # link is found between their variables, and then deletion of the edges explained by indirect paths
        G = nx.DiGraph()
        G.add_nodes_from(community_to_name.values())
        for level, communities in level_to_communities.items():
            for community_effect in communities:
                for previous_level in range(level):
                    for community_cause in level_to_communities[previous_level]:
                        if adj_matrix[np.ix_(community_cause, community_effect)].any():
                            G.add_edge(
                                community_to_name[tuple(community_cause)],
                                community_to_name[tuple(community_effect)],
                            )
        G = nx.transitive_reduction(G)

        if type == "community":
            if weights_refine is not None:
                # add the direct links found by the refinement step
                _warn_if_negative(weights_refine.values())
                for (name_cause, name_effect), weights in weights_refine.items():
                    mask_cause = (
                        communities_and_lags[name_cause, name_effect][0] == name_cause
                    )
                    weights_max = np.max(np.abs(weights), axis=0)  # over the time lags
                    if (weights_max[mask_cause] > threshold_refine).any():
                        G.add_edge(name_cause, name_effect)
            options = {
                "node_color": "gray",
                "node_size": 3000,
                "width": 3,
                "arrowstyle": "-|>",
                "arrowsize": 12,
                **kwargs,
            }
            nx.draw_circular(G, arrows=True, with_labels=True, **options)
        else:
            assert (
                len(community_dictionary) != 1
            ), "Only one community is present. Try plotting with a standard function of networkx."
            options = {
                "scale": 0.1,
                "k1": 1,
                "k2": 2,
                "cmap": plt.cm.Blues,
                "width": 1,
                "arrowsize": 12,
                **kwargs,
            }
            # the positions of the communities in the community graph are the centers of their variables
            community_to_center = nx.spring_layout(G, k=options["k1"], seed=429)
            G_variables = nx.from_numpy_array(adj_matrix, create_using=nx.DiGraph)
            variable_to_position = {}
            for community, name in community_to_name.items():
                variable_to_position.update(
                    nx.spring_layout(
                        nx.subgraph(G_variables, set(community)),
                        scale=options["scale"],
                        k=options["k2"],
                        center=community_to_center[name],
                        seed=1430,
                    )
                )
            variable_to_level = {
                variable: level
                for level, communities in level_to_communities.items()
                for community in communities
                for variable in community
            }
            nx.draw(
                G_variables,
                pos=variable_to_position,
                node_color=[variable_to_level[i] for i in range(len(adj_matrix))],
                cmap=options["cmap"],
                with_labels=True,
                width=options["width"],
                arrowsize=options["arrowsize"],
            )
        if savefig_name is not None:
            plt.savefig(savefig_name, dpi=300, bbox_inches="tight")
        plt.show()
        return G

    def find_direct_links_communities(  # noqa: C901
        self,
        adj_matrix,
        community_graph,
        community_dictionary,
        time_lags,
        num_samples=None,
        time_lag_max=None,
        embedding_dim_present=1,
        embedding_dim_future=1,
        embedding_time=1,
        num_epochs=200,
        batches_per_epoch=1,
        track_full_loss=False,
        l1_strength=0.0,
        point_adapt_lambda=True,
        k=1,
        lambda_factor=0.1,
        optimizer_name="adam",
        learning_rate=1e-2,
        learning_rate_decay=None,
        learning_rate_final=None,
        compute_imb_final=False,
        discard_close_ind=0,
        num_epochs_average=1,
    ):
        """Implement the refinement step to distinguish direct and indirect links between nonconsecutive communities.

        Whenever a pattern A->C->B is found in the community causal graph, the loss
            DII(w * [A(0), B(tau-1), C(tau-1),..., B(tau-E), C(tau-E)] -> B(tau))
        is optimized for all input time lags 'tau'. All variables within the same community are scaled
        by the same weight. The number of previous time steps E included in the optimization is given
        by the argument 'embedding_dim_present'.

        Args:
            adj_matrix (np.ndarray(float)): binary matrix of shape (D,D) defining the links of a directed
                graph with D nodes. A pair of communities (cause, effect) is tested only if adj_matrix links a
                variable of the cause to a variable of the effect; if None, all the pairs are tested.
            community_graph (networkx.DiGraph): output of method 'community_graph_visualization', with option
                type="community".
            community_dictionary (dict): dictionary with pairs (comm_id, level) as keys, and lists containing
                the indices of the variables in each community as values.
            embedding_dim_present (int): number E of times t=tau-1, tau-1-embedding_time, ... at which the effect
                and the mediator communities are included in the input space. Default is 1.
            time_lags, num_samples, time_lag_max, embedding_dim_future, embedding_time, discard_close_ind: see the
                method 'optimize_present_to_future'.
            num_epochs, batches_per_epoch, track_full_loss, num_epochs_average, compute_imb_final: see the method
                'optimize_present_to_future'.
            k, lambda_factor, point_adapt_lambda, l1_strength: see the method 'optimize_present_to_future'.
            optimizer_name, learning_rate, learning_rate_decay, learning_rate_final: see the method
                'optimize_present_to_future'.

        Returns:
            results (DirectLinksResults): named tuple with the fields below, which can be accessed by name (e.g.
                results.weights_final) or unpacked as weights_final, communities_and_lags, imbs_training, imbs_final =
                results.
            weights_final (dict): dictionary containing the final optimization weights for each pair
                of communities linked through indirect paths in the community causal graph. The keys
                are tuples (community_name_cause, community_name_effect), while the values are
                np.arrays of shape (n_time_lags, n_weights), where n_weights is equal to 1 + E + E*M
                (1 weight for the cause community at t=0, E weights for the effect community at
                t=tau-1, tau-1-embedding_time, ..., and E weights for each of the M mediator communities,
                ordered by time and then by community name), and E=embedding_dim_present. Each weight is
                shared by all the variables of a community at a given time. Since the DII is invariant under a
                sign change of each weight, only the absolute values of the weights are meaningful.
            communities_and_lags (dict): dictionary containing as keys the tuples
                (community_name_cause, community_name_effect), and as values a list of two arrays of
                shape (n_weights,), containing the community name and the time of each weight.
            imbs_training (dict): dictionary containing as keys the tuples
                (community_name_cause, community_name_effect), and as values the DIIs during the
                trainings.
            imbs_final (dict): dictionary containing as keys the tuples
                (community_name_cause, community_name_effect), and as values the final DIIs.
        """
        community_to_name, level_to_communities = _name_communities(
            community_dictionary
        )
        name_to_community = {
            name: community for community, name in community_to_name.items()
        }

        t0s, discard_close_samples = self._select_times(
            num_samples,
            time_lags,
            time_lag_max,
            embedding_dim_present,
            embedding_dim_future,
            embedding_time,
            discard_close_ind,
        )
        # arguments of the DiffImbalance class shared by all the optimizations
        dii_kwargs = dict(
            num_epochs=num_epochs,
            batches_per_epoch=batches_per_epoch,
            track_full_loss=track_full_loss,
            l1_strength=l1_strength,
            point_adapt_lambda=point_adapt_lambda,
            k=k,
            lambda_factor=lambda_factor,
            params_init=None,
            optimizer_name=optimizer_name,
            learning_rate=learning_rate,
            learning_rate_decay=learning_rate_decay,
            learning_rate_final=learning_rate_final,
            discard_close_ind=discard_close_samples,
            num_epochs_average=num_epochs_average,
        )
        # time shifts of space B with respect to tau: t=tau, tau-embedding_time, ... (time-delay embeddings)
        shifts_future = -embedding_time * np.arange(embedding_dim_future)
        # last time of space A: t=tau-1 of the effect and mediators (t=0 of the cause, if tau=0)
        _warn_if_leakage(
            time_lags, np.maximum(np.asarray(time_lags) - 1, 0), shifts_future
        )

        # initialize output variables
        imbs_training = {}
        weights_final = {}
        imbs_final = {}
        communities_and_lags = {}

        # identify all pairs of indirectly linked communities, and mediator communities #############
        for level, communities in level_to_communities.items():
            if level < 2:
                continue
            # for each putative effect community at level >=2...
            for community_effect in communities:
                name_effect = community_to_name[tuple(community_effect)]

                # ...find all its ancestor communities...
                effect_ancestors_names = set(nx.ancestors(community_graph, name_effect))

                # ...and take each ancestor (not a parent!) community as putative cause, in alphabetical order (the
                # iteration order of a set of strings changes between Python sessions)...
                for name_cause in sorted(
                    effect_ancestors_names.difference(
                        community_graph.predecessors(name_effect)
                    )
                ):
                    pair = (name_cause, name_effect)
                    community_cause = list(name_to_community[name_cause])

                    # skip the test if there are no links in the adjacency matrix
                    if (
                        adj_matrix is not None
                        and not adj_matrix[
                            np.ix_(community_cause, community_effect)
                        ].any()
                    ):
                        print(
                            f"Communities {name_cause}->{name_effect}: "
                            "not linked according to adjacency matrix, test skipped."
                        )
                        continue

                    # mediating communities: those on a path from the cause to the effect, i.e., in the (acyclic)
                    # community graph, the descendants of the cause that are ancestors of the effect (sorted, for a
                    # reproducible order of the weights)
                    mediator_names = sorted(
                        nx.descendants(community_graph, name_cause)
                        & effect_ancestors_names
                    )

                    # groups of variables sharing the same weight in space A, in the order of the output weights:
                    # the cause community at t=0, the effect community at t=tau-1, tau-1-embedding_time, ...,
                    # and all the mediator communities at t=tau-1, then at t=tau-1-embedding_time, ...
                    # Each group is a pair (community name, lag), with t=tau-lag (lag=None for t=0).
                    lags_cond = 1 + embedding_time * np.arange(embedding_dim_present)
                    groups_A = (
                        [(name_cause, None)]
                        + [(name_effect, lag) for lag in lags_cond]
                        + [(name, lag) for lag in lags_cond for name in mediator_names]
                    )
                    variables_A = [
                        list(name_to_community[name]) for name, _ in groups_A
                    ]
                    params_groups = [len(variables) for variables in variables_A]

                    # initialize output variables
                    imbs_training[pair] = np.zeros((len(time_lags), num_epochs + 1))
                    weights_final[pair] = np.zeros((len(time_lags), len(groups_A)))
                    communities_and_lags[pair] = [
                        np.array([name for name, _ in groups_A]),
                        np.array(
                            [
                                "t=0" if lag is None else f"t=tau-{lag}"
                                for _, lag in groups_A
                            ]
                        ),
                    ]
                    if compute_imb_final:
                        imbs_final[pair] = np.zeros(len(time_lags))

                    # LOOP OVER TAU #############
                    for j_tau, tau in enumerate(time_lags):
                        # space A: cause(t=0), effect(t=tau-1), ..., mediators(t=tau-1), ... (one block per group)
                        blocks_A = [
                            (variables, [0 if lag is None else tau - lag])
                            for (_, lag), variables in zip(groups_A, variables_A)
                        ]
                        _, imbs, w_final, imb = self._optimize_dii(
                            t0s,
                            blocks_A,
                            (community_effect, tau + shifts_future),
                            bar_label=f"Communities {name_cause}->{name_effect}, tau={tau}",
                            compute_imb_final=compute_imb_final,
                            params_groups=params_groups,
                            **dii_kwargs,
                        )
                        imbs_training[pair][j_tau] = imbs
                        weights_final[pair][j_tau] = w_final
                        if compute_imb_final:
                            imbs_final[pair][j_tau] = imb

        self.weights_final_refine = weights_final
        self.communities_and_lags_refine = communities_and_lags
        self.imbs_training_refine = imbs_training
        self.imbs_final_refine = imbs_final

        # recall the meaning of the axes of the output arrays
        print(
            "Output dictionaries, with keys (cause, effect) (also accessible as attributes of the CausalGraph "
            + "object, with suffix '_refine'):\n"
            + "- weights_final[(cause, effect)]: shape (n_time_lags, n_weights); the community and time of each "
            + "weight are in communities_and_lags[(cause, effect)]\n"
            + "- imbs_training[(cause, effect)]: shape (n_time_lags, num_epochs+1); epoch 0 corresponds to the "
            + "initial weights"
            + (
                "\n- imbs_final[(cause, effect)]: shape (n_time_lags,)"
                if compute_imb_final
                else ""
            )
        )
        return DirectLinksResults(
            weights_final, communities_and_lags, imbs_training, imbs_final
        )
