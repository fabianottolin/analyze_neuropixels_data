import numpy as np
import pandas as pd
import pynapple as nap
from typing import Literal
from scipy.stats import wilcoxon
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from statsmodels.stats.multitest import multipletests

from .basic_analyses import get_peristimulus_data, firing_rate_per_trial, get_mean_baseline_firing_rate
from .recording_data import get_baseline_trials


def wilcoxon_test_responsive(stimulus_onsets, spikes, baseline_window, response_window, alpha = 0.05, alternative="two-sided",
                             fdr_method = "fdr_bh", n_preceding_trials = None, all_trials = None, **kwargs_wilcoxon): # maybe create spikes_group class and add to that?
    """
    Uses Wilcoxon signed-rank test to compare firing rates at baseline (window) and response window

    ------ Parameters ------
    spikes: pynapple.TsGroup
    stimulus_onsets: pynapple.Ts or nap.IntervalSet
    baseline_window: tuple (min, max)
    response_window: tuple (min, max) or dict {label1: (min, max), label2: (min, max), ...}
        Using dict enables testing multiple response windows (e.g.: onset, offset, late) in one function call
        Results will be corrected for multiple comparisons if enabled
    alpha: float (default: 0.05)
    alternative: str (default: "two-sided")
        Significance level for multiple comparisons correction and classification
    fdr_method: str (default: "fdr_bh")
        Method for FDR correction, default Benjamini-Hochberg ("fdr_bh"), for other options see statsmodels.stats.multitest.multipletests
        None to skip FDR correction
    baseline_preceding_n: int (default: None)
        Number of preceding trials to use for baseline firing rate calculation.
        If n>1, the baseline window is the mean of the last n trials before stimulus onset
    all_trials: pynapple.Ts or nap.IntervalSet (default: None)
        These trials will be used to get baseline trials and calculate the average baseline firing rate.

    ------ Returns ------
    results: pandas.DataFrame
        Indexed by unit_id
        Columns: p_raw (float, uncorrected p-value), p_corrected (float, only returned if fdr_method != None), mean_difference, responsive (bool), direction
    """
    if n_preceding_trials is None:
        baseline_rates = firing_rate_per_trial(spikes, stimulus_onsets, baseline_window)
    else:
        baseline_trials = get_baseline_trials(stimulus_onsets, all_trials, n_preceding_trials)
        if not np.allclose(baseline_trials[n_preceding_trials::n_preceding_trials + 1].start, stimulus_onsets.start): # is this still needed?
            raise ValueError("Baseline and response onsets are not aligned trial-for-trial.")
        baseline_rates = get_mean_baseline_firing_rate(spikes, baseline_trials, baseline_window, n_preceding_trials)
    
    response_rates = firing_rate_per_trial(spikes, stimulus_onsets, response_window)

    p_raw = []
    mean_difference = []

    for unit_id in spikes.index:
        baseline_rate = baseline_rates.loc[unit_id].values
        response_rate = response_rates.loc[unit_id].values

        difference = response_rate - baseline_rate
        mean_difference.append(np.mean(difference))

        if np.all(difference == 0):
            p_raw.append(1.0) # change to np.nan?
        else:     
            _, p_value = wilcoxon(difference, alternative = alternative, **kwargs_wilcoxon) # returns statisitc, p value
            p_raw.append(p_value)

    results = pd.DataFrame({"p_raw": p_raw, "mean_diff": mean_difference}, index=spikes.index)

    if fdr_method is not None: # correct for multiple comparisons
        _, results["p_corrected"], _, _ = multipletests(results["p_raw"], alpha=alpha, method=fdr_method)
        results["significant"] = results["p_corrected"] < alpha
    else:
        results["significant"] = results["p_raw"] < alpha

    # assess direction of significant responses
    results["direction"] = np.where(results["significant"], np.where(results["mean_diff"] > 0, "excitation", "suppression"), None)
        
    return results


def _compute_spike_density_and_baseline_corrected_count(mean_rate, smoothing_seconds, baseline_window, response_window, bin_size):
    """
    Applies Gaussian smoothing to mean firing-rate vector (returned by get_peristimulus_data) and computes baseline-corrected spike count

    ------ Parameters ------
    mean_rate
        Mean firing rate in spikes/s
    smoothing_seconds
        Standard deviation for Gaussian smoothing kernel in s
    baseline_window: tuple (start, end)

    ------ Returns ------
    spike_density_function:
        Smoothed spike-density function (Hz)
    baseline_corrected_spike_count:
        positive-area BCSC (spikes)
    baseline_rate:
        mean Hz over baseline window
    """
    spike_density_function = nap.Tsd(mean_rate.index.values, d=gaussian_filter1d(mean_rate.values, sigma=smoothing_seconds/bin_size))
    baseline_rate = spike_density_function.get(start = baseline_window[0], end=baseline_window[1]).mean()
    response_rate = spike_density_function.get(start = response_window[0], end=response_window[1]) - baseline_rate
    baseline_corrected_spike_count = np.sum(np.maximum(response_rate, 0)) * bin_size # only consider area above baseline (min 0), multiply with bin size to get spike count from rate
    return spike_density_function, baseline_rate, baseline_corrected_spike_count


def _montecarlo(mean_rates, baseline_FR, observed_spike_count, baseline_window, response_window, smoothing_seconds, n_samples, bin_size):
    """
    ------ Parameters ------
    observed_spike_count
        Baseline corrected spike count observed in response window
    """
    n_bins = len(mean_rates)
    baseline_slice = mean_rates.get_slice(start=baseline_window[0], end=baseline_window[1])
    response_slice = mean_rates.get_slice(start=response_window[0], end=response_window[1])

    lambda_bin = baseline_FR * bin_size # expected spike count
    simulated_counts = np.random.poisson(lambda_bin, size=(n_samples, n_bins)) # simulate n_samples PSTHs with baseline spike count
    simulated_spike_density_fct = gaussian_filter1d(simulated_counts / bin_size, sigma=smoothing_seconds/bin_size, axis=1)

    simulated_baseline = simulated_spike_density_fct[:, baseline_slice].mean(axis=1, keepdims=True)
    simulated_response = simulated_spike_density_fct[:, response_slice] - simulated_baseline
    null_spike_count = np.sum(np.maximum(simulated_response, 0.0), axis=1) * bin_size

    null_greater = int((null_spike_count >= observed_spike_count).sum())
    return (null_greater + 1) / (n_samples + 1)


def montecarlo_test_responsive(stimulus_times, spikes, baseline_window, response_window, PSTH_window, smoothing_seconds, PSTH_bin_size = 0.001, n_samples = 1000, alpha = 0.05):
    """
    ------ Parameters ------
    spikes: nap.TsGroup
    stimuli: nap.IntervalSet or nap.Ts
        Stimulus onsets to use as reference points
    PSTH_window: tuple (start, end)
        Time window for PSTH in seconds
    smoothing_seconds: float
        Standard deviation for Gaussian smoothing kernel in seconds
    PSTH_bin_size: float (default 0.001)
        bin_size for PSTH in seconds
    n_samples: int (default 1000)
        Number of Monte Carlo iterations to perform
    alpha: float (default 0.05)
        Significance threshold for responsiveness

    ------ Returns ------
    pd.DataFrame with unit ids as index and columns:
        "p_value": p_value from _montecarlo()
        "significant": boolean flag for responsiveness at given alpha
    """
    if isinstance(stimulus_times, nap.IntervalSet):
        stimulus_times = nap.Ts(stimulus_times.start)
    
    ps_data = get_peristimulus_data(spikes, stimulus_times, window=PSTH_window, bin_size=PSTH_bin_size, verbose=False)

    p_values = []
    for unit_id in spikes.index:
        mean_rate = ps_data.mean_rates[unit_id] # spikes/s
        _, baseline_FR, corrected_spike_count = _compute_spike_density_and_baseline_corrected_count(mean_rate, smoothing_seconds, baseline_window, response_window, PSTH_bin_size)
        p = _montecarlo(mean_rate, baseline_FR, corrected_spike_count, baseline_window, response_window, smoothing_seconds, n_samples, PSTH_bin_size)
        p_values.append(p)
    
    return pd.DataFrame({"p_value": p_values, "significant": np.array(p_values) < alpha}, index=spikes.index)


def peak_detection_responsive(stimulus_times, spikes, baseline_window, response_window, peak_height_threshold, PSTH_bin_size = 0.01):
    """
    Finds units with peaks > peak_height_threshold * baseline standard deviation + baseline mean in response window PSTH.

    ------ Parameters ------
    spikes: nap.TsGroup
    baseline_window: tuple (start, end)
    response_window: tuple (start, end)
    peak_height_threshold: float
        Number of standard deviations above baseline mean for peak to be considered significant
    PSTH_bin_size: float (default 0.01)
        Bin size for PSTH in seconds
    """
    if isinstance(stimulus_times, nap.IntervalSet):
        stimulus_times = nap.Ts(stimulus_times.start)
    
    baseline_rate = np.mean(firing_rate_per_trial(spikes, stimulus_times, baseline_window), axis = 0)
    baseline_sd = np.std(firing_rate_per_trial(spikes, stimulus_times, baseline_window), axis = 0)
    unit_baselines = pd.DataFrame({"baseline_mean": baseline_rate, "baseline_sd": baseline_sd}, index = pd.Index(spikes.index))

    psth_response_window = get_peristimulus_data(spikes, stimulus_times, response_window, bin_size = PSTH_bin_size, verbose = False, normalization_method = None)
    
    responsive_units = []
    for unit_id in spikes.index:
        peaks, _ = find_peaks(psth_response_window["mean_rates"][unit_id], height = unit_baselines.loc[unit_id, "baseline_mean"] + peak_height_threshold * unit_baselines.loc[unit_id, "baseline_sd"])
        # TODO: add trough detection?
        
        if len(peaks) != 0:
            responsive_units.append(unit_id)
    
    return responsive_units



def classify_responsive_units(stimulus_times, spikes, baseline_window, response_window, method: Literal["wilcoxon", "montecarlo", "peak_detection"], **kwargs):
    """
    ------ Parameters ------
    stimulus_times: nap.IntervalSet or nap.Ts
        Stimulus onsets to base classification on
    spikes: nap.TsGroup
    baseline_window: tuple (start, end)
    response_window: tuple (start, end)

    ------ Returns ------
    unit_ids_responsive: list
    """
    match method:
        case "wilcoxon":
            responsiveness_df = wilcoxon_test_responsive(stimulus_times, spikes, baseline_window=baseline_window, response_window=response_window, **kwargs)
            unit_ids_responsive = responsiveness_df[responsiveness_df["significant"] == True].index.to_list()
        case "montecarlo":
            responsiveness_df = montecarlo_test_responsive(stimulus_times, spikes, baseline_window=baseline_window, response_window=response_window, **kwargs)
            unit_ids_responsive = responsiveness_df[responsiveness_df["significant"] == True].index.to_list()
        case "peak_detection":
            unit_ids_responsive = peak_detection_responsive(stimulus_times, spikes, baseline_window=baseline_window, response_window=response_window, **kwargs)
        case _:
            raise ValueError(f"Method {method} not recognized, please choose from: 'wilcoxon', 'montecarlo' or add new method.")
    
    return unit_ids_responsive