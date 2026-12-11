### basic analyses functions ###
## code so that u can reuse the functions for future projects given sorting_analyzer

import numpy as np
import spikeinterface as si
import pandas as pd
import pynapple as nap
from typing import Literal
from scipy.stats import sem

from .utilities import *
from .data_classes import PeristimulusData


def get_baseline_trials(trials_of_interest, all_trials, n_preceding): # rename get_relative_trials, then n_relative -> negative or positive? 
    """
    Returns nap.IntervalSet of trials of interest and n_preceding trials
    """
    # TODO: add option to check if some variable matches trial of interest & all preceding trials, add input check_column = None or list or str
        # maybe add metadata column for block and use that in get mean_baseline_firing_rate
    idx = np.searchsorted(all_trials.start, trials_of_interest.start)
    
    if not np.allclose(all_trials.start[idx], trials_of_interest.start):
        raise ValueError("Some trials_of_interest were not found in all_trials.")
    idx = idx[:, None] - np.arange(n_preceding + 1)   # (n_interest, n_preceding+1)

    if np.any(idx < 0):
        raise ValueError(f"Negative indices found, please adjust inputs! n_preceding may be too large.")
    
    idx = np.sort(idx.flatten())

    if len(idx) != len(np.unique(idx)):
        raise ValueError(f"Duplicate indices found.") # TODO: check if this is necessary or if there are cases where this is wanted
    
    return all_trials[idx]


def normalize_unit(normalization_method: Literal["baseline_z-score", "global_z-score", "baseline_subtraction", "max_rate"], mean_rate, baseline_window = None,
                     reference_rate = None):
    """
    ------ Parameters ------
    normalization_method: str (options: "baseline_z-score", "global_z-score", "baseline_subtraction", "max_rate")
        "baseline_subtraction" -> suptracts average firing rate in baseline window from mean_rate in each bin
        "baseline_z-score" -> uses provided baseline_window to compute mean and std for z-score normalization
        "global_z-score" -> uses entire psth trace to z-score normalize
        "max_rate" -> divides mean rate in each bin by maximum mean rate across all bins
    mean_rate: nap.Tsd
    baseline_window: tuple (start, end)
    """
    normalization_rate = mean_rate if reference_rate is None else reference_rate

    match normalization_method:
        case "baseline_subtraction":
            if baseline_window is None:
                raise ValueError("If you want to normalize using baseline subtraction, normalization_baseline must be provided.")
            
            baseline = normalization_rate[(normalization_rate.index >= baseline_window[0]) & (normalization_rate.index < baseline_window[1])]
            normalized = mean_rate - baseline.mean()
            return nap.Tsd(t=mean_rate.index, d = normalized.values)
        case "baseline_z-score":
            if baseline_window is None:
                raise ValueError("If you want to normalize using baseline z-score, normalization_baseline must be provided.")
            baseline = normalization_rate[(normalization_rate.index >= baseline_window[0]) & (normalization_rate.index < baseline_window[1])]
            baseline_std = baseline.std()
            if baseline_std != 0:
                normalized = (mean_rate - baseline.mean())/baseline_std # z-score normalization
                return nap.Tsd(t=mean_rate.index, d = normalized.values)
            else:
                return None
        case "global_z-score":
            if baseline_window is not None:
                raise ValueError("If you want to normalize using baseline z-score, use normalization_method = 'baseline_z-score'.\n If you want to use the entire trace, set normalization_baseline to None.")
            global_std = normalization_rate.std()
            if global_std != 0:
                normalized = (mean_rate - normalization_rate.mean())/global_std # z-score normalization
                return nap.Tsd(t=mean_rate.index, d = normalized.values)
            else:
                return None
        case "max_rate":
            maximum_rate = normalization_rate.max()
            if maximum_rate != 0:
                normalized = mean_rate / maximum_rate
                return nap.Tsd(t=mean_rate.index, d = normalized.values)
            else:
                return None
        case _:
            raise ValueError(f"Invalid normalization method: {normalization_method}. Choose 'baseline_subtraction', 'baseline_z-score', 'global_z-score', or 'max_rate'.")
 

def get_normalized(data_to_normalize, normalization_method, baseline_window = None, normalization_reference = None):
    """
    Normalizes peristimulus data

    ------ Parameters ------
    data_to_normalize: PeristimulusData
        Results of get_peristimulus_data()
        Unit ids as keys, contains mean firing rates (spikes/s) per bin (get_peristimulus_data -> output["mean_rates"])
    normalization_method: str
        See normalize_unit() for options
    normalization_reference: PeristimulusData or None
        Results of get_peristimulus_data
        Unit ids as keys, contains reference mean firing rates (spikes/s) per bin (get_peristimulus_data -> output["mean_rates"])
    method: str
        See normalize_unit() for options
    """
    if normalization_reference is not None and data_to_normalize.mean_rates.keys() != normalization_reference.mean_rates.keys():
        raise ValueError("data_to_normalize and reference_data don't contain the same unit ids.")
        
    normalized_mean_rates = {}
    for unit_id, mean_rate in data_to_normalize.mean_rates.items():
        reference_rate = None if normalization_reference is None else normalization_reference.mean_rates[unit_id]
        normalized_rates = normalize_unit(normalization_method, mean_rate, baseline_window, reference_rate)

        if normalized_rates is not None:
            normalized_mean_rates[unit_id] = normalized_rates
        else:
            print(f"Unit {unit_id} standard deviation or maximum firing rate is 0, skipping normalization") # return this message in normalize_unit (depending on normalization_method) and do isinstance check isntead?
            continue

    return normalized_mean_rates


def get_peristimulus_data(spikes, stimulus_onsets, window, bin_size = 0.01, verbose = True,
                          normalization_method: Literal["baseline_z-score", "baseline_subtraction", "max_rate", "global_z-score"] = None,
                          normalization_baseline = None, normalization_reference = None):
    # TODO: switch input order, first stimulus_onsets, then spikes, -> better for groupby_apply
    # best would be to have one function to get_grand mean data that can be used in any loop (use yield?)
            # and function that plots grand mean psth then (basically just calls other plotting function but does averageing either by unit or rec)
    """
    Calculates trial-relative firing times in window and mean firing rates per bin for given stimulus onsets.
    If a normalization_baseline is provided, normalized mean firing rates (z-scored) are returned as well.
    
    ------ Parameters ------
    spikes: nap.TsGroup
    stimulus_onsets: nap.IntervalSet or nap.Ts
        Onset times of stimulus events to align spikes to
    window: tuple with (min, max)
        Window around stimulus onset to consider for peri-stimulus data
    bin_size: float (default: 0.01)
        Size of time bins for spike counts in seconds
    normalization_baseline: tuple with (min, max) or None (default: None)
        Window used to compute baseline firing rate for normalization, if provided normalized mean rates are returned
    normalization_reference: (default: None)
        If provided, mean rates are normalized to reference data (e.g.: across conditions, from another condition), useful for groupby_apply calls
        Unit ids in normalization_reference must match unit ids in spikes.
        If None, normalization is done within the stimulus_onsets provided.

    ------ Returns ------
    PeristimulusData
        Peri-stimulus data with: .times, .mean_rates
        times: dict with unit ids as keys, contains spike times in window relative to stimulus onsets
        mean_rates: dict with unit ids as keys, contains mean firing rates (spikes/s) per bin
        normalized_mean_rates: dict with unit ids as keys, contains normalized mean firing rates (z-scored) per bin, only returned if normalization_baseline is provided
    """
    if isinstance(stimulus_onsets, nap.IntervalSet):
        stimulus_onsets = nap.Ts(stimulus_onsets.start)

    if verbose:
        print("Computing peristimulus data...")
    perievent_times = nap.compute_perievent(spikes, events=stimulus_onsets, window=window) # -> returns spike times of spikes in window in trial-relative time, {unit_id1: tsgroup of trials with relative onsets, unit_id2: ...}
    perievent_mean_rates = {}
    standard_deviations = {}
    
    for unit_id in spikes.index: # loop over unit ids
        perievent_counts = perievent_times[unit_id].count(bin_size)
        mean_rate = np.mean(perievent_counts / bin_size, axis=1) # divide by bin size to get rate in spikes/s, average across trials
        perievent_mean_rates[unit_id] = mean_rate
        standard_deviations[unit_id] = np.std(perievent_counts / bin_size, axis=1)

    peristimulus_data = PeristimulusData(times = perievent_times, mean_rates = perievent_mean_rates, standard_deviations = standard_deviations)

    if normalization_method is not None:
        peristimulus_data.normalized_mean_rates = get_normalized(peristimulus_data, normalization_method, normalization_baseline, normalization_reference)

    return peristimulus_data


def average_PSTH(data, units = None):
    # TODO: also change this how data is transformed shouldn't depend on input format
    if isinstance(data, pd.DataFrame): # grand mean data
        combined_df = data
    else: # recording level data
        if units is None:
            units = data.keys()
        combined_df = pd.DataFrame({unit: data[unit].as_series() for unit in units})
    print(f"N = {len(combined_df.columns)}")
    means_per_time_bin = combined_df.mean(axis=1)
    SE_per_time_bin = combined_df.sem(axis=1)
    return means_per_time_bin, SE_per_time_bin


def get_grand_mean_PSTH_df(all_psth_data: dict, average_by = Literal["unit", "recording"], units: dict = None):
    # TODO: this is a bit confusing, perform more computations in this so loop to populate all psth data not necessary
    """
    ------ Parameters ------
    all_psth_data: dict
        Keys are recordings, values are dicts with units as keys and PSTH data (e.g.: mean rates per time bin) as values
    average_by: str ("unit" or "recording")
        "unit" -> average across all units from all recordings (grand mean)
        "recording" -> first average across units within each recording, then average these means across recordings (mean of means, animal is basis of analysis)
    units: dict or None
        Keys are recordings, values are lists of unit ids to include in average
            Key names must match key names in all psth_data dict
        If None all units in psth data are included
    """
    if units is not None and (missing := (all_psth_data.keys() - units.keys())):
        print(f"\033[93mWarning: Recordings in all_psth_data but not in units:\n{"\n".join(missing)}\nAll units of these recordings will be included in the average!\033[0m")

    all_means = []
    for recording, values in all_psth_data.items():
        if units is None or recording not in units:
            included_units = values.keys()
        else:
            included_units = units[recording]

        plot_df = pd.DataFrame({f"{recording}_{unit}": values[unit].as_series() for unit in included_units})

        match average_by:
            case "unit":
                all_means.append(plot_df)
            case "recording":
                all_means.append(plot_df.mean(axis=1).rename(f"{recording}_mean")) # average across units within each recording first
            case _:
                raise ValueError(f"Invalid value for average_by: {average_by}. Must be 'unit' or 'recording'.")
    
    combined_df = pd.concat(all_means, axis=1)

    return combined_df


def get_fq_heatmap_data(spikes, stimulus_epochs, window, bin_size, fq_metadata_column = "stimulus"):
    """
    spikes: nap.TsGroup
    stimulus_epochs: nap.IntervalSet
        Should contain stimulus onsets and metadata column (default: "stimulus") containing frequency information
    window: tuple (min, max)
    bin_size: float
    fq_metadata_column: str (default: "stimulus")
        Name of metadata column in stimulus_epochs containing frequency information (in Hz)
    """
    fqs_played = sorted(stimulus_epochs[fq_metadata_column].unique(), key=float) # sort by float value of fq
    plot_matrix = {unit: [] for unit in spikes.index}
    print("Computing peristimulus data per frequency...")
    for stimulus_fq in fqs_played:
        stimulus_onsets = nap.Ts(stimulus_epochs[stimulus_epochs[fq_metadata_column] == stimulus_fq]["start"])
        peristimulus_data = get_peristimulus_data(spikes, stimulus_onsets, window=window, bin_size=bin_size, verbose = False)

        for unit in spikes.index:
            plot_matrix[unit].append(peristimulus_data.mean_rates[unit].values)

    frequencies_log = np.log2(sorted([float(fq) for fq in fqs_played]))
    difference_log = np.diff(frequencies_log)
    fq_edges_log = np.concatenate([[frequencies_log[0] - difference_log[0]/2], frequencies_log[:-1] + difference_log/2, [frequencies_log[-1] + difference_log[-1]/2]])
    fq_edges_hz = 2 ** fq_edges_log
    time_edges = np.arange(window[0], window[1] + bin_size, bin_size)

    return plot_matrix, {"fq_edges_hz": fq_edges_hz, "time_edges": time_edges}


def get_fq_population_heatmap_data(spikes, stimulus_epochs, response_window, fq_metadata_column = "stimulus",
                                   sort_by: Literal["best_frequency", "unit_id", "custom_sorting"] = "best_frequency", custom_unit_sorting = None):
    """
    Returns average responses (normalized to maximum rate within each unit) per frequency for each unit.
    ------ Parameters ------
    spikes: nap.TsGroup
    stimulus_epochs: nap.IntervalSet
        Should contain stimulus onsets and metadata column (default: "stimulus") containing frequency information
    window: tuple (min, max)
    bin_size: float
    fq_metadata_column: str (default: "stimulus")
        Name of metadata column in stimulus_epochs containing frequency information (in Hz)
    """
    fqs_played = sorted(stimulus_epochs[fq_metadata_column].unique(), key=float) # sort by float value of fq
    response_per_fq = {uid: [] for uid in spikes.index}

    for fq in fqs_played:
        trial_onsets = nap.Ts(stimulus_epochs[stimulus_epochs[fq_metadata_column] == fq]["start"])
        average_rate = firing_rate_per_trial(spikes, trial_onsets, response_window).mean(axis=0)
        for i, unit_id in enumerate(spikes.index):
            response_per_fq[unit_id].append(average_rate[i])

    for uid in response_per_fq: # normalize via maximum rate
        maximum_rate = np.max(response_per_fq[uid])
        if maximum_rate != 0:
            response_per_fq[uid] = np.array(response_per_fq[uid]) / maximum_rate
        else:
            response_per_fq[uid] = np.zeros(len(response_per_fq[uid]))

    # log-spaced frequency bin edges
    frequencies_log = np.log2([float(fq) for fq in fqs_played])
    diff_log = np.diff(frequencies_log)
    fq_edges_log = np.concatenate([[frequencies_log[0] - diff_log[0] / 2], frequencies_log[:-1] + diff_log / 2, [frequencies_log[-1] + diff_log[-1] / 2]])
    fq_edges_hz = 2 ** fq_edges_log

    match sort_by:
        case "unit_id":
            sorted_ids = spikes.index
        case "best_frequency":
            sorted_ids = sorted(spikes.index, key=lambda uid: np.argmax(response_per_fq[uid]))
        case "custom_sorting":
            if custom_unit_sorting is not None:
                sorted_ids = custom_unit_sorting
            else:
                raise ValueError("custom_unit_sorting must be provided if sort_by='custom_sorting'")
        case _:
            raise ValueError(f"Invalid sort_by: {sort_by}. Allowed: 'best_frequency', 'unit_id', 'custom_sorting'")

    plot_matrix = [np.array(response_per_fq[uid]) if uid in response_per_fq else np.full(len(fqs_played), np.nan) for uid in sorted_ids]

    return plot_matrix, fq_edges_hz, sorted_ids


def firing_rate_per_trial(spikes, trial_onsets, window):
    """
    Get spike rate in fixed window relative to trial onsets.
    
    ------ Parameters ------
    trial_onsets: nap.Ts or nap.IntervalSet
    window: tuple (start, end)
        (min, max) of analysis window in seconds (relative to stimulus onset)

    ------ Returns ------
    Firing rates per trial: nap.Tsd
        Rows are trials (from stimulus onsets), columns are unit ids
    """
    # TODO: reuse getr spike count per trial here?
    if isinstance(trial_onsets, nap.IntervalSet):
        trial_onsets = nap.Ts(trial_onsets.start)

    window_size = window[1] - window[0] # in seconds
    window_epochs = nap.IntervalSet(start = trial_onsets.t + window[0], end = trial_onsets.t + window[1])
    
    counts = spikes.count(ep = window_epochs)
    return counts/window_size


def average_trial_firing_rates(trials, spikes, response_window, trial_bin_size = 1, average_across_units = True, trial_numbers = None,
                               baseline_window = None):
    """
    Calculates average firing rate in response window across units, optionally bin across trials as well.

    ------ Parameters ------
    trials: nap.IntervalSet or nap.Ts
    response_window: tuple
        Time window (start, end) relative to trial onset to calculate firing rate
    trial_bin_size: int (default: 1)
        Number of trials to bin together for averaging
        If 1 -> no binning, one point per trial
    trial_numbers: array-like (default: None)
        Provide if you want to bin trials provided based on absolute trial positions

    ------ Returns ------
    pd.DataFrame with columns "mean", "SE" if average_across_units = True, else columns are unit ids
        Indexed by bin centers (if trial_numbers is None) or bin numbers (if trial_numbers is provided)
    """
    # TODO: merge average firing rate per trial (as _average_trial_firing_rates()) into firing_rate_per_trial() if average_across_units = True?
        # add checks for input combinations if you decide to do this
    # TODO: use normalize_unit(), make it more general by adding reference rate for cases with baseline?
    # TODO: add average_across_trials = False, and trial_bin_size = None as defaults if True and None use all trials, if False behave like if trial_bin_size = 1 now
    firing_rates_per_trial = firing_rate_per_trial(spikes, trials, response_window)

    # baseline normalization #TODO: add more options, see if reusing normalize_unit makes sense or not?
    if baseline_window is not None:
        baseline = firing_rate_per_trial(spikes, trials, baseline_window)
        firing_rates_per_trial = nap.TsdFrame(t = firing_rates_per_trial.t,
                                            d = firing_rates_per_trial.values - baseline.values,
                                            columns = firing_rates_per_trial.columns)

    if trial_numbers is None:
        bin_index = np.arange(len(firing_rates_per_trial)) // trial_bin_size
    else:
        if len(trial_numbers) != len(trials):
            raise ValueError("Length of trial_numbers must match length of trials.")
        bin_index = trial_numbers // trial_bin_size
    bins = np.unique(bin_index)
    binned_across_trials = np.array([firing_rates_per_trial[bin_index == b].mean(axis=0) for b in bins]) # average across bins

    if average_across_units:
        SE = sem(binned_across_trials, axis=1) if len(firing_rates_per_trial.columns) > 1 else np.full(len(bins), np.nan)
        data = np.column_stack([binned_across_trials.mean(axis=1), SE])
        columns = ["mean", "SE"]
    else:
        data = binned_across_trials
        columns = np.asarray(firing_rates_per_trial.columns) # units

    if trial_numbers is None:
        time_index = np.array([firing_rates_per_trial.t[bin_index == b].mean() for b in bins]) # bin centers
    else:
        time_index = bins

    return pd.DataFrame(data, index = time_index, columns = columns)


def firing_rate_per_unit(stimuli, spikes, window, n_preceding_trials = None, all_trials = None):
    """
    Get mean firing rate in window across all trials in stimuli (one row per unit in spikes)
    """
    if n_preceding_trials is None:
        firing_rates = firing_rate_per_trial(spikes, stimuli, window)
    else:
        baseline_trials = get_baseline_trials(stimuli, all_trials, n_preceding_trials)
        if not np.allclose(baseline_trials[n_preceding_trials::n_preceding_trials + 1].start, stimuli.start): # is this still needed?
            raise ValueError("Baseline and response onsets are not aligned trial-for-trial.")
        firing_rates = get_mean_baseline_firing_rate(spikes, baseline_trials, window, n_preceding_trials)

    return pd.Series(firing_rates.mean(axis=0), index = spikes.index, name="mean_firing_rate")


def spike_count_per_trial(spikes, trial_onsets, window):
    """
    Get spike counts in fixed window relative to trial onsets.
    """
    if isinstance(trial_onsets, nap.IntervalSet):
        trial_onsets = nap.Ts(trial_onsets.start)
    
    window_epochs = nap.IntervalSet(start = trial_onsets.t + window[0], end = trial_onsets.t + window[1])
    counts = spikes.count(ep = window_epochs)

    return counts


def get_mean_baseline_firing_rate(spikes, stimuli, baseline_window, n_preceding_trials):
    """
    Calculates mean firing rate from each n_preceding_trials consecutive trials in stimuli.
    """
    # TODO: add option to average across all provided baseline trials instead of last n
    # TODO: add option to check some variable first (e.g.: noise level, probably have to do this in get_baseline_trials())
            # however, then in this function there should be way to average all up to & including trial of interest, without fixed reliance on n_preceding_trials
            # (e.g.: if only 2 trials available at fixed background dB, average those 2 only, after continnue with 3, ...)
    
    if missing := [name for name, val in (("stimuli", stimuli), ("n_preceding_trials", n_preceding_trials)) if val is None]:
        raise ValueError(f"{', '.join(missing)} must be provided to compute mean baseline firing rate.")

    if isinstance(stimuli, nap.IntervalSet):
        stimuli = nap.Ts(stimuli.start)

    if len(stimuli) % (n_preceding_trials + 1) != 0:
        raise ValueError(f"Number of stimuli ({len(stimuli)}) is no multiple of n_preceding_trials ({n_preceding_trials}).")

    baseline_rates = [firing_rate_per_trial(spikes, stimuli[j::n_preceding_trials + 1], baseline_window) for j in range(n_preceding_trials+1)] # one arrray for j-th member of each block
    baseline_mean = np.mean([baseline_rate.values for baseline_rate in baseline_rates], axis=0)

    return nap.TsdFrame(t = baseline_rates[n_preceding_trials].index,
                        d = baseline_mean,
                        columns = baseline_rates[n_preceding_trials].columns) # n-1 -> last member of each block is trial of interest


def average_across_conditions(peristimulus_data_list: dict):
    """
    ------ Parameters ------
    peristimulus_data_list: list of dicts containing nap.Tsd objects to average, each entry is one condition
    """
    if any(d.keys() != peristimulus_data_list[0].keys() for d in peristimulus_data_list[1:]):
        raise ValueError("Units differ across elements in peristimulus_data_list.")

    average_peristimulus_data = {}
    for unit in peristimulus_data_list[0].keys():
        per_unit = [data[unit] for data in peristimulus_data_list]
        times = per_unit[0].t 
        if not all(np.allclose(tsd.t, times) for tsd in per_unit[1:]):
            raise ValueError(f"Time points differ across elements for unit {unit}.")
        average_peristimulus_data[unit] = nap.Tsd(t = times, d=np.mean([tsd.values for tsd in per_unit], axis=0))
    return average_peristimulus_data


def get_population_heatmap_data(spikes, stimuli, configs, normalization_method, normalization_baseline = None, sort_by: Literal["mean_response", "peak_response", "unit_id", "custom_sorting"] = "unit_id",
                                sort_window = None, verbose = True, custom_unit_sorting = None, normalization_reference = None):
    # TODO: add check that all ids in custom sorting are in spikes.index (print missing in error message like in other functions)
    """
    ------ Parameters ------
    spikes: nap.TsGroup
    stimuli: nap.IntervalSet or nap.Ts
    configs: AnalysisConfigurations
    normalization_baseline: tuple (start, end)
    custom_unit_sorting: list
        List of sorted unit ids
    normalization_reference: PeristimulusData
        Results of get_peristimulus_data for reference condition
    
    ------ Returns ------
    plot_matrix
        Rows are units (sorted by sort_by), values are mean firing rates in each bin
    time_edges: np.ndarray 
    sorted_ids: list
    """
    if (sort_window is not None) and (len(sort_window) != 2):
        raise ValueError("sort_window must be a tuple with (start, end)")
    if isinstance(stimuli, nap.IntervalSet):
        stimuli = nap.Ts(stimuli.start)

    if verbose:
        print("Computing heatmap data...")
    peristimulus_data = get_peristimulus_data(spikes, stimuli, window=configs.window, bin_size=configs.bin_size,
                                              normalization_method = normalization_method, normalization_baseline = normalization_baseline,
                                              normalization_reference = normalization_reference, verbose = False)

    detection_start, detection_end = (0, configs.window[1]) if sort_window is None else sort_window
    post_window = nap.IntervalSet(start = detection_start, end = detection_end)

    match sort_by:
        case "unit_id":
            sorted_ids = spikes.index
        case "mean_response":
            sorted_ids = sorted(peristimulus_data.normalized_mean_rates, key=lambda uid: peristimulus_data.normalized_mean_rates[uid].restrict(post_window).values.mean(), reverse=True)
        case "peak_response":
            sorted_ids = sorted(peristimulus_data.normalized_mean_rates, key=lambda uid: peristimulus_data.normalized_mean_rates[uid].restrict(post_window).values.max(), reverse=True)
        case "custom_sorting":
            if custom_unit_sorting is not None:
                sorted_ids = custom_unit_sorting
            else:
                raise ValueError("custom_unit_sorting containing sorted list of unit ids must be provided if sort_by = 'custom_sorting'")
        case _:
            raise ValueError(f"Invalid sort_by value: {sort_by}. Allowed values: 'mean_response', 'peak_response', 'unit_id', 'custom_sorting'.")

    time_edges = np.arange(configs.window[0], configs.window[1] + configs.bin_size, configs.bin_size)
    plot_matrix = [peristimulus_data.normalized_mean_rates[uid].values if uid in peristimulus_data.normalized_mean_rates else np.full((len(time_edges) - 1), np.nan) 
                   for uid in sorted_ids] # all units in sorted_ids but not in "normalized_mean_rates" -> np.nan, white in plot (for case "unit_id", "custom_sorting")
 
    return plot_matrix, time_edges, sorted_ids


def calculate_firing_rate_index(spikes, response_window, stimulus_a, stimulus_b, formula = lambda a, b: (a - b) / (a + b), result_column_name = "result"):
    """
    Takes 2 sets of stimulus onsets, calculates mean firing rate in response window for each stimulus type, then applies formula to get index for each unit
        Default formula to calulate index: index = (FR_a - FR_b) / (FR_a + FR_b)
    
    ------ Parameters ------
    spikes: TsGroup
    response_window: tuple (start, end)
        In seconds relative to stimulus onset
    stimulus_a, stimulus_b: nap.Ts or IntervalSet
        Times of stimulus presentations for stimulus_a, stimulus_b
    formula: function (default: lambda a, b: (a - b) / (a + b))
        Function takes 2 arrays as inputs (mean firing rate stimulus_a, mean firing rate stimulus_b)

    ------ Returns ------
    pd.DataFrame with index unit_id and column result_column_name containing calculated index for each unit
    """
    if isinstance(stimulus_a, nap.IntervalSet): stimulus_a = nap.Ts(stimulus_a.start)
    if isinstance(stimulus_b, nap.IntervalSet): stimulus_b = nap.Ts(stimulus_b.start)
    
    a_mean = firing_rate_per_trial(spikes, stimulus_a, response_window).mean(axis=0) # use firing_rate_per_unit() here?
    b_mean = firing_rate_per_trial(spikes, stimulus_b, response_window).mean(axis=0)

    return pd.DataFrame({result_column_name: formula(a_mean, b_mean)}, index=pd.Index(spikes.index, name="unit_id"))


def get_response_scatterplot_data(spikes, x_events, y_events, response_metric: Literal["mean_rate", "peak_rate"], response_window, bin_size = None,
                                  x_name: str = "x", y_name: str = "y"):
    """
    """
    if isinstance(x_events, nap.IntervalSet):
        x_events = nap.Ts(x_events.start)
    if isinstance(y_events, nap.IntervalSet):
        y_events = nap.Ts(y_events.start)

    match response_metric:
        case "mean_rate": #TODO: use get_firing_rate_per_unit() here (.values?)
            x_vals = firing_rate_per_trial(spikes, x_events, response_window).mean(axis=0)
            y_vals = firing_rate_per_trial(spikes, y_events, response_window).mean(axis=0)
        case "peak_rate":
            x_ps_data = get_peristimulus_data(spikes, x_events, window = response_window, bin_size = bin_size, verbose = False)
            y_ps_data = get_peristimulus_data(spikes, y_events, window = response_window, bin_size = bin_size, verbose = False)
            x_vals = [mean_rate.max() for mean_rate in x_ps_data["mean_rates"].values()]
            y_vals = [mean_rate.max() for mean_rate in y_ps_data["mean_rates"].values()]
        case _:
            raise ValueError(f"Response metric {response_metric} not implemented. Please choose from 'mean_rate' or 'peak_rate'.")
        
    results_df = pd.DataFrame({x_name: x_vals, y_name: y_vals}, index = spikes.index) # unit_ids as index
    return results_df.join(spikes.metadata)