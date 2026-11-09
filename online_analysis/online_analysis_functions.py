### functions for online analyses ###

import psutil
import numpy as np
import matplotlib.pyplot as plt
import pynapple as nap
import spikeinterface.full as si
import seaborn as sns
from scipy.stats import ttest_rel
from scipy.ndimage import gaussian_filter1d
from statsmodels.stats.multitest import fdrcorrection
from pathlib import Path
from matplotlib.lines import Line2D
from spikeinterface.sortingcomponents.peak_detection import detect_peaks

import sys; sys.path.insert(0, str(Path.cwd().parent)) # TODO: make other parts proper modules then remove this hack
from data_analysis.basic_analyses import get_synced_trigger_times, firing_rate_per_trial
from data_analysis.utilities import check_streams

def determine_optimal_n_jobs(): # HACK: fix environemnt import issue instead and reuse the function in data_processing/utility_functions.py
    physical_cores = psutil.cpu_count(logical=False) # n_jobs should match physical cores
    return max(1, int(0.75*physical_cores)) # leave 25% of cores for system processes


def shank_check(recording): # HACK: prevents importing from data_processing functions (no torch in this environment), fix issue and import properly from data_processing/utility_functions.py
    if (group_n := len(np.unique(recording.get_channel_groups()))) > 1:
        print(f"{group_n} shanks detected. Processing each shank independently...")
        if "split_by_property" in recording.get_annotation_keys(): # re-aggregated recording was saved before
            recording.delete_annotation("split_by_property")
        return recording.split_by("group")
    return recording


class OnlineAnalysis:
    def __init__(self, recording_folder, stimulus_trigger_channel, streams = "all", region_dict = None):
        self.recording_folder = Path(recording_folder)
        self.trigger_channels = {"stimulus": stimulus_trigger_channel}

        if streams == "all":
            ap_streams = check_streams(self.recording_folder, ".ap")
            self.streams = {stream.removesuffix(".ap"): stream for stream in ap_streams}
        elif isinstance(streams, list):
            self.streams = {stream.removesuffix(".ap"): f"{stream.removesuffix('.ap')}.ap" for stream in streams}
        else:
            raise TypeError()

        if region_dict is not None:
            self.region = region_dict
        else:
            self.region = {}
        self.labels = {probe: f"{probe} ({self.region[probe]})" if probe in self.region else probe for probe in self.streams}

        self.si_job_kwargs = {"n_jobs": determine_optimal_n_jobs(), "chunk_duration": "1s", "progress_bar": True}

    
    def get_stimulus_information(self, trials_fqs, trial_dBs, expected_triggers = None, first_trigger = None, last_trigger = None):
        """
        first_trigger: int (default: None)
            Index of first trigger belonging to stimulus protocol (e.g.: FRA protocol)
            If None first trigger in recording is used
        last_trigger: int (default: None)
            Index of last trigger belonging to stimulus protocol (e.g.: FRA protocol)
            If None last trigger in recording is used
        """
        if expected_triggers is None:
            expected_triggers = {trigger: len(trials_fqs) for trigger in self.trigger_channels}
            print(f"No expected_triggers specified, using length of trial arrays (n = {expected_triggers}).")
        elif isinstance(expected_triggers, int):
            expected_triggers = {"stimulus": expected_triggers}
        trigger_times = get_synced_trigger_times(self.recording_folder, self.trigger_channels, expected_triggers, online_analysis = True) # TODO: currently this loads/syncs all probes available, even if self.streams != "all", maybe add default argument to function that only picks one probe (pritn syncing to probe imec x)
        print("Triggers synchronised to probe stream(s).")
        self.stimulus_times = {probe: np.asarray(trigger_times[probe]["stimulus"]["onset"][slice(first_trigger, last_trigger)]) for probe in self.streams.keys()}
        assert all(len(onset) == len(trials_fqs) == len(trial_dBs) and np.all(np.diff(onset) > 0) for onset in self.stimulus_times.values()), "Trigger count or timing mismatch"
        self.unique_fqs = np.unique(trials_fqs)
        self.trial_fqs = np.asarray(trials_fqs)
        self.trial_dBs = np.asarray(trial_dBs)



    def estimate_tonotopy(self, method: str, response_window: tuple, baseline_window: tuple, method_kwargs = None, plot = True, select_oddball_pair = False, weigh_by_SNR = True, dB_range = None,
                          oddball_deltaF = None):
        """
        ------ Parameters ------
        dB_range: None or tuple (default: None)
            (min, max) dB to use for population tuning estimate, if None all trials are used
        """
        recordings = {probe: si.read_spikeglx(self.recording_folder, stream_id=stream) for probe, stream in self.streams.items()}
        
        match method:
            case "detect_channel_peaks":
                self.spikes, self.depth = self.detect_channel_peaks(recordings, method_kwargs)
            case _:
                raise ValueError(f"Unknown method {method}. Please choose one of the currently implemented methods: detect_channel_peaks")

        self.population_tuning(response_window, baseline_window, weigh_by_SNR, dB_range)

        if select_oddball_pair:
            self.select_oddball_pair(oddball_deltaF)
        else:
            self.oddball_pair = None

        if plot:
            self.overview_plot(weigh_by_SNR)


    def detect_channel_peaks(self, recordings, method_kwargs = None):
        """
        Returns multiunit spikes detected via spikeinterface's detect peaks function & channel depth
        """
        if method_kwargs is None:
            method_kwargs = {}
        spikes, depth = {}, {}
        for probe in self.streams:
            print(f"Processing {self.labels[probe]}...")
            
            raw_recording = recordings[probe]
            fs = raw_recording.get_sampling_frequency()
            f0, f1 = int((self.stimulus_times[probe][0] - 1) * fs), int((self.stimulus_times[probe][-1] + 1) * fs) # 1 second before/after first/last stimulus trigger
            assert f1 <= raw_recording.get_num_samples(), f"{probe}: FRA not fully written to disk yet"
            raw_recording = raw_recording.frame_slice(f0, f1)

            # check for multiple probe shanks
            raw_recording = shank_check(raw_recording)

            # pre-processing
            preprocessed_rec = si.bandpass_filter(raw_recording, freq_min=300, freq_max=6000)
            preprocessed_rec = si.common_reference(preprocessed_rec, reference="global", operator="median")

            # per channel peak detection based on threshold crossing
            recording_dict = preprocessed_rec if isinstance(preprocessed_rec, dict) else {None: preprocessed_rec} # handle multishank probes
            for shank_id, shank_recording in recording_dict.items():
                if shank_id is not None:
                    shank = f"{probe}_shank_{shank_id}"
                    self.stimulus_times[shank] = self.stimulus_times[probe]
                    self.labels[shank] = f"{self.labels[probe]} (shank {shank_id})"
                else:
                    shank = probe
              
                peaks = detect_peaks(shank_recording, method = "by_channel", method_kwargs = method_kwargs, job_kwargs = self.si_job_kwargs)
                crossing_times = (peaks["sample_index"] + f0) / fs
                crossing_channels = peaks["channel_index"]
                order = np.lexsort((crossing_times, crossing_channels)) # sort by channel first, then time
                crossing_times, crossing_channels = crossing_times[order], crossing_channels[order]
                channel_borders = np.flatnonzero(np.diff(crossing_channels)) + 1
                spikes[shank] = nap.TsGroup({int(channel_id): nap.Ts(peak_times) for channel_id, peak_times in zip(crossing_channels[np.r_[0, channel_borders]], np.split(crossing_times, channel_borders))})
                depth[shank] = shank_recording.get_channel_locations()[:, 1] # y location in µm from tip
                print(f"{self.labels[shank]}: {len(crossing_times)} threshold crossings on {len(spikes[shank])} channels")

        return spikes, depth


    def population_tuning(self, response_window, baseline_window, weigh_by_SNR = True, dB_range = None):
        # TODO: add other weighing option than weigh_by_SNR?
        """
        ------ Returns ------
        self.results: dict
            Keys probe
            Values dict with keys:
                channels
                tuning_matrix: frequency x channel matrix of normalized tuning curves
                significant: boolean
                weights: SNR-based weights for each channel
                population_tuning: array (len(self.unique_fqs)) with SNR-weighted population tuning curve
        """
        if dB_range is not None:
            trial_mask = (self.trial_dBs >= dB_range[0]) & (self.trial_dBs <= dB_range[1])
            print(f"Using only trials at {dB_range[0]} to {dB_range[1]} dB (n = {trial_mask.sum()} out of N = {len(self.trial_dBs)}).")
        else:
            trial_mask = np.ones_like(self.trial_dBs, dtype=bool)
            print(f"Using all {len(self.trial_dBs)} trials.")

        self.results = {}
        for shank, spikes in self.spikes.items():
            trials = nap.Ts(self.stimulus_times[shank])
            response_rates = firing_rate_per_trial(spikes, trials, response_window).values
            baseline_rates = firing_rate_per_trial(spikes, trials, baseline_window).values

            tuning_matrix = np.zeros((len(self.unique_fqs), response_rates.shape[1]))
            for fq_i, fq in enumerate(self.unique_fqs):
                tuning_matrix[fq_i] = (response_rates[trial_mask & (self.trial_fqs == fq)] - baseline_rates[trial_mask & (self.trial_fqs == fq)]).mean(0) # TODO: use average_trial_firing_rates function here
            tuning_matrix = gaussian_filter1d(tuning_matrix, 0.75, axis=0) # smooth across fqs
            tuning_matrix = np.clip(tuning_matrix, 0, None) # clip each channel to positive values only
            tuning_matrix = tuning_matrix / np.clip(tuning_matrix.max(0), 1e-9, None) # normalize each channel

            p_value = np.nan_to_num(ttest_rel(response_rates[trial_mask], baseline_rates[trial_mask], axis=0, alternative="greater").pvalue, nan = 1.0) # paired t-test
            significant = fdrcorrection(p_value, alpha=0.05)[0] # fdr correction across channels
            if weigh_by_SNR:
                evoked_response = (response_rates - baseline_rates)[trial_mask]
                snr = evoked_response.mean(axis = 0) / (evoked_response.std(axis =0, ddof=1) / np.sqrt(len(evoked_response)) + 1e-9)
                weights = np.clip(snr, 0, None)                                                # dead channels get weight ~0
            else:
                weights = significant.astype(float)

            self.results[shank] = dict(channels = np.asarray(spikes.index), tuning_matrix = tuning_matrix, significant = significant, weights = weights,
                            population_tuning = (tuning_matrix * weights).sum(axis = 1) / max(weights.sum(), 1e-9)) # SNR-weighted sum across channels, normalized by total weight

        for shank, probe_result in self.results.items():
            print(f"{self.labels[shank]}: {probe_result['significant'].sum()}/{len(probe_result['significant'])} channels significant responses to sounds\n"
                f"Population peak response at {self.unique_fqs[probe_result['population_tuning'].argmax()]:.0f}Hz")

        return self.results
    

    def select_oddball_pair(self, deltaF = 0.5):
        # currently done across probes
        n_steps = int(round(deltaF / np.median(np.diff(np.log2(self.unique_fqs)))))
        population_tuning = np.array([probe_result["population_tuning"] for probe_result in self.results.values()])
        lowest_center, highest_center = population_tuning[:, :-n_steps], population_tuning[:, n_steps:]
        score = np.minimum(lowest_center, highest_center).min(0) + 1e-3 * (lowest_center + highest_center).mean(0)
        best_lower = int(score.argmax())
        self.oddball_pair = (self.unique_fqs[best_lower], self.unique_fqs[best_lower + n_steps])

        print(f"Oddball pair: {self.oddball_pair[0]:.0f}Hz & {self.oddball_pair[1]:.0f}Hz")


    def overview_plot(self, weigh_by_SNR = True, significant_channel_color = "green", tuning_cmap = "viridis"):
        # TODO: only add last if pick oddball pair is True
        # TODO: option to not weigh heatmap by SNR, show pure
        # TODO: option to overlay second plot on first plot, color significant channels pink (e.g.: "#fc0398", "#f83687", "#FC1494", see which one is most salient)
        # TODO: sharey for axes 0 & 1
        log_fqs = np.log2(self.unique_fqs / 1000)
        for shank, shank_result in self.results.items():
            fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
            depth = self.depth[shank][shank_result["channels"]]
            tuning_matrix = shank_result["tuning_matrix"]
            order = np.argsort(depth)
            if weigh_by_SNR:
                weights = np.clip(shank_result["weights"] / max(np.percentile(shank_result["weights"], 95), 1e-9), 0, 1)
            else:
                weights = np.ones_like(shank_result["weights"])
  
            ax[0].imshow((tuning_matrix * weights)[:, order].T, aspect = "auto", origin = "lower", cmap = tuning_cmap, extent=[log_fqs[0] - .125, log_fqs[-1] + .125, depth.min(), depth.max()])
            ax[0].set(title=f"Tuning" + (" (weighted by channel SNR, " if weigh_by_SNR else " (") + f"{len(shank_result['channels'])} channels)", ylabel="Depth from tip (µm)")
      
            ax[1].scatter(log_fqs[tuning_matrix.argmax(axis = 0)], depth, s = 10, color = np.where(shank_result["significant"], significant_channel_color, "lightgrey"))
            ax[1].set(title=f"Best frequency per channel", ylabel="Depth from tip (µm)")
            ax[1].legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor="lightgrey", markersize=6, label="No significant\nresponses to sound")], bbox_to_anchor=(1, 1),
                         loc="upper right", frameon = False)

            ax[2].bar(log_fqs, shank_result["population_tuning"], width=0.2, color="lightgrey")
            if self.oddball_pair is not None:
                is_chosen_frequency = np.isin(self.unique_fqs, self.oddball_pair)
                ax[2].bar(log_fqs[is_chosen_frequency], shank_result["population_tuning"][is_chosen_frequency], width=0.2, color = significant_channel_color)
            ax[2].set(title=("SNR-weighted " if weigh_by_SNR else "") + "population tuning" + ("\n(chosen oddball pair highlighted)" if self.oddball_pair is not None else ""),
                        ylabel="Mean fraction of channel maximum")

            for a in ax:
                a.set_xticks(log_fqs[::4]); a.set_xticklabels([f"{fq/1000:g}" for fq in self.unique_fqs[::4]]); a.set_xlabel("Frequency (kHz)")

            fig.suptitle(f"{self.labels[shank]}")
            sns.despine()
            fig.tight_layout()
            plt.show()