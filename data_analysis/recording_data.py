import pandas as pd
import numpy as np
import spikeinterface as si
import pynapple as nap

from typing import Literal
from scipy.interpolate import interp1d
from pathlib import Path
from .triggers import TriggerData
from .utilities import save_pkl, load_pkl


def get_curation_labels(analyzer, curation_method: Literal["bombcell", "simple_thresholds", None] = None):
    match curation_method:
        case "bombcell" | "simple_thresholds":
            return analyzer.sorting.get_property(f"{curation_method}_label")
        case None:
            return [None] * len(analyzer.unit_ids)
        case _:
            raise ValueError(f"Curation method {curation_method} not recognized.\nPlease choose from: None, bombcell, simple_thresholds")


def sync_streams(sync_pulses, probe_name, spike_times = None):
    """
    Transforms spike times into trigger channel clock.

    ------ Parameters ------
    sync_pulses: dict
        Keys "triggers" and probe_name
    probe_name: str
    spike_times: array-like (default: None)
        If provided, fucntion returns spike times transformed into trigger channel clock.
        If not provided, the interpolant function is returned.

    ------ Returns ------
    interpolant_probe_to_trigger if spike_times is None (default)
    spikes_synced if spike_times is not None
    """
    if "triggers" not in sync_pulses or probe_name not in sync_pulses:
        raise KeyError(f"Sync pulses for probe 'triggers' or '{probe_name}' not found in sync_pulses dictionary.")

    interpolant_probe_to_trigger = interp1d(sync_pulses[probe_name], sync_pulses["triggers"], kind = "linear", fill_value = "extrapolate") # piecewise linear interpolation
    if spike_times is None:
        return interpolant_probe_to_trigger
    return interpolant_probe_to_trigger(spike_times)


def get_spikes_tsgroup(analyzer, sync_pulses: dict = None, probe: str = None, curation_labels: Literal["bombcell", "simple_thresholds", None] = None):
    """
    Returns pynapple TsGroup object with unit ids as index, spike times and metadata: depth.

    ------ Parameters ------
    analyzer: spikeinterface SortingAnalyzer object or path to spikeinterface sorting analyzer object
    sync_pulses: dict (default: None)
    probe: str (default: None)
    curation_labels: Literal["bombcell", "simple_thresholds", None] (default: None)
        Curation method whichs labels are included as metadata in the returned TsGroup
        Select None if you don't want to include curation labels in the metadata
    """
    if not isinstance(analyzer, si.SortingAnalyzer):
        analyzer = si.load(analyzer)
    
    if sync_pulses is None:
        print("\033[33mWarning: No sync_pulses provided. Spike times will not be synced to trigger channel clock.\033[0m\n")
        spike_times = [analyzer.sorting.get_unit_spike_train(unit, segment_index=0) / analyzer.sampling_frequency for unit in analyzer.unit_ids] # in seconds
    elif probe is None:
        raise ValueError("probe is needed to sync spike times with sync_pulses.")
    else:
        probe_interpolant = sync_streams(sync_pulses, probe)
        spike_times = [probe_interpolant(analyzer.sorting.get_unit_spike_train(unit, segment_index=0) / analyzer.sampling_frequency) for unit in analyzer.unit_ids] # in synced seconds

    unit_labels = get_curation_labels(analyzer, curation_labels)

    unit_df = pd.DataFrame({"unit_id": analyzer.unit_ids,
                    "depth": analyzer.get_extension("unit_locations").get_data()[:, 1], # 1 -> y coordinate
                    "label": unit_labels,
                    "spike_times": spike_times}) # in seconds

    timestamp_dict = {row["unit_id"]: nap.Ts(row["spike_times"]) for _, row in unit_df.iterrows()} # convert data to dict of Ts objects, keys are unit ids (integer convertible)
    spikes_group = nap.TsGroup(data = timestamp_dict, metadata=unit_df.set_index("unit_id")[["depth", "label"]])
    return spikes_group



class ProbeRecording:
    # TODO: cant you get probe from analyzer automatically?
    # do i need to save some more metadata or does this go into recording
    """
    Contains data of a single probe recording
    """
    def __init__(self, probe: str, analyzer, sync_pulses: dict, curation_labels: Literal["bombcell", "simple_thresholds", None] = None, region = None):
        if probe not in sync_pulses:
            raise KeyError(f"No sync pulses for probe '{probe}' in this recording, available: {[name for name in sync_pulses if name != 'triggers']}.")

        #TODO: add recording name here as well?
        self.probe = probe
        self.region = region
        self.spikes = get_spikes_tsgroup(analyzer, sync_pulses, probe, curation_labels) # stores spike times synced to trigger channel clock

    def __repr__(self):
        label_counts = self.spikes["label"].value_counts(dropna = False) # dropna=False -> also counts units without label (None/NaN)
        label_information = ", ".join(f"'{label}': {n_units}" for label, n_units in label_counts.items())
        return f"ProbeRecording({self.probe}: {len(self.spikes)} units ({label_information}))"

    def drop_units_by_label(self, units_to_remove: list | str):
        if isinstance(units_to_remove, str):
            units_to_remove = [units_to_remove]
        drop = self.spikes["label"].isin(units_to_remove)
        n_dropped = drop.sum()
        self.spikes = self.spikes[~drop]
        print(f"Dropped {n_dropped} units labeled '{units_to_remove}'.")


    def keep_units_by_label(self, units_to_keep: list | str):
        if isinstance(units_to_keep, str):
            units_to_keep = [units_to_keep]
        keep = self.spikes["label"].isin(units_to_keep)
        n_dropped = (~keep).sum()
        self.spikes = self.spikes[keep]
        print(f"Dropped {n_dropped} units not labeled '{units_to_keep}'.")



class RecordingData:
    """
    Contains all data associated with a recording session

    Attributes
    ----------
    stimulus_types : list
        List of all trigger types associated with this recording
        Individual pynapple IntervalSets can be accessed via .trigger_type for trigger_type in .stimulus_types
    probes : list
        List of all probes associated with this recording
        Individual ProbeRecording objects can be accessed via .probe_name for probe_name in .probes
    """
    # TODO: create TriggerData automatically on init? @classmethod?
        # then store .triggers so you can insert etc.
    
    def __init__(self, triggers: TriggerData, stimulus_events: dict, duration: dict = None, paired_trigger_types: list = None, 
                 analyzers: dict = None, curation_labels: Literal["bombcell", "simple_thresholds", None] = None,
                 region: dict = None, recording_identifier: str = None):
        """
        Parameters
        ----------
        triggers : TriggerData
        stimulus_events : dict
            Keys are trigger types, values are pandas DataFrames containing stimulus metadata for each trial
        duration : dict (default: None)
            Keys are trigger types, values are column names in stimulus_events DataFrames or arrays containing stimulus durations
            Can also be changed manually later via .change_duration()
        paired_trigger_types : list (default: None)
            List of trigger types where first trigger indicates onset and second trigger indicates offset
        analyzers : dict (default: None)
            Keys are probe names, values are spikeinterface SortingAnalyzer objects or paths to spikeinterface sorting analyzer objects associated for that recording
            Can also be added manually later via .add_probe()
        curation_labels : Literal["bombcell", "simple_thresholds", None] (default: None)
            Labels are included as metadata in the returned TsGroup
            If None no curation labels are included in metadata
        region : dict (default: None)
            Keys are probe names, values are brain regions associated with that probe
        recording_identifier : str (default: None)
            Optional identifier for the recording
            If None recording name from triggers.recording_name is used
        """
        if paired_trigger_types is None: paired_trigger_types = []
        if isinstance(paired_trigger_types, str): paired_trigger_types = [paired_trigger_types]
        if duration is None: duration = {}
        if analyzers is None: analyzers = {}
        if region is None: region = {}
        if paired_but_duration := set(paired_trigger_types) & duration.keys():
            raise ValueError(f"Trigger types {sorted(paired_but_duration)} are paired but have an indicated duration (paired durations are defined by their end triggers).\nIf you want to change duration of paired triggers, use 'change_duration' method.")
        if unknown_probes := region.keys() - analyzers.keys():
            raise ValueError(f"Probe(s) {sorted(unknown_probes)} in region dict but not in analyzer dict ({sorted(analyzers)}).")

        self.recording_identifier = recording_identifier if recording_identifier is not None else triggers.recording_name

        self.probes = []
        for probe, analyzer in analyzers.items(): # add spikes
            self.add_probe(probe, analyzer, triggers, region.get(probe, None), curation_labels)
        
        self._assign_metadata_to_triggers(triggers, stimulus_events, duration, paired_trigger_types) # add trigger information


    def __repr__(self):
        return f"RecordingData({self.recording_identifier}, probes: {self.probes}, stimulus types: {self.stimulus_types})\n"


    def __getitem__(self, key):
        if key not in self.stimulus_types and key not in self.probes:
            raise KeyError(f"'{key}' is neither stimulus type ({self.stimulus_types}) nor probe ({self.probes}). If you have added custom attributes use RecordingData.<attribute> to access them.")
        return getattr(self, key)


    def __iter__(self):
        for probe in self.probes:
            yield probe, getattr(self, probe)


    def add_probe(self, probe, analyzer, triggers, region = None, curation_labels = None, overwrite = False):
        # TODO: some checks that no false probes are added to same recording
        """
        Parameters
        ----------
        probe: str
            Name of the probe
        analyzer: spikeinterface SortingAnalyzer object or path to spikeinterface sorting analyzer object
        triggers: TriggerData
            TODO: maybe pass sync_pulses dict directly?
        overwrite : bool (default: False)
            If True, existing probes are overwritten when adding new probes with same name
        """
        if probe in self.probes:
            if not overwrite:
                raise ValueError(f"Probe '{probe}' already exists in this recording. Use 'overwrite=True' to replace it.")
            else:
                print(f"Overwriting existing data for probe '{probe}'.")
        else:
            self.probes.append(probe)

        setattr(self, probe, ProbeRecording(probe, analyzer, triggers.sync_pulses, curation_labels, region))


    def _assign_metadata_to_triggers(self, triggers: TriggerData, stimulus_events: dict, duration: dict = None, paired_trigger_types: list = None):
        # TODO: also make optional at init?
        if not isinstance(stimulus_events, dict):
            raise ValueError(f"'stimulus_events' must be a dictionary, got {type(stimulus_events)}.")
            # TODO: automatically convert array like/dict to df? (but print that being converted)

        if triggers.onsets.keys() != stimulus_events.keys():
            raise ValueError(f"Trigger types in stimulus_events {sorted(stimulus_events)} do not match extracted trigger types {sorted(triggers.onsets)}.")
        if unknown_type := duration.keys() - stimulus_events.keys():
            raise ValueError(f"Trigger type(s) {sorted(unknown_type)} in duration not in trigger types {sorted(stimulus_events)}.")
        if unknown_type := set(paired_trigger_types) - stimulus_events.keys():
            raise ValueError(f"paired_trigger_types {sorted(unknown_type)} not in trigger types {sorted(stimulus_events)}.")

        self.stimulus_types = []
        for trigger_type, stimulus_metadata in stimulus_events.items():
            if not isinstance(stimulus_metadata, pd.DataFrame):
                raise ValueError(f"Stimulus metadata for trigger type '{trigger_type}' must be a pandas DataFrame, got {type(stimulus_metadata)}.")
                #TODO: automatically convert array like to df?
            onsets = triggers.onsets[trigger_type]

            type_is_paired = ""
            if trigger_type in paired_trigger_types:
                stimulus_start, stimulus_end = onsets[0::2], onsets[1::2]
                type_is_paired = "(paired)"
            elif (custom_duration := duration.get(trigger_type, None)) is not None:
                durations = stimulus_metadata[custom_duration] if isinstance(custom_duration, str) else custom_duration
                stimulus_start, stimulus_end = onsets, onsets + durations
            else:
                print(f"Warning: Using trigger offsets for duration of '{trigger_type}'. Provide durations or specify trigger type in paired_trigger_types if this is unintended. Alternatively you can adjust durations later via '.change_durations()'")
                stimulus_start, stimulus_end = onsets, triggers.offsets[trigger_type]

            if len(stimulus_metadata) != len(stimulus_start) != len(stimulus_end):
                raise ValueError(f"Stimulus metadata for trigger type '{trigger_type}' has {len(stimulus_metadata)} rows, but there are {len(onsets)} {type_is_paired} triggers.")

            setattr(self, trigger_type, nap.IntervalSet(start = stimulus_start, end = stimulus_end, metadata = stimulus_metadata.reset_index(drop = True)))
            self.stimulus_types.append(trigger_type)

        print(f"Attributes {', '.join(stimulus_events.keys())} created.")


    def change_duration(self, stimulus_type, durations):
        """
        Parameters
        ----------
        duration_metadata: str or array-like
        """
        if stimulus_type not in self.stimulus_types:
            raise ValueError(f"'{stimulus_type}' is not a stimulus type, choose from: {self.stimulus_types}.")

        intervals = getattr(self, stimulus_type)
        if isinstance(durations, str):
            durations = intervals.metadata[durations]
        setattr(self, stimulus_type, nap.IntervalSet(start = intervals.start, end = intervals.start + durations, metadata = intervals.metadata))



class ExperimentData:
    # TODO: define iter probes so you can loop over probes straight from ExperimentData object?
    """
    Contains all data associated with an experiment, including multiple recordings and probes.

    Attributes
    ----------

    Usage
    -----

    """
    def __init__(self, recordings: dict = None):
        """
        If initializing without arguments (default) add recordings later via .add_recording()
        Alternatively initialize using ExperimentData.from_file() to load existing object.

        Parameters
        ----------
        recordings : dict (default: None)
            Keys are recording names, values are RecordingData objects
        """
        if recordings is None: recordings = {}
        self.recordings = recordings

    def __len__(self):
        return len(self.recordings)

    def __repr__(self):
        total_n_probes = sum(len(recording_data.probes) for _, recording_data in self)
        return f"ExperimentData({len(self)} recording sessions ({total_n_probes} probe insertions): {list(self.recordings.keys())})"

    def __iter__(self):
        yield from self.recordings.items()


    def add_recording(self, recording_name: str, recording_data: RecordingData, overwrite = False):
        if not isinstance(recording_data, RecordingData):
            raise TypeError(f"recording_data must be an instance of RecordingData, got {type(recording_data).__name__}.")
        
        if recording_name in self.recordings:
            if not overwrite:
                raise ValueError(f"Recording '{recording_name}' already exists. Use 'overwrite=True' to replace it.")
            else:
                print(f"Overwriting existing recording '{recording_name}'.")
        self.recordings[recording_name] = recording_data


    def loop_over_probes(self):
        """
        Yields (recording_name, probe), recording_data, probe_data
        """
        # TODO: add region filter here or do manually
        for recording_name, recording_data in self.recordings.items():
            for probe, probe_data in recording_data:
                yield (recording_name, probe), recording_data, probe_data


    def save(self, path, file_format: Literal["pkl"] = "pkl"):
        # TODO: implement other format for long term storage, .pkl only safe as long as versions are the same
            # how do i handle custom things user added? -> save attributes separately in folder as npz and load accordingly?
        if not isinstance(path, Path): path = Path(path)

        match file_format:
            case "pkl":
                if path.suffix != ".pkl":
                    path = path.parent / f"{path.name}.pkl"
                path.parent.mkdir(parents = True, exist_ok = True)
                save_pkl(self, path.parent, path.name)
            case _:
                raise ValueError(f"File format '{file_format}' not supported. Please choose from: 'pkl'.")
        print(f"Saved ExperimentData to '{path}'")


    @classmethod
    def from_file(cls, path):
        """
        Parameters
        ----------
        path : str or Path
            Path to file containing saved ExperimentData
        """
        if not isinstance(path, Path): path = Path(path)
        
        match path.suffix:
            case ".pkl":
                return cls._from_pkl(path)
            case ".nwb":
                raise NotImplementedError("Loading from .nwb not implemented yet. Please use .pkl format for now.")
            case _:
                raise ValueError(f"File format '{path.suffix}' not supported. Please choose from: 'pkl'.")


    @classmethod
    def _from_pkl(cls, path):
        experiment_data = load_pkl(path)
        if not isinstance(experiment_data, cls):
            raise TypeError(f"{path} contains a {type(experiment_data).__name__}, not a {cls.__name__}.")
        return experiment_data


    # @classmethod
    # def _from_nwb(cls, path):
    #     pass