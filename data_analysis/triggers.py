import numpy as np
import spikeinterface.extractors as si_extractors
from pathlib import Path
from typing import Literal
from concurrent.futures import ThreadPoolExecutor

from .utilities import check_streams, get_probe_name


class TriggerData:
    def __init__(self, recording_path, trigger_channels: dict | list, output_folder = None, expected_triggers: dict = None,
                 data_acquisition_system: Literal["NI", "OneBox (not implemented yet)"] = "NI",
                 extraction_method: Literal["threshold_median", "fixed_threshold", "digital (not implemented yet)"] = "fixed_threshold",
                 online_analysis = False, overwrite_existing_data = False, recording_software = "spikeGLX", **extraction_kwargs):
        # TODO: enable input from catGT/TPrime to tranform into this format & save, then you can run check trigger n, @classmethod from_catgt(path)
        # TODO: enable dict input for extraction kwargs for different trigger types?
        # TODO: check & implement extraction from digital channels (extraction_method = digital)
        """
        Parameters
        ----------
        recording_path : Path
        trigger_channels : dict or list
            Dictionary containg trigger types as keys and corresponding NIDQ channel_ids as values, defined in parameters.py
            Alternatively list of channel_ids
        output_folder : Path | None (default: None)
            If None extracted trigger data won't be loaded from existing file or saved
        expected_triggers : dict
            Dict with expected numbers of triggers for each trigger type
            Key names indicate trigger types and should match key names in trigger_channels dict or values in trigger_channels list
        data_acquisition_system : Literal["NI", "OneBox (not implemented yet)"] (default: "NI")
        extraction_method : Literal["threshold_median", "fixed_threshold", "digital (not implemented yet)"] (default: "fixed_threshold")
        online_analysis : bool (default: False)
            If True length of streams will be adjusted accordingly, TriggerData will beextracted from recording and won't be saved
        overwrite_existing_data : bool (default: False)
        recording_software : Literal["spikeGLX", "OpenEphys (not implemented yet)"] (default: "spikeGLX")
        extraction_kwargs
            Possible kwargs for trigger extraction are:
            minimum_trigger_duration: float (default: None)
                If provided, triggers shorter than minimum_trigger_duration (in seconds) are ignored
            threshold_std: float (default: 2)
                Used with extraction_method = "threshold_median"
            threshold_volt: float (default: 1)
                Used with extraction_method = "fixed_threshold"
            genuine_threshold_volt: float (default: None)
                If provided, triggers are only considered genuine if they exceed genuine_threshold_volt

        ------ Returns ------
        Keys are trigger_type (as specified in trigger_channels dict) or channel_id (as specified in trigger_channels list)
        self.trigger_type -> onsets
        self.offsets["trigger_type"] # offsets
        self.onsets["trigger_type"] # same as self.trigger_type

        self.sync_pulses -> dict with keys "triggers" and probe names for probe0 to probeN, values are sync pulse times in seconds for that stream
        """
        default_extraction_kwargs = {"minimum_trigger_duration": None, "threshold_std": 2, "threshold_volt": 1, "genuine_threshold_volt": None}
        self.recording_path = Path(recording_path)
        self.recording_name = self.recording_path.name
        if isinstance(trigger_channels, list):
            trigger_channels = {channel_id: channel_id for channel_id in trigger_channels}
        self.trigger_channels = trigger_channels
        self.output_path = Path(output_folder)/f"{self.recording_path.name}_trigger_times.npz" if output_folder is not None else None
        if self.output_path is None and not online_analysis:
            print("\033[33mWarning: No output_folder provided, trigger times will not be saved!\033[0m")
        self.expected_triggers = expected_triggers
        self.extraction_method = extraction_method
        if unknown_kwargs := set(extraction_kwargs) - set(default_extraction_kwargs):
            raise TypeError(f"Unknown extraction kwarg(s): {unknown_kwargs}, please choose from: {list(default_extraction_kwargs)}")
        self.extraction_kwargs = {**default_extraction_kwargs, **extraction_kwargs} # overwrite defaults
        self.online_analysis = online_analysis
        self.recording_software = recording_software

        match data_acquisition_system:
            case "NI":
                self.trigger_stream = "nidq"
                self.trigger_sync_channel = "nidq#XD0"
            # case "OneBox (not tested yet)":
            # TODO: add onebox support once you know what data structure looks like
            #     self.trigger_stream = "obx0"
            #     self.trigger_sync_channel = "obx0#SY0"
            case _:
                raise ValueError(f"Data acquisition system {data_acquisition_system} not implemented yet, please choose from: 'NI' or add support.")

        if self.output_path is not None and self.output_path.exists() and not overwrite_existing_data and not online_analysis:
            self._load_existing_trigger_data()
            print(f"Loaded existing trigger times from {self.output_path}")
        else:
            self._extract_trigger_times() #assigns self.onsets, self.offsets
            self.check_trigger_n(self.expected_triggers)
            self._extract_sync_pulse_times() # assigns self.sync_pulses
            if self.output_path is not None and not online_analysis:
                self._save_trigger_times()

        for trigger_type, onsets in self.onsets.items():
            setattr(self, trigger_type, onsets)


    def check_trigger_n(self, expected_triggers):
        """
        Checks if number of extracted triggers matches number of expected triggers.

        Parameters
        ----------
        expected_triggers : dict
            Keys are trigger types, values are the expected number of triggers.
                The keys should match keys in trigger_channels dict in configuration file.
        """        
        for trigger_type, onsets in self.onsets.items():
            n_triggers = len(onsets)
            if expected_triggers is None:
                print(f"Warning: Found {n_triggers} triggers for {trigger_type}, but no expected triggers provided. Skipping check.")
                continue

            try:
                expected_n = expected_triggers[trigger_type]
            except:
                raise KeyError(f"Trigger type {trigger_type} not found in expected_triggers, please make sure keys in trigger channels (see configuration file) and expected triggers dict match.")
            if n_triggers != expected_n:
                raise ValueError(f"Number of {trigger_type} triggers ({n_triggers}) does not match amount of expected triggers ({expected_n})!")
            else:
                print(f"Number of {trigger_type} triggers matches expected amount ({int(expected_n)})")

    
    def insert_triggers(self, trigger_type: str, insertion_array, SOAs, inserted_trigger_duration = None, tolerance = 0.005):
        """
        Inserts artificial trigger onsets (e.g.: for omission trials), returns new trigger onsets

        Parameters
        ----------
        trigger_type: str
            Type of trigger to insert
        insertion_array: array-like
            Triggers are inserted where array is True, where False detected triggers are used
        SOAs: array-like
            Triggers are inserted at SOA of previous trial, must be same length as bool_array
            i -> SOA to trial i+1
        inserted_trigger_duration
        """
        # TODO: add methods e.g.: just by index?, also add method do remove triggers?
        if len(insertion_array) != len(SOAs):
            raise ValueError(f"Length of insertion_array ({len(insertion_array)}) does not match length of SOAs ({len(SOAs)}). Each row should correspond to one trial.")
        if (~insertion_array).sum() != len(self.onsets[trigger_type]):
            raise ValueError(f"Number of regular trials ({(~insertion_array).sum()}) does not match number of recorded {trigger_type} triggers ({len(self.onsets[trigger_type])}).")

        onsets_new = np.full(len(insertion_array), np.nan)
        onsets_new[~insertion_array] = self.onsets[trigger_type]
        for trial_i in np.flatnonzero(insertion_array): # indices of insertion trials
            onsets_new[trial_i] = onsets_new[trial_i - 1] + SOAs[trial_i - 1]

        # check if trials after insertion are where predicted based on SOA
        follows_insertion = np.flatnonzero(insertion_array[:-1] & ~insertion_array[1:]) + 1 # accounts for multiple consecutive insertions
        deviations = np.abs(onsets_new[follows_insertion] - (onsets_new[follows_insertion - 1] + SOAs[follows_insertion - 1]))
        if (deviations > tolerance).any():
            raise ValueError(f"{(deviations > tolerance).sum()} of {len(deviations)} recorded {trigger_type} triggers following an insertion deviate from predicted onset "
                             f"by > {tolerance * 1000:g} ms. Check alignment of insertion_array and SOAs.")

        if inserted_trigger_duration is None:
            print(f"Inserted trigger duration is None, estimating from median of recorded {trigger_type} trigger durations.")
            inserted_trigger_duration = np.median(self.offsets[trigger_type] - self.onsets[trigger_type])
        offsets_new = onsets_new + inserted_trigger_duration
        offsets_new[~insertion_array] = self.offsets[trigger_type]

        print(f"{insertion_array.sum()} {trigger_type} trigger(s) inserted into returned arrays (new N = {len(onsets_new)}).")
        return onsets_new, offsets_new


    def _trigger_times_from_analogue(self, recording_software = "spikeGLX"):
        """
        Returns onset and offset times for each trigger type.

        ------ Returns ------
        trigger_onset_times, trigger_offset_times: dicts
            Keys trigger types, values arrays of onset/offset times in seconds
        """
        match recording_software:
            case "spikeGLX":
                trigger_stream = si_extractors.read_spikeglx(self.recording_path, stream_id = self.trigger_stream)
            case _:
                raise ValueError(f"Unknown recording software {recording_software}, please choose from: 'spikeGLX' or add support.")
        
        self.trigger_sampling_rate = trigger_stream.get_sampling_frequency()
            
        trigger_onset_times, trigger_offset_times = {}, {}
        for trigger_type, channel_id in self.trigger_channels.items():  
            trigger_channel = trigger_stream.get_traces(channel_ids = [channel_id], return_in_uV = True).squeeze() / 1e6 # return in volts
            
            match self.extraction_method:
                case "threshold_median":
                    threshold = np.median(trigger_channel) + self.extraction_kwargs["threshold_std"] * np.std(trigger_channel) # threshold threshold_std stds above median
                case "fixed_threshold":
                    threshold = self.extraction_kwargs["threshold_volt"]
                case _:
                    raise ValueError(f"Threshold method {self.extraction_method} not known, please choose from: 'threshold_median', 'fixed_threshold', or add other method.")

            # get rise/fall times
            binary_channel = trigger_channel >= threshold # 1 if > threshold, 0 if <= threshold
            binary_channel = np.concatenate([[0], binary_channel, [0]]) # also detects if trigger signal already high at t=0/still high at end of recording
            transitions = np.diff(binary_channel)
            onsets = np.where(transitions > 0)[0] # first high sample
            offsets = np.where(transitions < 0)[0] # first low sample
           
            # if "genuine_threshold_volt" is provided -> check if peak is high enough
            if self.extraction_kwargs["genuine_threshold_volt"] is not None:
                genuine = [trigger_channel[onset:offset].max() >= self.extraction_kwargs["genuine_threshold_volt"] for onset, offset in zip(onsets, offsets)]
                onsets, offsets = onsets[genuine], offsets[genuine]

            if self.extraction_kwargs["minimum_trigger_duration"] is not None:
                is_long_enough = (offsets - onsets) / self.trigger_sampling_rate >= self.extraction_kwargs["minimum_trigger_duration"]
                onsets, offsets = onsets[is_long_enough], offsets[is_long_enough]

            trigger_onset_times[trigger_type] = onsets / self.trigger_sampling_rate
            trigger_offset_times[trigger_type] = offsets / self.trigger_sampling_rate

        return trigger_onset_times, trigger_offset_times


    def _trigger_times_from_digital(self, digital_channel, sampling_rate, bit = 0, check_min_duration = True): # returns arrays of trigger onset/offset times
        # TODO: check correct bit based on acquisition system/software
        binary_channel = (digital_channel >> bit) & 1
        binary_channel = np.concatenate([[0], binary_channel, [0]]) # also detects if trigger signal already high at t=0/still high at end of recording
        transitions = np.diff(binary_channel)
        onsets = np.where(transitions > 0)[0] # first high sample
        offsets = np.where(transitions < 0)[0] # first low sample
             
        if check_min_duration and self.extraction_kwargs["minimum_trigger_duration"] is not None:
            is_long_enough = (offsets - onsets) / sampling_rate >= self.extraction_kwargs["minimum_trigger_duration"]
            onsets = onsets[is_long_enough]
            offsets = offsets[is_long_enough]

        return onsets / sampling_rate, offsets / sampling_rate


    def _extract_trigger_times(self):
        """
        Assigns self.onsets, self.offsets (in trigger clock time) -> {"stimulus_A_triggers": array([...]), "stimulus_B_triggers": array([...]), ...}                                                                               
        """
        #TODO: loop over trigger types maybe better here not in ._trigger_times_from_analogue(), this way it also works for digital trigger extraction
        if self.extraction_method != "digital":
            self.onsets, self.offsets = self._trigger_times_from_analogue() # also assigns self.trigger_sampling_rate
        else:
            raise NotImplementedError("Digital trigger extraction not tested yet, please use analogue trigger extraction.")
            # TODO: check if works as intended
            self.onsets, self.offsets = self._trigger_times_from_digital()


    def _extract_sync_pulse_times(self):
        """
        Extracts sync pulse times from probe sync channels & assigns self.sync_pulses -> {"triggers": array([...]), "imec0": array([...]), ..., "imecN": array([...])} 

        ------ Returns ------
        sync_pulse_dict
            Keys "triggers" and probe names from probe0 to probeN
            Values are sync pulse times in seconds for that stream
        """
        match self.recording_software:
            case "spikeGLX":
                sync_streams = check_streams(self.recording_path, ".ap-SYNC", verbose = True) # checks how many probes
                probe_sync_bit = 6
            case _:
                raise ValueError(f"Recording software {self.recording_software} is unknown, please choose from: 'spikeGLX' or add support.")
        
        print("Extracting sync pulse times from recording...")
        streams = {stream_id: si_extractors.read_spikeglx(self.recording_path, stream_id=stream_id) for stream_id in [*sync_streams, self.trigger_stream]}
        with ThreadPoolExecutor(max_workers=len(streams)) as executor:
            sync_trace_futures = {stream_id: executor.submit(stream.get_traces,
                                    channel_ids = [self.trigger_sync_channel if stream_id == self.trigger_stream else stream.channel_ids[0]]) # only one sync channel -> [0]
                                    for stream_id, stream in streams.items()}
        sync_pulse_times = {stream_id: self._trigger_times_from_digital(digital_channel = future.result().squeeze(),
                                                                        sampling_rate = streams[stream_id].get_sampling_frequency(),
                                                                        bit = 0 if stream_id == self.trigger_stream else probe_sync_bit,
                                                                        check_min_duration = False)[0] # [0] -> onsets
                                for stream_id, future in sync_trace_futures.items()}

        if self.online_analysis: # when analysis is done online, the channels are read at different times (-> differ in length), therefore need to truncate to shortest length
            n_common = min(len(timepoint) for timepoint in sync_pulse_times.values())
            sync_pulse_times = {stream_id: timepoint[:n_common] for stream_id, timepoint in sync_pulse_times.items()}
            if any(np.abs(timepoint - sync_pulse_times[self.trigger_stream]).max() > 0.5 for timepoint in sync_pulse_times.values()): # pulses of the streams must match one-to-one
                raise ValueError(f"Probe and NIDQ sync pulses do not match.")

        sync_pulse_dict = {get_probe_name(stream_id, recording_software = self.recording_software): sync_pulse_times[stream_id] for stream_id in sync_streams}
        sync_pulse_dict["triggers"] = sync_pulse_times[self.trigger_stream]

        self.sync_pulses = sync_pulse_dict


    def _save_trigger_times(self): # save as npz
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        arrays_to_save = {f"{mode}/{trigger_type}": times
                          for mode, times_per_type in (("onsets", self.onsets), ("offsets", self.offsets))
                                for trigger_type, times in times_per_type.items()}
        arrays_to_save.update({f"sync_pulses/{stream_name}": pulse_times
                               for stream_name, pulse_times in self.sync_pulses.items()})
        np.savez(self.output_path, **arrays_to_save)
        print(f"Saved trigger times to {self.output_path}")


    def _load_existing_trigger_data(self):
        self.onsets, self.offsets, self.sync_pulses = {}, {}, {}
        with np.load(self.output_path) as saved_trigger_times:
            for key in saved_trigger_times.files:
                mode, name = key.split("/", 1) # maxsplit 1 -> trigger types may contain "/"
                getattr(self, mode)[name] = saved_trigger_times[key]


    @classmethod
    def from_file(cls, filepath):
        # TODO: once you have added from_catgt() method split into from_npz() and from_catgt()
        """
        Loads TriggerData from existing .npz file.

        Parameters
        ----------
        filepath : Path

        Returns
        -------
        TriggerData
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"No saved trigger data found under {filepath}.")
        trigger_data = cls.__new__(cls)
        trigger_data.output_path = filepath
        trigger_data.recording_name = filepath.name.removesuffix("_trigger_times.npz")
        trigger_data._load_existing_trigger_data()
        for trigger_type, onsets in trigger_data.onsets.items():
            setattr(trigger_data, trigger_type, onsets)
        print(f"Loaded existing trigger times from {filepath}")
        return trigger_data


    @classmethod
    def from_catgt(cls, filepath):
        #TODO: implement this
        raise NotImplementedError("Still needs to be implemented")