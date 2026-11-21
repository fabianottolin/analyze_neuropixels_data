import spikeinterface.preprocessing as si_preprocessing
from spikeinterface.core import load as si_load
from pathlib import Path
from utility_functions import determine_optimal_n_jobs

class WidebandToLFP:
    nsync = 0

    def __init__(self, recording, lfp_sampling_frequency = 2500, fq_min = 1.0, fq_max = 300.0, save_path = None, overwrite_existing_data = False):
        load_existing_file = save_path is not None and Path(save_path).exists() and not overwrite_existing_data
        if load_existing_file: # if LFP already exists load it
            try:
                print(f"Loading existing LFP data from {save_path}.")
                self.lfp_recording = si_load(save_path)
            except Exception as error: # handle incomplete saved files
                print(f"\033[33mWarning: Could not load existing LFP data ({type(error).__name__}: {error}), extracting again\033[0m")
                overwrite_existing_data = True
                load_existing_file = False
        
        if not load_existing_file:
            print("Extracting LFP data from wideband recording...")
            recording = si_preprocessing.resample(recording, resample_rate = lfp_sampling_frequency)
            self.lfp_recording = si_preprocessing.bandpass_filter(recording, freq_min = fq_min, freq_max = fq_max,
                                ignore_low_freq_error=True) # (see https://spikeinterface.readthedocs.io/en/stable/forhowto/plot_extract_lfps.html)

            if save_path is not None:
                print(f"Saving LFP data to {save_path}\n")
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                self.lfp_recording = self.lfp_recording.save(folder=save_path, format="binary", chunk_duration="30s", n_jobs=determine_optimal_n_jobs(), progress_bar=True,
                                                                 overwrite = overwrite_existing_data) # large chunks -> avoid filter edge artifacts & margin overhead

        self.fs = self.lfp_recording.sampling_frequency
        self.ns = self.lfp_recording.get_num_samples()
        self.nc = self.lfp_recording.get_num_channels()

    def __getitem__(self, key):
        sample_slice, channel_slice = key
        traces_in_uV = self.lfp_recording.get_traces(start_frame=sample_slice.start, end_frame=sample_slice.stop, return_in_uV=True)
        return traces_in_uV[:, channel_slice] * 1e-6  # spikeglx.Reader returns Volts