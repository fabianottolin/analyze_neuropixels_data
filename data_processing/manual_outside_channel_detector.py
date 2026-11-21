import matplotlib
import threading
import matplotlib.pyplot as plt
import ipywidgets as widgets
import numpy as np
import spikeinterface.extractors as si_extractors
from IPython.display import display
from spikeinterface.core import order_channels_by_depth
from pprint import pformat
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from utility_functions import check_probe_n, OutputPaths, load_json, save_json
from input_transformation import WidebandToLFP
from ibldsp.voltage import spikeglx
from ibldsp.plots import voltageshow


def check_backend(verbose = False):
    backend = matplotlib.get_backend()
    if verbose: print("Current backend:", backend)

    if "widget" not in backend.lower():
        raise RuntimeError("Interactive 'widget' backend is not active. Run `%matplotlib widget` in Jupyter before starting user interface.")


def initialize_recordings_dict(neuropixels_data):
    recordings = []
    for recording_path in neuropixels_data.recordings_to_process:
        
        ap_streams = check_probe_n(recording_path)
        recording_name = recording_path.name
        for probe_stream in ap_streams:
            
            probe = probe_stream.split(".")[0]

            extracted_recording = si_extractors.read_spikeglx(recording_path, stream_id=probe_stream)
            channel_groups = extracted_recording.get_channel_groups()
            channels_by_depth, _ = order_channels_by_depth(extracted_recording, dimensions="y")
            if len(np.unique(channel_groups)) > 1:
                print(f"{len(np.unique(channel_groups))} shanks detected in {recording_name} ({probe}).")
                for shank_id in np.unique(channel_groups):
                    recordings.append({"recording_name": recording_name, "recording_path": recording_path, "probe_stream": probe_stream, "probe": probe, "lfp_path": None, # no .lf.bin for NP2.0 probes
                                       "extracted_recording": extracted_recording, "shank_id": str(shank_id), "channel_indices": channels_by_depth[channel_groups[channels_by_depth] == shank_id],
                                       "output_folder": OutputPaths(neuropixels_data.local_output_folder, neuropixels_data.final_output_folder, recording_name, probe_stream)})
            else:
                path_lfp_binary = recording_path/f"{recording_name}_{probe}"/f"{recording_name}_t0.{probe}.lf.bin"
                recordings.append({"recording_name": recording_name, "recording_path": recording_path, "probe_stream": probe_stream, "probe": probe,
                                   "lfp_path": path_lfp_binary if path_lfp_binary.exists() else None, "extracted_recording": extracted_recording,
                                   "shank_id": None, "channel_indices": channels_by_depth,
                                   "output_folder": OutputPaths(neuropixels_data.local_output_folder, neuropixels_data.final_output_folder, recording_name, probe_stream)})
    return recordings


def get_lfp_window(recording_information, duration_sample = 10):
    # read LFP
    if recording_information["lfp_path"] is not None: # NP1.0
        sr = spikeglx.Reader(recording_information["lfp_path"])
        start_sample = np.random.randint(0, int(sr.ns - duration_sample * sr.fs)) # random start sample for batch
        raw = sr[start_sample:start_sample + int(duration_sample * sr.fs), :sr.nc - sr.nsync].T
        sampling_frequency = sr.fs
    else: # read precomputed LFP if available, else extract LFP from wideband recording
        window_cache = recording_information["window_cache"]
        shank_id = recording_information["shank_id"]
        with window_cache["lock"]:
            if window_cache["window"] is None or shank_id in window_cache["used_by"]: # no window yet, or this shank already showed it -> new random window
                if window_cache.get("lfp_reader") is None:
                    window_cache["lfp_reader"] = WidebandToLFP(recording_information["extracted_recording"])
                sr = window_cache["lfp_reader"]
                start_sample = np.random.randint(0, int(sr.ns - duration_sample * sr.fs)) # random start sample for batch
                window_cache["window"] = (sr[start_sample:start_sample + int(duration_sample * sr.fs), :].T, start_sample, sr.fs)
                window_cache["used_by"] = set()
            window_cache["used_by"].add(shank_id)
            all_channels_window, start_sample, sampling_frequency = window_cache["window"]
        raw = all_channels_window[recording_information["channel_indices"]] # channels of this shank, sorted by depth

    raw = raw - np.mean(raw, axis=-1)[:, np.newaxis]  # removes DC offset

    return raw, start_sample, sampling_frequency


def manual_outside_channel_detector(neuropixels_data, duration_sample = 10, overwrite_existing_data = False, subset = None, precompute_LFP = True):
    """
    Interactive UI to detect outside channels manually based on raw LFP voltage heatmap.

    ------ Parameters ------
    neuropixels_data: NeuropixelsData
        Object containing all relevant paths and parameters for analysis
    duration_sample: float
        Length of plotted LFP window in seconds
    overwrite_existing_data: bool
    subset: list
        List of recording identifiers ('{recording}_{probe}') to do manual outside channel detection for.
        If None all recordings in neuropixels_data.recordings_to_process will be included.
    precompute_LFP: bool
        For NP2.0 probes LFP has to be extracted from wideband recording. Since this takes a while, it is recommended to set precompute_LFP = True
        True -> LFP extracted and saved under final_output_folder/LFP/{recording}/{recording}_{probe}_LFP' before GUI is launched
        False -> LFP extracted for each recording/shank when needed (slower)
    """
    check_backend()
    print("Initializing widget for manual outside channel detection...")
    recording_information_list = initialize_recordings_dict(neuropixels_data)
    
    if subset is not None:
        if not isinstance(subset, list):
            subset = [subset]
        recording_information_list = [rec for rec in recording_information_list if rec["output_folder"].recording_identifier in subset]

    final_output_folder = recording_information_list[0]["output_folder"].final_output_folder # same for all recordings
    filename = "manually_selected_channels.json"
    filepath = final_output_folder/filename

    if not filepath.exists():
        results_manual_selection = {}
    else:
        results_manual_selection = load_json(filepath)
        if not overwrite_existing_data:
            recording_information_list = [rec for rec in recording_information_list if rec["output_folder"].recording_identifier not in results_manual_selection]
            print(f"Already selected outside channels for {len(results_manual_selection)} recordings, skipping these.\nSet overwrite_existing_data to True if you want to redo manual outside channel selection.\n")
            if len(recording_information_list) == 0:
                raise ValueError("All recordings in recordings_to_process have already been processed. Choose different recordings or set overwrite_existing_data = True\n")
        else:
            print(f"You selected 'overwrite_existing_data' = True. Existing manual outside channel selections for chosen recordings will be overwritten.\n")

    window_caches = {} # one cache per probe, shared by all its shanks
    for recording_information in recording_information_list:
        recording_identifier = recording_information["output_folder"].recording_identifier
        window_cache = window_caches.setdefault(recording_identifier, {"lock": threading.Lock(), "window": None, "used_by": set(), "lfp_reader": None})
        recording_information["window_cache"] = window_cache
        if precompute_LFP and recording_information["lfp_path"] is None and window_cache["lfp_reader"] is None: # save/load LFP to avoid repeated extraction
            lfp_save_path = recording_information["output_folder"].lfp_folder/f"{recording_identifier}_LFP"
            window_cache["lfp_reader"] = WidebandToLFP(recording_information["extracted_recording"], save_path = lfp_save_path)

    executor = ThreadPoolExecutor(max_workers = 1)

    state = {"recordings": recording_information_list,
            "i": 0,
            "last_outside_channel": None,
            "results": results_manual_selection,
            "selected_channel": None,
            "prefetch": {}}

    plt.ioff() # prevent automatic figure display
    fig, ax = plt.subplots()
    fig.canvas.header_visible = False
    fig.canvas.layout.flex = '0 0 auto'

    out = widgets.Output()

    def message(msg, clear_output = True):
        if clear_output:
            out.clear_output(wait=True)
        with out:
            print(msg)


    def draw_LFP_heatmap():
        ax.clear()

        recording_information = state["recordings"][state["i"]]

        for obsolete_index in [index for index in state["prefetch"] if index < state["i"]]: # windows no longer needed
            state["prefetch"].pop(obsolete_index).cancel()
        prefetched_window = state["prefetch"].pop(state["i"], None)
        if prefetched_window is not None:
            raw, start_sample, fs = prefetched_window.result()
        else:
            raw, start_sample, fs = get_lfp_window(recording_information, duration_sample = duration_sample)
        n_channels, _ = raw.shape

        im = voltageshow(raw[:, ::10], fs/10, ax=ax)
        ax.set(ylabel="Channels (sorted by depth)", ylim=[0, n_channels])
        ax.set_title(f"LFP voltage ({recording_information['output_folder'].recording_identifier}"
                     f"{"" if recording_information["shank_id"] is None else f", shank {recording_information['shank_id']}"})")
        fig.suptitle("Manual outside channel detection", fontsize = 18)
        ax.set_xticklabels([round(i + start_sample/fs, 0) for i in ax.get_xticks()])
        fig.tight_layout()

        state["hline"] = ax.axhline(0, color="cyan")
        state["hline"].set_visible(False)

        fig.canvas.draw_idle()

        # prefetch another random window for current recording/shank (for resample) & for next recording/shank (for skip/confirm)
        for index_to_prefetch in (state["i"], state["i"] + 1):
            if index_to_prefetch < len(state["recordings"]) and index_to_prefetch not in state["prefetch"]:
                state["prefetch"][index_to_prefetch] = executor.submit(get_lfp_window, state["recordings"][index_to_prefetch], duration_sample)


    def draw_boundary(click):
        if click.inaxes != ax:
            return

        selected_channel = int(round(click.ydata))
        state["selected_channel"] = selected_channel

        state["hline"].set_ydata([selected_channel, selected_channel])
        state["hline"].set_visible(True)
        fig.canvas.draw_idle()
        message(f"Selected channel {selected_channel}")


    def confirm(allow_none = False):

        if allow_none:
            last_outside_channel = None
        else:
            if state["selected_channel"] is None:
                message("You need to select a channel before confirming")
                return
            last_outside_channel = state["selected_channel"]
        
        recording_information = state["recordings"][state["i"]]
        if recording_information["shank_id"] is None: # single shank probe
            state["results"][recording_information["output_folder"].recording_identifier] = last_outside_channel
        else:
            state["results"].setdefault(recording_information["output_folder"].recording_identifier, {})[recording_information["shank_id"]] = last_outside_channel

        state["i"] += 1
        state["selected_channel"] = None

        next_plot()


    def skip():
        state["i"] += 1
        state["selected_channel"] = None
        next_plot()


    def next_plot():
        if state["i"] >= len(state["recordings"]):
            executor.shutdown(wait=False, cancel_futures=True)
            message(f"Finished manual outside channel detection for all recordings in recordings_to_process\nResults: {pformat(state["results"])}")
            btn_confirm.disabled = True
            btn_resample.disabled = True
            btn_confirm_none.disabled = True
            ax.clear()
            ax.set_visible(False)
            fig.canvas.draw_idle()
            save_json(state["results"], final_output_folder, filename)
            message(f"Results saved under {filepath}", clear_output=False)
            return state["results"]

        draw_LFP_heatmap()
        message(f"Please choose the last outside channel.")


    def resample(_):
        state["last_outside_channel"] = None
        draw_LFP_heatmap()
        if state["selected_channel"] is not None:
            state["hline"].set_ydata([state["selected_channel"], state["selected_channel"]])
            state["hline"].set_visible(True)
            message(f"New random sample selected.\nSelected channel {state['selected_channel']}")
        else:
            message(f"New random sample selected.\nPlease choose the last outside channel.")


    # buttons
    btn_w = widgets.Layout(width="400px") 
    btn_confirm = widgets.Button(description="Confirm selected channel and continue", layout = btn_w)
    btn_resample = widgets.Button(description="Choose another random sample", layout = btn_w)
    btn_confirm_none = widgets.Button(description="No outside channels in recording", layout=btn_w)
    btn_skip = widgets.Button(description="Skip", layout=btn_w)

    # click events
    btn_confirm.on_click(lambda _: confirm(allow_none=False))
    btn_resample.on_click(resample)
    btn_confirm_none.on_click(lambda _: confirm(allow_none=True))
    btn_skip.on_click(lambda _: skip())
    fig.canvas.mpl_connect("button_press_event", draw_boundary)

    sidebar = widgets.VBox([btn_confirm, btn_resample, btn_confirm_none, btn_skip, out], layout=widgets.Layout(padding="8px", width="auto"))

    draw_LFP_heatmap()
    message(f"Please choose the last outside channel.")
    container = widgets.HBox([fig.canvas, sidebar], layout=widgets.Layout(align_items="flex-start"))
    display(container)

