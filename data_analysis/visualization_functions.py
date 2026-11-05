### visualization functions ###
## code so that u can reuse the functions for future projects

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import spikeinterface as si
import pynapple as nap
import pandas as pd
import numpy as np
import seaborn as sns
from pathlib import Path
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit
from typing import Literal
from .basic_analyses import average_PSTH


def depth_rasterplot(data, alpha = 0.2):
    """
    ------ Parameters ------
    data: pynapple.TsGroup object, spikeinterface.SortingAnalyzer object, or Path/string
        TsGroup object should have depth information in metadata (named "depth")
        Path/string should point to spikeinterface SortingAnalyzer
    """
    if isinstance(data, (str, Path)):
        data = si.load(data)
    
    fig, ax = plt.subplots()

    if isinstance(data, nap.TsGroup):
        plot_data = data.to_tsd("depth")
        ax.plot(plot_data, marker='|', color='black', linestyle="None", markersize=0.1, alpha=alpha)
    elif isinstance(data, si.SortingAnalyzer):
        df_plot = pd.DataFrame({"depth": data.get_extension("unit_locations").get_data()[:, 1], # 1 -> y coordinate
                    "spike_times": [data.sorting.get_unit_spike_train(unit, return_times=True, segment_index=0) for unit in data.unit_ids]}).explode("spike_times")
        ax.plot(df_plot["spike_times"], df_plot["depth"], marker='|', color='black', linestyle="None", markersize=0.1, alpha=alpha)

    ax.set_xlabel("Time (s)", fontsize=18)
    ax.set_ylabel("Depth (µm)", fontsize=18)
    ax.set_title("Spike times of all units", fontsize=20)
    
    return fig, ax


def overlay_stimuli(ax, stimulus_epochs, stimulus_column = "stimulus", alpha = 0.1, default_color = "#53b874", colors_per_stimulus = None): # rename overlay_stimulus_epochs
    """
    ------ Parameters ------
    ax: matplotlib axis object
        stimulus_epochs are overlayed on this axis
    stimulus_epochs: nap.IntervalSet
        IntervalSet containing start & end times of stimuli
    stimulus_column: str (default: "stimulus")
        Name of metadata column in stimulus_epochs IntervalSet containing stimulus information
        Only needed if colors_per_stimulus != None
    alpha: float (default: 0.1)
    default_color: str (default: "#53b874")
    colors_per_stimulus: None or dict or matplotlib colormap (default: None)
        Defines colors to use for stimulus overlays
        None -> same color (default_color) is used for all stimuli
        dict -> mapping of stimulus labels to colors (e.g.: {stimulus_label1: color1, stimulus_label2: color2, ...})
        matplotlib colormap -> continuous stimulus values are mapped to colors using provided colormap
    """
    if colors_per_stimulus is None: # one color for all stimuli
        for start, end in zip(stimulus_epochs["start"], stimulus_epochs["end"]):
            ax.axvspan(start, end, alpha = alpha, color = default_color)
        return ax
    
    if isinstance(colors_per_stimulus, dict): # dict color mapping
        for start, end, stimulus_type in zip(stimulus_epochs["start"], stimulus_epochs["end"], stimulus_epochs[stimulus_column]):
            color = colors_per_stimulus.get(stimulus_type, default_color)
            ax.axvspan(start, end, alpha = alpha, color = color)
    elif isinstance(colors_per_stimulus, mcolors.Colormap):
        normalization = mcolors.Normalize(vmin=np.min(stimulus_epochs[stimulus_column]), vmax=np.max(stimulus_epochs[stimulus_column]))
        for start, end, stimulus_type in zip(stimulus_epochs["start"], stimulus_epochs["end"], stimulus_epochs[stimulus_column]):
            color = colors_per_stimulus(normalization(stimulus_type))
            ax.axvspan(start, end, alpha=alpha, color=color)
    else:
        raise ValueError("colors_per_stimulus must be None, dict, or matplotlib colormap.")

    return ax


def _plot_all_stimulus_onsets(axes, SOA, time_range, stimulus_duration = None, color = "#4D575C", shading = True, alpha_shading = 0.2, **kwargs):
    """
    ------ Parameters ------
    time_range: tuple (min, max)
    """
    if not isinstance(axes, (list, tuple)):
        axes = [axes]
    if stimulus_duration is None:
        if shading: print("Warning: To plot shaded areas for stimuli, stimulus_duration must be provided.")
        stimulus_duration = 0
    
    onsets = np.arange(np.floor(time_range[0] / SOA) * SOA, np.ceil(time_range[1] / SOA) * SOA + SOA, SOA)
    onsets = onsets[(onsets >= time_range[0]) & (~np.isclose(onsets, 0)) & (onsets <= time_range[1]-stimulus_duration)] # stimulus at 0 already plotted
    for onset_time in onsets:
        for ax in axes:
            if shading: ax.axvspan(onset_time, onset_time + stimulus_duration, alpha=alpha_shading, color=color)
            ax.axvline(onset_time, color=color, linestyle="--", **kwargs)
    
    return axes


def plot_unit_psth(ps_times_unit, mean_rates_unit, stimulus_duration, soa = None, color = "#4D575C", stimulus_color = "#53b874", other_stimulus_color = "#53b874",
                   axes = None, color_raster_by = None, raster_color_map = "viridis"):
    # TODO: split into plot_unit_psth() and unit_rasterplot(), then def unit_PSTH_and_rasterplot() calling both
    # TODO: make color_raster_by possible for continuous values if it isn't already, change legend to colorbar if continuous
    """
    ------ Parameters ------
    ps_times_unit
    mean_rates_unit
    stimulus_duration: float
    soa: float or None (default: None)
        If provided, other stimuli in window are plotted at multiples of stimulus onset asynchrony (SOA)
    color: str (default: "#4D575C")
    stimulus_color: str (default: "#53b874")
        Decides color stimulus at t=0 is plotted in
    other_stimulus_color: str (default: "#53b874")
        Decides color other stimuli (those not at t=0) are plotted in
    axes: tuple (default: None)
    color_raster_by: pd.Series or None (default: None)
        If provided, the raster plot will be colored by the values in the series
        Typically metadata column in pynapple.IntervalSet (e.g.: intervalset["stimulus_information"])
        Length must match number of events in ps_times_units, so one value can be obtained for each event
    color_raster_map: dict or matplotlib colormap (default: "viridis")
    """
    if color_raster_by is not None and len(color_raster_by) != len(ps_times_unit):
        raise ValueError(f"Number of events in color_raster_by ({len(color_raster_by)}) does not match number of events in ps_times_unit ({len(ps_times_unit)}).")
    
    if axes is None:
        fig, (ax_mean, ax_spikes_raster) = plt.subplots(2, 1, sharex = True, height_ratios = [0.3, 1], figsize=(6, 6), gridspec_kw={"hspace": 0.3})
    else:
        ax_mean, ax_spikes_raster = axes
        fig = ax_mean.get_figure()
    sns.despine()

    ax_mean.plot(mean_rates_unit, color=color)
    ax_mean.set_ylabel("Spikes/s", fontsize=18)
    ax_mean.axvspan(0, stimulus_duration, alpha=0.25, color=stimulus_color)
    ax_mean.axvline(0, color=stimulus_color, linestyle="--")
    ax_mean.tick_params(labelsize=18)

    if color_raster_by is None:
        ax_spikes_raster.plot(ps_times_unit.to_tsd(), "|", markersize=5, color=color)
    else:
        get_color = _get_color_map_function(raster_color_map, default_color = "grey")
        raster = ps_times_unit.to_tsd() # Tsd.values are trial number
        trial_labels = ps_times_unit.to_tsd(color_raster_by.values) # Tsd.values are corresponding labels per event

        unique_labels = np.unique(color_raster_by.values)
        legend_handles = []
        for i, label in enumerate(unique_labels):
            label_color = get_color(i, unique_labels)
            ax_spikes_raster.plot(raster[trial_labels.values == label],  "|", markersize=5, color=label_color, label=str(label))
            legend_handles.append(Patch(facecolor=label_color, label=str(label)))
        ax_spikes_raster.legend(handles = legend_handles, fontsize=18, title_fontsize=18, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    ax_spikes_raster.set_ylabel("Event", fontsize=18)
    ax_spikes_raster.axvspan(0, stimulus_duration, alpha=0.25, color=stimulus_color)
    ax_spikes_raster.axvline(0, color=stimulus_color, linestyle="--")
    if soa is not None: # plot other stimuli as well
        bin_size = round(mean_rates_unit.index[1] - mean_rates_unit.index[0], 4)
        time_range = ((min(mean_rates_unit.index) - bin_size/2), (max(mean_rates_unit.index) + bin_size/2))
        _plot_all_stimulus_onsets([ax_mean, ax_spikes_raster], soa, time_range, stimulus_duration = stimulus_duration, color = other_stimulus_color, alpha_shading = 0.25)
    ax_spikes_raster.set_xlabel("Time from event (s)", fontsize=18)
    ax_spikes_raster.tick_params(labelsize=18)

    return fig, ax_mean, ax_spikes_raster


def plot_fq_heatmap(plot_matrix_unit, edges, stimulus_duration, smooth = True, sigma_smoothing = (1,1), ax = None):
    """
    Plots time (relative to stimulus onset) on x, frequency on y, firing rate (spikes/s) as color.
    Frequencies plotted on log scale.

    ------ Parameters ------
    plot_matrix_unit
    edges
    stimulus_duration
    smooth
    sigma_smoothing
    ax
    """
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()

    if smooth:
        plot_matrix_unit = gaussian_filter(plot_matrix_unit, sigma = sigma_smoothing) # adjust sigma for more/less smoothing
        ax.set_title(f"Frequency heatmap (smoothed)", fontsize=20)
    else:
        ax.set_title(f"Frequency heatmap", fontsize=20)

    img = ax.pcolormesh(edges["time_edges"], edges["fq_edges_hz"], plot_matrix_unit, shading="auto")
    ax.set_yscale("log", base=2)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))

    ax.axvline(0, color="white", lw=1, linestyle="--")
    ax.axvline(stimulus_duration, color="white", lw=1, linestyle="--")
    ax.set_xlabel("Time relative to stimulus onset (s)", fontsize=18)
    ax.set_ylabel("Frequency (kHz)", fontsize=18)
    ax.tick_params(labelsize = 18)
    legend_bar = plt.colorbar(img, ax = ax)
    legend_bar.set_label("Average firing rate (spikes/s)", fontsize=18)
    legend_bar.ax.tick_params(labelsize=18)
    
    return fig, ax


def plot_fq_population_heatmap(plot_matrix, fq_edges_hz, smooth = True, sigma_smoothing = (0, 1), ax=None, vmin=None, vmax=None, estimated_best_frequency = None):
    """
    Plots units on y, frequency (log-scaled) on x and response as color.
    """
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()

    if smooth:
        plot_matrix = gaussian_filter(plot_matrix, sigma=sigma_smoothing)
        ax.set_title("Best frequency population heatmap (smoothed)", fontsize=20)
    else:
        ax.set_title("Best frequency population heatmap", fontsize=20)

    img = ax.pcolormesh(fq_edges_hz, np.arange(len(plot_matrix) + 1), plot_matrix, shading="auto", vmin=vmin, vmax=vmax)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Frequency (kHz)", fontsize=18)
    ax.set_ylabel("Units", fontsize=18)
    ax.tick_params(left=False, labelleft=False, labelsize=18)

    legend_bar = plt.colorbar(img, ax=ax)
    legend_bar.set_label("Normalized firing rate", fontsize=18)
    legend_bar.ax.tick_params(labelsize=18)

    if estimated_best_frequency is not None:
        ax.axvline(estimated_best_frequency, color="#f83687", linestyle='--', label="BF estimate")
        ax.legend(fontsize=18, bbox_to_anchor=(1.3, 1.05), frameon=False, loc='upper left')

    return fig, ax


def plot_mean_psth(data, stimulus_duration, units = None, soa = None, ax = None, color = "#4D575C", plot_stimulus = True, stimulus_color = "#53b874",
                   other_stimulus_color = "#53b874", shading = True, alpha_shading = 0.2, kwargs_main_plot = {}, sigma_smoothing_s = None, verbose = True):
    """
    ------ Parameters ------
    data: dict or pd.DataFrame
        Dict from get_peristimulus_data(), unit ids as keys, contains mean firing rates (spikes/s) per bin
        pd.DataFrame from  get_grand_mean_PSTH_df(), columns are unit/recording ids, index is time bins, values are mean firing rates (spikes/s) per bin
    stimulus_duration: float
        Stimulus duration in seconds
    units: list or None (default: None)
        Units to include in averaged PSTH
        If None all units in data are included
    soa: float or None (default: None)
        If provided, other stimuli in window are plotted at multiples of stimulus onset asynchrony (SOA)
    kwargs_main_plot: dict
        Additional kwargs passed as dict will be applied to matplotlib.ax.plot() plotting mean time per bin
    sigma_smoothing_s: float or None (default: None)
        If provided, applies Gaussian smoothing with specified sigma (in seconds) to the mean and standard error of the mean
        If None no smoothing is applied
    """
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    sns.despine()

    if units is None and verbose:
        print("No units specified, using all units in data.")
    
    means_per_time_bin, SE_per_time_bin = average_PSTH(data, units)

    if sigma_smoothing_s is not None: #TODO: smoothing over SE is likely wrong, fix!
        bin_size = means_per_time_bin.index[1] - means_per_time_bin.index[0]
        sigma_smoothing_bins = sigma_smoothing_s / bin_size
        means_per_time_bin[:] = gaussian_filter(means_per_time_bin.values, sigma=sigma_smoothing_bins)
        SE_per_time_bin[:] = gaussian_filter(SE_per_time_bin.values, sigma=sigma_smoothing_bins)

    # plot mean & SE
    ax.plot(means_per_time_bin, color=color, **kwargs_main_plot)
    ax.set_title(f"Grand average PSTH", fontsize=20)
    ax.set_xlabel("Time from event (s)", fontsize=18)
    ax.set_ylabel("Spikes/s", fontsize=18)
    ax.tick_params(labelsize=18)
    ax.fill_between(means_per_time_bin.index, means_per_time_bin - SE_per_time_bin, means_per_time_bin + SE_per_time_bin, color=color, alpha=0.2)

    if plot_stimulus:
        if shading:
            ax.axvspan(0, stimulus_duration, alpha=alpha_shading, color=stimulus_color)
        ax.axvline(0, color=stimulus_color, linestyle="--")

    if soa is not None:
        bin_size = round(means_per_time_bin.index[1] - means_per_time_bin.index[0], 4)
        ax, = _plot_all_stimulus_onsets([ax], soa, (means_per_time_bin.index[0]-bin_size/2, means_per_time_bin.index[-1]+bin_size/2), stimulus_duration = stimulus_duration,
                                        color = other_stimulus_color, shading = shading, alpha_shading = alpha_shading)
   
    return fig, ax


def _get_color_map_function(color_map, default_color = "white", exact = True):
    """
    Enables flexible color mapping via dict or matplotlib.mcolors.Colormap.

    ------ Parameters ------
    color_map: dict or matplotlib colormap
    default_color: str (default: "white")
    exact: bool (default: True)
        If True, exact matches are used to get color from dict, if False partial & case-insensitive matches are used

    Returns get_color(i, level_names) function that takes index i and list of names as input
    """
    if isinstance(color_map, str):
        color_map = plt.get_cmap(color_map)
    
    if isinstance(color_map, dict): # dict color mapping
        def get_color(i, level_names):
            if exact:
                section_color = color_map.get(level_names[i], None)
            else:
                section_color = next((value for key, value in color_map.items() if str(key).lower() in str(level_names[i]).lower()), None)
            if section_color is None:
                print(f"Warning: No color found for protocol {level_names[i]} in color_map. Using default color.")
                section_color = default_color
            return section_color
    elif isinstance(color_map, mcolors.Colormap):
        def get_color(i, level_names):
            return color_map(i/(len(level_names)-1))
    else:
        raise ValueError("color_map must be dict or matplotlib colormap.")
    return get_color


def overlay_protocol_type(ax, protocol_names, stimuli_per_protocol: list, color_map = plt.cm.gist_rainbow, exact = False):
    """
    ------ Parameters ------
    protocol_names
        Names of protocols (in order of presentation)
    stimuli_per_protocol: list
        Number of stimuli of given type for each protocol (in order of presentation)
    color_map: dict or matplotlib colormap (default: plt.cm.gist_rainbow)
        If dict, keys are protocol names (or unique identifiers in protocol names) and values are colors
    """
    get_color = _get_color_map_function(color_map, default_color = "white", exact = exact)

    previous_stimulus = 0
    for i in range(len(protocol_names)):
        section_color = get_color(i, protocol_names)
        ax.axhspan(previous_stimulus, previous_stimulus + stimuli_per_protocol[i], color = section_color, alpha = 0.1, label = protocol_names[i])
        previous_stimulus += stimuli_per_protocol[i]
    
    handles, labels = ax.get_legend_handles_labels() # make sure legend order matches plot
    ax.legend(handles[::-1], labels[::-1], loc = "upper left", bbox_to_anchor = (1, 1), frameon = False, fontsize = 18)

    return ax


def plot_population_heatmap(plot_matrix, time_edges, stimulus_duration = None, soa= None, smooth = True, sigma_smoothing = (0, 1), ax = None,
                            vmin = None, vmax = None, t0_color = "white", shading = True, alpha_shading = 0.1, legend_bar = True, label_legend_bar = "Firing rate"):
    """
    Plots time (relative to stimulus onset) on x, unit ids (sorted as specified in get_population_heatmap_data) on y, firing rate as color.

    ------ Parameters ------
    plot_matrix
    time_edges
    stimulus_duration
    smooth: bool (default: True)
    sigma_smoothing: tuple (default: (0, 1))
    ax
    vmin
        Clips colormap, values below vmin are shown in same color as vmin
    vmax
        Clips colormap, values above vmax are shown in same color as vmax
    label_legend_bar: str
        Label for the colorbar
    """
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()

    if smooth:
        plot_matrix = gaussian_filter(plot_matrix, sigma = sigma_smoothing) # adjust sigma for more/less smoothing
        ax.set_title(f"Population heatmap (smoothed)", fontsize=20)
    else:
        ax.set_title(f"Population heatmap", fontsize=20)

    img = ax.pcolormesh(time_edges, np.arange(len(plot_matrix) + 1), plot_matrix, vmin=vmin, vmax=vmax, shading="auto") # y-axis is unit ids
    ax.axvline(0, color=t0_color, lw=1, linestyle="--")
    if (stimulus_duration is not None) and shading:
        ax.axvspan(0, stimulus_duration, alpha=alpha_shading, color="white")
    if soa is not None:
        ax, = _plot_all_stimulus_onsets([ax], soa, (time_edges[0], time_edges[-1]), stimulus_duration = stimulus_duration, color = "#FFFFFF", linewidth = 1, shading = shading, alpha_shading = alpha_shading)
    ax.set_xlabel("Time relative to stimulus onset (s)", fontsize=18)
    ax.set_ylabel("Units", fontsize=18)
    ax.tick_params(left = False, labelleft=False, labelsize = 18)

    if legend_bar:
        legend_bar = plt.colorbar(img, ax = ax)
        legend_bar.set_label(label_legend_bar, fontsize=18)
        legend_bar.ax.tick_params(labelsize=18)
    
    return fig, ax


def highlight_units_in_heatmap(heatmap_sorted_ids, highlighted_ids: list, heatmap_time_edges, heatmap_ax, color_highlight="#f83687", line_width=1, side_line_offset = 0.0035, verbose = False):
    """
    highlighted_ids: list
        Ids that will be highlighted in heatmap
    """
    id_to_row = {uid: row_i for row_i, uid in enumerate(heatmap_sorted_ids)}
    highlighted_rows = sorted(id_to_row[uid] for uid in highlighted_ids if uid in id_to_row)

    if len(highlighted_rows) == 0:
        raise ValueError("Units to be highlighted and units shown in heatmap don't overlap.")
    
    if verbose: print(f"{(len(highlighted_rows) / len(highlighted_ids))*100:.2f}% of units to highlight are included in the heatmap.")

    blocks = [] # get list of starts and ends of consecutively plotted units in heatmap that should be highlighted
    start = highlighted_rows[0]
    end = highlighted_rows[0]
    for row in highlighted_rows[1:]:
        if row == end + 1:
            end = row
        else:
            blocks.append((start, end + 1))
            start = end = row
    blocks.append((start, end + 1))

    x_min, x_max = heatmap_time_edges[0] + side_line_offset, heatmap_time_edges[-1] - side_line_offset
    for start, end in blocks:
        heatmap_ax.axhline(start, color=color_highlight, lw=line_width, linestyle="-")
        heatmap_ax.axhline(end, color=color_highlight, lw=line_width, linestyle="-")        
        heatmap_ax.vlines(x_min, ymin=start, ymax=end, color=color_highlight, lw=line_width)
        heatmap_ax.vlines(x_max, ymin=start, ymax=end, color=color_highlight, lw=line_width)

    return heatmap_ax


def response_scatterplot(scatterplot_df, x: str = "x", y: str = "y", ax = None, identity_line: Literal["rising", "falling", None] = "rising", color = "#585858", color_by = None,
                         color_map = None, highlight_units = None, highlight_color = "#FC1494", identity_line_color = "gray", label_unit_ids = False,
                         **scatterplot_kwargs): # add highlight kwargs, then .update()?
    """
    Scatter plot of unit in two conditions.

    ------ Parameters ------
    scatterplot_data: pd.DataFrame
        Indices are unit_ids, columns "x" & "y" -> data plotted on x and y axis
        Output of get_response_scatterplot_data().
    ax: matplotlib.Axes (default: None)
    identity_line: Literal["rising", "falling", None] (default: "rising")
        Whether to plot rising, falling, or no identity line
    color:
        Color to use for points if color_by is None
    color_by: column name in scatterplot_data (default: None)
        If provided points will be colored according to values in this column, color argument will be ignored
        If you want to use some unit information that is not already in TsGroup.metadata add it to TsGroup.metadata before using get_response_scatterplot_data()
    color_map: str or dict
        You can pass a dictionary mapping categorical values in color_by to colors
    highlight_units: list or None (default: None)
        Unit ids to highlight
    label_unit_ids: bool or list (default: False)
        Prints unit ids in plot. If True all unit ids are added, if list only the unit ids specified in the list
    """
    # TODO: use _get_color_map_function() here?
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()

    sns.despine()

    if color_by is None:
        ax.scatter(scatterplot_df[x], scatterplot_df[y], color=color, **scatterplot_kwargs)
    elif isinstance(color_map, dict): # for categorical color values
        if (missing:=set(scatterplot_df[color_by]) - set(color_map)):
            print(f"Warning: Missing colors for categories: {missing} in color_map. Assigning default color {color} to these categories.")
            color_map.update({missing_category: color for missing_category in missing})
        category_colors = scatterplot_df[color_by].map(color_map)
        scatterplot = ax.scatter(scatterplot_df[x], scatterplot_df[y], c=category_colors, **scatterplot_kwargs)
        legend_handles = [plt.Rectangle((0, 0), 1, 1, color=color_map[category]) for category in scatterplot_df[color_by].unique()]
        legend_labels = [str(label) for label in scatterplot_df[color_by].unique()]
        fig.legend(legend_handles, legend_labels, loc="upper right", fontsize=18, frameon=False, bbox_to_anchor=(1.3, 0.9))
    else: # continuous color values
        scatterplot = ax.scatter(scatterplot_df[x], scatterplot_df[y], c=scatterplot_df[color_by].values, cmap=color_map, **scatterplot_kwargs)
        legend_bar = plt.colorbar(scatterplot, ax=ax)
        legend_bar.set_label(color_by, fontsize=18)
        legend_bar.ax.tick_params(labelsize=18)
    limits = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.set(xlim = limits, ylim = limits) # ensure square axes ratios

    if identity_line == "rising":
        ax.plot(limits, limits, color=identity_line_color, linestyle="-", lw=1, zorder=0)
    elif identity_line == "falling":
        ax.plot(limits, limits[::-1], color=identity_line_color, linestyle="-", lw=1, zorder=0)

    if highlight_units is not None:
        if missing:= set(highlight_units) - set(scatterplot_df.index):
            print(f"Warning: {len(missing)} unit id(s) to highlight not found in scatterplot data unit ids: {missing}")
        highlighted = scatterplot_df[scatterplot_df.index.isin(highlight_units)]
        ax.scatter(highlighted[x], highlighted[y], facecolor = "none", edgecolor = highlight_color, linewidth = 1.5)

    if label_unit_ids:
        ids_to_label = scatterplot_df.index if isinstance(label_unit_ids, bool) else label_unit_ids
        if missing:= set(ids_to_label) - set(scatterplot_df.index):
            print(f"Warning: {len(missing)} unit id(s) to label not found in scatterplot data unit ids: {missing}")
        for unit_id, row in scatterplot_df[scatterplot_df.index.isin(ids_to_label)].iterrows():
            ax.annotate(str(unit_id), (row[x], row[y]), textcoords="offset points", xytext=(3.5, 3.5), fontsize=8, alpha=0.7)            

    ax.set_xlabel(x, fontsize=18)
    ax.set_ylabel(y, fontsize=18)
    ax.tick_params(labelsize=18)
    ax.set_title("Scatter plot units", fontsize=20)

    fig.tight_layout()

    return fig, ax


def _log_growth_function(n, L, k, x0, y0): # TODO: move to utils and import?
    return y0 + L / (1 + np.exp(-k * (n - x0)))


def _add_trend_line(x, y, ax, color, method = "linear", **kwargs):
    # TODO: add function to basic analyses like fit_line(), with options for linear, log, different fitting methods, etc.
        # use instead of polyfit(), I think polyfit does linear & OLS, but check
    match method:
        case "linear": 
            slope, intercept = np.polyfit(x, y, 1)
            ax.plot(x, slope * x + intercept, color=color, **kwargs)
        case "log_growth":
            mask = np.isfinite(x) & np.isfinite(y)
            x_fit = x[mask]
            y_fit = y[mask]

            if len(x_fit) < 4:
                raise ValueError(f"Log-growth needs >= 4 finite points, got {len(x_fit)}")

            try:
                popt, pcov = curve_fit(_log_growth_function, x_fit, y_fit,
                p0=[y_fit.max() - y_fit.min(), 1 / (np.ptp(x_fit) or 1), np.median(x_fit), y_fit.min()],
                maxfev=10000)
                x_dense = np.linspace(x_fit.min(), x_fit.max(), 200)
                ax.plot(x_dense, _log_growth_function(x_dense, *popt), color=color, **kwargs)
            except RuntimeError as e:
                print("RuntimeError during curve fitting:", e)
        case _:
            raise ValueError(f"Unknown method: {method}. Supported methods are: 'linear', 'log_growth'.")
    return ax


def plot_average_response_per_trial(x, y, errorbar = None, ax = None, color = "#585858", color_by = None, color_map = "viridis", alpha = 0.8, dot_size = 10, trend_line = False,
                                    kwargs_trend_line = {}, **scatterplot_kwargs):
    # TODO: overwrite defaults with scatterplot_kwargs properly
    """
    ------ Parameters ------
    x: array-like
        Data for x-axis (e.g.: trial number)
    y: array-like
        Data for y-axis (e.g.: firing rate)
    color_by: array-like
        Trial type information to color by, corresponding to each trial in x and y
    """
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    sns.despine()

    if color_by is None:
        ax.scatter(x, y, color=color, alpha=alpha, s=dot_size, **scatterplot_kwargs)
        if errorbar is not None:
            ax.errorbar(x, y, yerr=errorbar, fmt="none", ecolor=color, capsize = 5)
        if trend_line:
            kwargs_trend_line.setdefault("linewidth", 2)
            kwargs_trend_line.setdefault("color", color)
            ax = _add_trend_line(x, y, ax, **kwargs_trend_line)
    else:
        if len(color_by) != len(x):
            raise ValueError("Length of color_by must match length of x and y.")

        trial_types = np.unique(color_by)
        get_color = _get_color_map_function(color_map, default_color = color)
        legend_handles = []
        for i, trial_type in enumerate(trial_types):
            type_color = get_color(i, trial_types)
            ax.scatter(x[color_by == trial_type], y[color_by == trial_type], color=type_color, alpha=alpha, s=dot_size, **scatterplot_kwargs)
            if errorbar is not None:
                ax.errorbar(x[color_by == trial_type], y[color_by == trial_type], yerr=errorbar[color_by == trial_type],
                            fmt="none", ecolor=type_color, capsize = 5)
            legend_handles.append(Patch(facecolor=type_color, label=str(trial_type)))
            if trend_line:
                kwargs_trend_line.setdefault("linewidth", 2)
                ax = _add_trend_line(x[color_by == trial_type], y[color_by == trial_type], ax, color = type_color, **kwargs_trend_line)
        ax.legend(handles=legend_handles, fontsize=18, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)

    ax.set_xlabel("Trial number", fontsize=18)
    ax.set_ylabel("Spikes/s", fontsize=18)
    ax.set_title("Average firing rate per trial", fontsize=20)
    ax.tick_params(labelsize=18)
    fig.tight_layout()

    return fig, ax


def plot_connected_points(plot_df, x_columns: list, ax=None, line_color="lightgrey", line_kwargs = {}, color_map=None, violin=True,
                          continuous_data = False, legend = True, plot_median_line = True):
    """
    Plots values in different conditions and connects observations from same unit with a line. Optionally plots distribution too.

    ------ Parameters ------
    plot_df: pd.DataFrame
        Indexed by individual observations (e.g.: units), columns passed via x_columns will be plotted as conditions on x-axis.
    x_columns: list
        List of column names in plot_df to be plotted on x-axis.
    """
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()

    sns.despine()

    values = plot_df[x_columns].to_numpy(dtype=float).T # rows conditions, columns units to match expected input of matplotlib
    if continuous_data:
        x = np.array(x_columns, dtype=float) # TODO: not tested yet
    else:
        x = np.arange(values.shape[0])

    ax.plot(x, values, color=line_color, alpha=0.5, lw=1, zorder=1, **line_kwargs)

    if violin:
        parts = ax.violinplot([condition[~np.isnan(condition)] for condition in values], positions=x, showextrema = False, showmedians =True) # nan cehck needed?

        colors = [color_map.get(condition) for condition in x_columns] # -> needs to match len/order of conditions # TODO: use custom fucntion to use color
        parts["cmedians"].set_color(colors)
        for body, color in zip(parts["bodies"], colors):
            body.set_facecolor(color)
            body.set_alpha(0.25)

    long_df = plot_df[x_columns].melt(var_name="condition",value_name="value")
    sns.swarmplot(data=long_df, x="condition", y="value", hue = "condition", palette=color_map, size=5, legend = False, ax=ax)

    if plot_median_line:
        ax.plot(x, np.nanmedian(values, axis=1), color="black", marker=".", lw=2, zorder=0, label="median")

    ax.set_xticks(x, [f"{condition:g}" for condition in x_columns])
    ax.tick_params(labelsize=18)
    ax.set_xlim(-0.5, len(x) - 0.5)

    if legend:
        legend_handles = []
        for i, label in enumerate(x_columns):
            label_color = color_map.get(label) # TODO: use proper color fct
            legend_handles.append(Patch(facecolor=label_color, label=str(label)))
        ax.legend(handles = legend_handles, fontsize=18, title_fontsize=18, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)

    return fig, ax