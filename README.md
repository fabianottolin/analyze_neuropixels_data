# Common analysis pipeline for Neuropixels experiments
Automated pipeline for processing Neuropixels data with spikeinterface based on parameters specified in processing_parameters.py
Contains functions for signal processing and common analysis routines (including plotting and statistical analysis).

Contains separate modules:
1. online_analysis: for online analysis of a running recording
    - Currently only supports live analysis of frequency tuning, estimated best frequency can then be used to select stimuli for the recording session.
2. data_processing: for processing raw recordings
    - Uses spikeinterface to implement preprocessing -> spike sorting -> postprocessing -> curation of Neuropixels data
3. data_analysis: for analyzing processed data
    - Handles everything after preprocessing and spike sorting, from assigning trigger identity to plotting basic figures (e.g.: PSTHs, heatmaps)
4. histology: for registering probe tracks and aligning spikes to brain regions
    - Work in progress, will likely use BrainGlobe

These modules are designed to be used in this order, but can also be run independently.

## Overview of main functions of the modules
### Online analysis
This module enables estimating the tuning of the population recorded from live.
Currently only works with SpikeGLX.

Detailed documentation of the online analysis module can be found [here](documentation/online_analysis.md).

### Data processing
User inputs settings for the different processing steps in processing_parameters.py, the pipeline is then run via NeuropixelsData class (see Neuropixels_data_processing.ipynb).

The main methods of the NeuropixelsData class are:
- .run_preprocessing()
- .run_spike_sorting()
- .run_postprocessing()
- .automatic_curation()

Alternatively, all processing steps can be run in order via .run_processing_pipeline().
    This is advantageous for memory allocation if processing multiple recordings in a loop.

Detailed documentation of the data processing module can be found [here](documentation/data_processing.md).

### Data analysis
Functionality:
Extract triggers (user has to provide trigger channels)
Assign trigger identity (user has to provide pd.DataFrames with stimulus metadata)
Spike times are supplied as spikeinterface sorting analyzer path (saved in data_processing step). Stimulus events and spikes are stored in a RecordingData object which is the basis for further analyses.
If processing multiple recordings, RecordingData objects can be added to an ExperimentData object.

User can then loop over multiple probes of a single recording or all probes associated with an experiment to run analyses.

Functions available to analyze the data include:
- plot_psth()
- plot_heatmap()
- statistical tests

Detailed documentation of the data analysis module can be found [here](documentation/data_analysis.md).

### Histology
Not implemented yet

Detailed documentation of the histology module can be found [here](documentation/histology.md).


