# Common analysis pipeline for Neuropixels experiments
Automated pipeline for processing Neuropixels data with spikeinterface based on parameters specified in processing_parameters.py
Contains functions for signal processing and common analysis routines (including plotting and statistical analysis).

## Data processing

### Overview
The basic steps of the processing pipeline are: preprocessing -> spike sorting -> postprocessing -> curation

### Processing parameters
The parameters used in the different processing steps are specified in **processing_parameters.py**.

For more details on parameters consult the documentation of spikeinterface.

### User inputs
After specifying parameters via *processing_parameters.py*, users only have to provide five variables:
- **spike_sorter**: the spike sorter to use, needs to match key in processing_parameter.py
    - available options can be seen by running utility code in processing parameters.py
- **recordings_folder**: Folder containing the raw recordings (SpikeGLX format)
- **recordings_to_process**: list
- **local_output_folder**: used for temporary data
- **final_output_folder**: network folder where final output is saved

### Options for processing
all in one vs single steps (more details below)

**Note:** if processing multiple recordings .run_processing_pipeline uses available temporary disk memory more efficiently (if copying or deleting preprocessing data)

### Outputs
The code creates the following folder structure to save the final outputs

### Methods to process data
#### NeuropixelsData class
describe class, below description of methods

#### Standalone processing steps
- **.run_preprocessing()**: methods to run specifed method for all probes
    - Inputs:
- .run_spike_sorting():
- .run_postprocessing():
- .automatic_curation():

#### Running all processing steps for each probe with *.run_processing_pipeline()*
- Function runs specified processing steps in order for each probe in NeuropixelsData.recordings_to_process
- Option to remove certain processing steps
- Decide what happens to temporary data

### Estimated processing times
~1h recording -> processing times (with 24 physical cores, NVIDIA RTX A4000)
- preprocessing: 90-120 minutes
- spike sorting: 30-90 minutes
- post processing: 20-30 minutes
- curation: 10-20 minutes
- **total processing time per probe**: 3-4 hours


## Online analysis
Estimates frequency tuning of a running recording
Wait for probe to settle --> start recording --> online BF determination --> select BF for other protocols

1) Load the trial frequencies (and dB levels) from your sequence, then create OnlineAnalysis object with recording folder, stimulus trigger channel, streams to analyze (e.g.: "imec0.ap") and an optional region_dict for plot labels.
2) Call get_stimulus_information(), which syncs triggers to the probe clock and checks that the trigger count matches the number of trials.
    If there are mismatches, you can adjust expected_triggers and last_trigger/first_trigger of your protocol relative to all triggers
    The defaults assume that only the frequency tuning protocol has been played so far
3) run estimate_tonotopy()
    The method detect_channel_peaks uses spikeinterface's detect peaks function to find threshold crossings for each channels (mua spikes)
    This is then used to build the tuning per channel and the population tuning curve
    You can also automatically pick two oddball frequencies


## Data analysis
This contains functions for analyzing the processed data, basic plots (e.g.: PSTHs, heatmaps, etc.), and statistical tests

## Put in correct place above
processing_parameters.py
-> processing steps are specified here

Folder structure
    /recordings_preprocessed -> temporary pre-processing data saved here, local folder only
    /recordings_spike_sorted -> contains sorting analyzer objects
    /postprocessing
        /figures

streams recorded by SpikeGLX
- imec0.ap # neuropixels data AP stream
- imec0.lf # neuropixels LFP channel
- nidq # data from NI-DAQ device
