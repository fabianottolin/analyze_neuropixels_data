# Data analysis
data_analysis handles everything after preprocessing and spike sorting, from assigning trigger identity to plotting basic figures (e.g.: PSTHs, heatmaps)

This contains functions for analyzing the processed data, basic plots (e.g.: PSTHs, heatmaps, etc.), and statistical tests

## Workflow

1. triggers
2. recording_data
3. add to experiment data and save
4. run analyses

ExperimentData can then be used

## Triggers
Helper function -> matlab_to_dict

takes longest, save!

Alternatively load from CatGT.

## RecordingData & ExperimentData

## Data structure and running analyses

Describe data structure of recdata/expdata and how looping works.


## basic analysis functions

Describe grand mean psth etc. in more detail.
plot_psth()
- Takes inputs to plot

Details and other analysis functions can found in the respective python files in the data_analysis folder.




