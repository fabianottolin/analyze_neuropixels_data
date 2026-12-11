# Online analysis
Estimates frequency tuning of a running recording

## Frequency tuning
Wait for probe to settle --> start recording --> play protocol containing different frequencies --> online BF determination --> select stimuli for recording session.

Ideally play FRA protocol to estimate the best frequency of the population.

1) Load the trial frequencies (and dB levels) from your sequence, then create OnlineAnalysis object with recording folder, stimulus trigger channel, streams to analyze (e.g.: "imec0.ap") and an optional region_dict for plot labels.
2) Call get_stimulus_information(), which syncs triggers to the probe clock and checks that the trigger count matches the number of trials.
    If there are mismatches, you can adjust expected_triggers and last_trigger/first_trigger of your protocol relative to all triggers
    The defaults assume that only the frequency tuning protocol has been played so far
3) run estimate_tonotopy()
    The method detect_channel_peaks uses spikeinterface's detect peaks function to find threshold crossings for each channels (mua spikes)
    This is then used to build the tuning per channel and the population tuning curve
    You can also automatically pick two oddball frequencies