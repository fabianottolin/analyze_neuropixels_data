import pynapple as nap

from dataclasses import dataclass, fields

## classes ##
@dataclass
class AnalysisConfigurations: #TODO: add other configurations that are reusable and not too function-specific, maybe enable adding optional ones
    window: tuple
    bin_size: float

    def __post_init__(self):
        if len(self.window) != 2:
            raise ValueError("window must be a tuple with (min, max)")


@dataclass
class PeristimulusData:
    times: dict
    mean_rates: dict[int, nap.Tsd] # unit ids as keys, nap.Tsd with mean_rates per bin as values
    standard_deviations: dict
    normalized_mean_rates: dict[int, nap.Tsd] = None

    def __getitem__(self, key: str):
        if key not in {field.name for field in fields(self)}:
            raise KeyError(key)
        return getattr(self, key)


@dataclass
class TestResults:
    test: str
    p_value: float
    statistic: float
    n: int
    effect_size: float = None
    effect_size_measure: str = None

# TODO: add normalization configs class? (similar to configs in project specific functions?)