import pandas as pd

@dataclass
class HyperParameter:
    """
    Stores hyper parameter values
    """
    name: str
    value: Union[str, int, float]



@dataclass(frozen=True)
class Experiment:
    """
    Immutable dataclass to store the parameters of an experiment
    """

    dataset: str
    preprocessing: Pipeline
    model: Type[ForecastingModel]
    metric: callable
    hyper_parameters: list[Union[HyperParameter, BayesOptHyperParameter]]
    horizon: int
    optuna_timeout: int
    n_train_samples: int
    n_backtest: int