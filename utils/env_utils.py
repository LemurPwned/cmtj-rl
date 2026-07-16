import numpy as np


def normalise_observation_unit(
    unit: float, key: str, observation_bounds: dict[str, dict[str, float]]
):
    # clip the unit to be between the bounds
    bounds = observation_bounds[key]
    unit = np.clip(
        unit,
        bounds["min"],
        bounds["max"],
    )
    # normalise the unit to be between -1 and 1
    unit = 2 * (unit - bounds["min"]) / (bounds["max"] - bounds["min"]) - 1.0
    return unit


def unnormalise_observation(
    observation: np.ndarray, observation_bounds: dict[str, dict[str, float]]
) -> np.ndarray:
    # assert isinstance(observation_bounds, OrderedDict)
    unnormalised_observation = np.zeros_like(observation)
    for i, k in enumerate(observation_bounds):
        unnormalised_observation[i] = min_max_unnormalise(
            observation[i], observation_bounds[k]["min"], observation_bounds[k]["max"]
        )
    return unnormalised_observation


def create_bins(params: dict) -> dict:
    for k, v in params.items():
        params[k]["bins"] = np.linspace(v["min"], v["max"], v["disc"], endpoint=True)
        # enter increase value
        params[k]["inc"] = np.abs(params[k]["bins"][1] - params[k]["bins"][0])
    return params


def min_max_normalise(x, min_val, max_val):
    return (2 * (np.clip(x, min_val, max_val) - min_val) / (max_val - min_val)) - 1


def min_max_unnormalise(x, min_val, max_val):
    return (x + 1) * (max_val - min_val) / 2 + min_val


def nonegative_max_unnormalise(x, max_val):
    return (x + 1) * max_val / 2


def compute_action_derivatives(current_control_values, unnormalised_action_values):
    assert len(current_control_values) == len(unnormalised_action_values)
    return [
        unnormalised_action_values[i] - current_control_values[i]
        for i in range(len(current_control_values))
    ]


def unnormalise_action_param(params, action: np.ndarray, param: str) -> np.ndarray:
    """
    Converts the normalised action to the unnormalised action.
    """
    real_action = (action + 1) / 2
    return params[param]["min"] + real_action * (
        params[param]["max"] - params[param]["min"]
    )


def clip_params(param_bounds: dict, params: dict) -> dict:
    for k, v in params.items():
        params[k] = np.clip(v, param_bounds[k]["min"], param_bounds[k]["max"])
    return params


def print_obs(obs, observation_bounds):
    """Prints the observation in a human readable format."""
    ubos = unnormalise_observation(obs["observation"], observation_bounds)
    for i, key in enumerate(observation_bounds.keys()):
        print(key, ubos[i])


def normalise_observation(
    observation: np.ndarray, observation_bounds: dict[str, dict[str, float]]
) -> np.ndarray:
    # assert isinstance(observation_bounds, OrderedDict)
    normalised_observation = np.zeros_like(observation)
    for i, k in enumerate(observation_bounds):
        normalised_observation[i] = min_max_normalise(
            observation[i], observation_bounds[k]["min"], observation_bounds[k]["max"]
        )
    return normalised_observation


def normalise_action(
    action: np.ndarray, action_bounds: dict[str, dict[str, float]]
) -> np.ndarray:
    """
    Converts the unbounded action to the bounded action.
    Sets control parameters using the bounded action.
    :param action: unbounded action
    :param action_bounds: bounded action bounds OrderedDict with (min, max)
    :return: bounded action derivatives
    """
    # use control params to normalise action
    # assert isinstance(action_bounds, OrderedDict)
    normalised_action = np.zeros_like(action)
    for i, k in enumerate(action_bounds):
        normalised_action[i] = min_max_normalise(
            action[i], action_bounds[k]["min"], action_bounds[k]["max"]
        )
    return normalised_action


def unnormalise_action(
    action: np.ndarray,
    action_bounds: dict[str, dict[str, float]],
) -> np.ndarray:
    """
    Converts the bounded action to the unbounded action.
    Sets control parameters using the unbounded action.
    :param action: bounded action
    :param action_bounds: bounded action bounds OrderedDict with (min, max)
    :return: unbounded action derivatives
    """
    # use control params to unnormalise action
    # assert isinstance(action_bounds, OrderedDict)
    unnormalised_action = np.zeros_like(action)
    real_action = (action + 1.0) / 2.0
    for i, k in enumerate(action_bounds):
        unnormalised_action[i] = action_bounds[k]["min"] + real_action[i] * (
            action_bounds[k]["max"] - action_bounds[k]["min"]
        )
    return unnormalised_action
