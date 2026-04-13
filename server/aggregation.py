import numpy as np


def fed_avg(global_weights, client_updates):
    """
    Federated Averaging (FedAvg) — McMahan et al. 2017.
    Averages weights from all participating clients.

    Args:
        global_weights: list of np.ndarray (current global model)
        client_updates: list of list[np.ndarray] (one per client)

    Returns:
        list of np.ndarray — new averaged global weights
    """
    if not client_updates:
        return global_weights

    n = len(client_updates)
    averaged = []
    for i in range(len(global_weights)):
        layer_stack = np.array([update[i] for update in client_updates])
        averaged.append(np.mean(layer_stack, axis=0))

    return averaged


def weighted_fed_avg(global_weights, client_updates, sample_counts):
    """
    Weighted FedAvg — clients with more samples contribute more.

    Args:
        global_weights: list of np.ndarray
        client_updates: list of list[np.ndarray]
        sample_counts: list of int (number of training samples per client)

    Returns:
        list of np.ndarray
    """
    if not client_updates:
        return global_weights

    total = sum(sample_counts)
    weights_contribution = [n / total for n in sample_counts]

    averaged = []
    for i in range(len(global_weights)):
        layer = sum(
            weights_contribution[j] * np.array(client_updates[j][i])
            for j in range(len(client_updates))
        )
        averaged.append(layer)

    return averaged
