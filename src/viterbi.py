"""Viterbi algorithm: most-likely state sequence for a Hidden Markov Model."""
import numpy as np


def viterbi(states, observations, initial_probs, transition_matrix, emission_matrix, observation_index):
    """states: list[str]. observations: list[str] (a sequence of observed symbols).
    initial_probs: array[n_states]. transition_matrix: array[n_states, n_states].
    emission_matrix: array[n_states, n_observation_symbols].
    observation_index: dict mapping an observation symbol -> its column index.

    Returns (most_likely_state_names, path_probability, probability_matrix).
    """
    obs_sequence = [observation_index[obs] for obs in observations]
    n_states = len(states)
    n_steps = len(observations)

    prob = np.zeros((n_states, n_steps))
    backpointer = np.zeros((n_states, n_steps), dtype=int)

    prob[:, 0] = initial_probs * emission_matrix[:, obs_sequence[0]]

    for t in range(1, n_steps):
        obs = obs_sequence[t]
        for s in range(n_states):
            transition_scores = prob[:, t - 1] * transition_matrix[:, s]
            backpointer[s, t] = int(np.argmax(transition_scores))
            prob[s, t] = np.max(transition_scores) * emission_matrix[s, obs]

    path = [int(np.argmax(prob[:, n_steps - 1]))]
    for t in range(n_steps - 1, 0, -1):
        path.insert(0, int(backpointer[path[0], t]))

    state_names = [states[i] for i in path]
    path_probability = float(np.max(prob[:, n_steps - 1]))
    return state_names, path_probability, prob


def validate_rows_sum_to_one(matrix, tol=1e-6):
    """Returns a list of (row_index, actual_sum) for rows that don't sum to ~1."""
    bad = []
    for i in range(matrix.shape[0]):
        s = float(np.sum(matrix[i, :]))
        if abs(s - 1.0) > tol:
            bad.append((i, s))
    return bad
