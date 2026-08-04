"""OneR: the simplest rule-based classifier — one rule per attribute, keep the best."""
import pandas as pd


def discretize(data, columns, num_bins):
    discretized = pd.DataFrame()
    bin_edges = {}
    for column in columns:
        discretized[column], bin_edges[column] = pd.qcut(
            data[column], q=num_bins, retbins=True, labels=False, duplicates="drop"
        )
    return discretized, bin_edges


def one_r(data, target):
    rules, errors = {}, {}
    attributes = [col for col in data.columns if col != target]

    for attribute in attributes:
        rules[attribute] = {}
        total_errors = 0
        for value in data[attribute].unique():
            subset = data[data[attribute] == value]
            majority_class = subset[target].mode()[0]
            rules[attribute][int(value)] = str(majority_class)
            total_errors += (subset[target] != majority_class).sum()
        errors[attribute] = total_errors

    best_attribute = min(errors, key=errors.get)
    return best_attribute, rules[best_attribute], errors[best_attribute]
