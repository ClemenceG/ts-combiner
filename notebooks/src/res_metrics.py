import numpy as np

def calculate_error(actual, predicted):
    return predicted - actual

def calculate_abs_error(actual, predicted):
    return np.abs(calculate_error(actual, predicted))

def calculate_sqr_error(actual, predicted):
    return np.square(calculate_abs_error(actual, predicted))

def calculate_above_threshold(actual, predicted, threshold):
    return calculate_abs_error(actual, predicted) > threshold

def calculate_abs_percent_error(actual, predicted):
    return calculate_abs_error(actual, predicted)/actual      

def calculate_underperformance(base_errs, predicted):
    return np.maximum(predicted - base_errs, 0)

def calculate_overperformance(base_errs, predicted):
    return np.maximum(base_errs - predicted, 0)

def calculate_times_underperformed(base_errs, predicted):
    return predicted > base_errs 