import numpy as np

def update_weights(weights, log_score):
    log_weight = np.log(weights) + log_score
    log_weight = log_weight - log_weight.max()
    new_weight = np.exp(log_weight)   
    new_weight = new_weight / new_weight.sum()
    return new_weight

if __name__ == "__main__":
    w = np.array([1/3, 1/3, 1/3])
    s = np.array([-1.0, -3.0, -2.0])
    print(update_weights(w, s))