"""
Honest Backtesting: A Walk-Forward Signal Evaluator

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - to_log_returns
import numpy as np

def to_log_returns(prices):
    # TODO: return ln(p_t) - ln(p_{t-1}) as an array of length len(prices) - 1
    p = np.asarray(prices, dtype=float)
    return np.diff(np.log(p))

# Step 2 - rolling_zscore
import numpy as np

def rolling_zscore(x, window):
    # TODO: causal rolling z-score; first window-1 entries are np.nan
    # TODO: a window with zero standard deviation scores 0.0
    z = np.full(len(x), np.nan)

    for t in range(window - 1, len(x)):
        w = x[t+1-window: t+1]
        if w.std() == 0:
            z[t] = 0
        else:
            z[t] = (x[t] - w.mean()) / w.std()
    
    return z

# Step 3 - momentum_feature
import numpy as np

def momentum_feature(prices, lookback):
    # TODO: ln(p_t / p_{t-lookback}); entries before index lookback are np.nan
    p = np.asarray(prices, dtype=float)
    m = np.full(len(p), np.nan)

    for t in range(lookback, len(p)):
        m[t] = np.log(p[t] / p[t - lookback])

    return m

# Step 4 - has_lookahead
import numpy as np

def has_lookahead(feature_fn, x):
    # TODO: perturb only the last element of a copy of x
    # TODO: return True if any earlier output value changed (NaN counts as equal to NaN)
    base = feature_fn(x)
    perturbed = x.copy()
    perturbed[-1] += 1000
    changed = not np.allclose(base[:-1], feature_fn(perturbed)[:-1], equal_nan=True)
    
    return changed

# Step 5 - audit_features
import numpy as np

def audit_features(feature_fns, x):
    # TODO: return {name: has_lookahead(fn, x)} for every entry
    return {name: has_lookahead(fn, x) for name, fn in feature_fns.items()}

