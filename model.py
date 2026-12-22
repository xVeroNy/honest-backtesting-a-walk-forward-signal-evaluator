"""
Honest Backtesting: A Walk-Forward Signal Evaluator

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - to_log_returns
import numpy as np

def to_log_returns(prices):
    """Return log returns ln(p_t) - ln(p_{t-1}) as an array of length len(prices) - 1."""
    p = np.asarray(prices, dtype=float)
    return np.diff(np.log(p))

# Step 2 - rolling_zscore
import numpy as np

def rolling_zscore(x, window):
    """Return the causal rolling z-score of x.

    The first window - 1 entries are NaN.
    A window with zero standard deviation scores 0.0.
    """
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
    """Return ln(p_t / p_{t-lookback}); entries before index lookback are NaN."""
    p = np.asarray(prices, dtype=float)
    m = np.full(len(p), np.nan)

    for t in range(lookback, len(p)):
        m[t] = np.log(p[t] / p[t - lookback])

    return m

# Step 4 - has_lookahead
import numpy as np

def has_lookahead(feature_fn, x):
    """Return True if changing the last element of x changes any earlier feature value.

    NaN counts as equal to NaN.
    """
    base = feature_fn(x)
    perturbed = x.copy()
    perturbed[-1] += 1000
    changed = not np.allclose(base[:-1], feature_fn(perturbed)[:-1], equal_nan=True)
    
    return changed

# Step 5 - audit_features
import numpy as np

def audit_features(feature_fns, x):
    """Return {name: has_lookahead(fn, x)} for every feature function."""
    return {name: has_lookahead(fn, x) for name, fn in feature_fns.items()}

# Step 6 - purged_walk_forward_splits
import numpy as np

def purged_walk_forward_splits(n_samples, n_splits, embargo):
    """Return expanding-window (train, test) splits with an embargo gap before each test block."""
    fold_size = n_samples // (n_splits + 1)
    splits = []

    for k in range(1, n_splits + 1):
        start = k * fold_size
        end = n_samples if k == n_splits else (k + 1) * fold_size
        test = np.arange(start, end)
        train = np.arange(0, max(start - embargo, 0))
        splits.append((train, test))
        
    return splits

# Step 7 - fit_ols
import numpy as np

def fit_ols(X, y):
    """Prepend an intercept column and return the least-squares coefficients."""
    X1 = np.column_stack([np.ones(len(X)), X])
    
    return np.linalg.lstsq(X1, y, rcond=None)[0]

# Step 8 - predict_ols
import numpy as np

def predict_ols(X, coef):
    """Return OLS predictions, where coef[0] is the intercept and coef[1:] are the slopes."""
    return coef[0] + X @ coef[1:]

# Step 9 - r2_score
import numpy as np

def r2_score(y_true, y_pred):
    """Return 1 - SS_res / SS_tot, or 0.0 when SS_tot is 0."""
    y_mean = np.mean(y_true)
    ss_tot = np.sum((y_true - y_mean) ** 2)
    ss_res = np.sum((y_true - y_pred) ** 2)
    
    return 0.0 if ss_tot == 0 else 1 - ss_res / ss_tot

# Step 10 - information_coefficient
import numpy as np

def information_coefficient(y_true, y_pred):
    """Return the Pearson correlation, or 0.0 if either input has zero variance."""
    y_mean = np.mean(y_true)
    y_pred_mean = np.mean(y_pred)
    dt = y_true 
    dp = y_pred

    if np.var(y_true) == 0 or np.var(y_pred) == 0:
        return 0.0
    else:
        numerator = np.sum((y_true - y_mean) * (y_pred - y_pred_mean))
        denominator = np.sqrt(np.sum((y_true - y_mean) ** 2))* np.sqrt(np.sum((y_pred - y_pred_mean) ** 2))
        ic = numerator / denominator
        return ic

# Step 11 - sharpe_ratio
import numpy as np

def sharpe_ratio(returns, periods_per_year):
    """Return the annualized Sharpe ratio, mean / std(ddof=1) * sqrt(periods_per_year).

    Returns 0.0 for zero volatility or fewer than two observations.
    """
    if len(returns) < 2 or np.std(returns, ddof=1) == 0:
        return 0.0
    else:
        return np.mean(returns) / np.std(returns, ddof=1) * np.sqrt(periods_per_year)

# Step 12 - walk_forward_predict
import numpy as np

def walk_forward_predict(X, y, splits):
    """Fit on the train rows of each split and predict its test rows.

    Rows without a prediction are NaN. Folds with an empty training set are skipped.
    """
    preds = np.full(len(y), np.nan)

    for train_idx, test_idx in splits:
        if len(train_idx) == 0: continue
        coef = fit_ols(X[train_idx], y[train_idx])
        preds[test_idx] = predict_ols(X[test_idx], coef) 

    return preds

# Step 13 - positions_from_predictions
import numpy as np

def positions_from_predictions(preds, threshold):
    """Return sign(pred) where abs(pred) >= threshold, else 0.0; NaN maps to 0.0."""
    return np.where(np.abs(preds) >= threshold, np.sign(preds), 0.0)

# Step 14 - strategy_returns
import numpy as np

def strategy_returns(positions, forward_returns, cost_bps):
    """Return strategy returns net of transaction costs.

    Turnover is abs(pos_t - pos_{t-1}), starting from a flat position,
    and costs cost_bps basis points per unit traded.
    """
    gross = positions * forward_returns
    turnover = np.abs(np.diff(positions, prepend=0))
    
    return gross - turnover * cost_bps / 10000

# Step 15 - permutation_pvalue
import numpy as np

def permutation_pvalue(positions, forward_returns, n_permutations, seed):
    """Return the one-sided permutation p-value of the mean gross strategy return.

    Shuffles forward_returns n_permutations times and returns
    (count + 1) / (n_permutations + 1), where count is the number of shuffles
    that do at least as well as the observed mean.
    """
    observed = np.mean(positions * forward_returns)
    rng = np.random.default_rng(seed)
    count = 0

    for _ in range(n_permutations):
        shuffled = rng.permutation(forward_returns)
        stat = np.mean(positions * shuffled)
        if stat >= observed:
            count += 1
    
    return (count + 1) / (n_permutations + 1)

# Step 16 - deflate_pvalue
import numpy as np

def deflate_pvalue(p_value, n_trials):
    """Return the Bonferroni-adjusted p-value, capped at 1.0."""
    return min(1.0, p_value * n_trials)

# Step 17 - backtest_report
import numpy as np

def backtest_report(net_returns, oos_pred, y_true, p_value, n_trials, periods_per_year):
    """Return a summary dict with performance metrics, p-values and a keep/reject verdict.

    ic and oos_r2 use only positions where oos_pred is not NaN.
    """
    mask = ~np.isnan(oos_pred)
    oos_r2 = r2_score(y_true[mask], oos_pred[mask])
    ic = information_coefficient(y_true[mask], oos_pred[mask])
    sharpe = sharpe_ratio(net_returns, periods_per_year)
    deflated = deflate_pvalue(p_value, n_trials)

    return {"n_periods": int(len(net_returns)),
            "sharpe": round(sharpe, 4),
            "ic": round(ic, 4),
            "oos_r2": round(oos_r2, 4),
            "p_value": round(p_value, 4),
            "deflated_p_value": round(deflated, 4),
            "verdict": "keep" if deflated < 0.05 else "reject"}

