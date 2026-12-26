"""Hidden Markov Model regime detection engine.

Fits a Gaussian HMM with configurable states, decodes regimes causally
with the forward algorithm (``predict_filtered`` / ``filtered_proba``),
also offers the smoothed Viterbi path (``predict``), and computes
regime-conditional statistics.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy import stats as sp_stats
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler

# Default regime labels
REGIME_LABELS = {0: "Quiet", 1: "Trending", 2: "Toxic"}


@dataclass
class RegimeStats:
    """Container for regime-conditional analysis results."""

    means: dict[int, dict[str, float]] = field(default_factory=dict)
    stds: dict[int, dict[str, float]] = field(default_factory=dict)
    skews: dict[int, dict[str, float]] = field(default_factory=dict)
    kurtoses: dict[int, dict[str, float]] = field(default_factory=dict)
    durations: dict[int, dict[str, float]] = field(default_factory=dict)
    transition_matrix: np.ndarray | None = None


@dataclass
class ModelSelection:
    """BIC/AIC model selection results."""

    n_states: list[int] = field(default_factory=list)
    bics: list[float] = field(default_factory=list)
    aics: list[float] = field(default_factory=list)
    log_likelihoods: list[float] = field(default_factory=list)
    best_n_bic: int = 0
    best_n_aic: int = 0


@dataclass
class Diagnostics:
    """Model diagnostics container.

    ``log_likelihood`` belongs to the fitted model, after its covariance floor.
    ``converged`` is True only if the last EM iteration changed the likelihood by
    less than the tolerance, not when EM stopped at its iteration limit or when
    the likelihood fell.
    """

    log_likelihood: float = 0.0
    n_iter: int = 0
    converged: bool = False
    monitor_history: list[float] = field(default_factory=list)


# A scaled column is a combination of others if less than this share of its spread
# is left after a least-squares fit on them. The covariance squares the share,
# so below about 1e-8 it cannot be told from zero in double precision.
DEPENDENT_TOL = 1e-8

# hmmlearn's messages for a restart that ended in parameters it cannot use.
SKIPPED_RESTART_ERRORS = ("positive-definite", "transmat_ rows must sum to 1")


def _require_finite(features: np.ndarray) -> None:
    """Raise ValueError if a feature is missing or infinite."""
    if not np.isfinite(features).all():
        raise ValueError("The features hold NaN or infinite values.")


def _describe_dependent_columns(scaled: np.ndarray, names: list[str]) -> list[str]:
    """Name each column that is constant or a combination of earlier columns.

    *scaled* holds columns with zero mean and unit variance; a constant column
    is all zeros.
    """
    kept: list[int] = []
    basis = np.empty((len(scaled), 0))
    found = []
    for j, name in enumerate(names):
        rest = scaled[:, j] / np.sqrt(len(scaled))
        for _ in range(2):  # the second pass removes the rounding error of the first
            rest = rest - basis @ (basis.T @ rest)
        size = np.linalg.norm(rest)
        if size > DEPENDENT_TOL:
            kept.append(j)
            basis = np.column_stack([basis, rest / size])
            continue
        weights = np.linalg.lstsq(scaled[:, kept], scaled[:, j], rcond=None)[0]
        sources = [names[k] for k, w in zip(kept, weights, strict=True) if abs(w) > 1e-6]
        found.append(f"{name} (from {', '.join(sources)})" if sources else f"{name} (constant)")
    return found


class RegimeDetector:
    """Gaussian HMM wrapper for market regime detection.

    Parameters
    ----------
    n_states : int
        Number of hidden states (default 3: Quiet, Trending, Toxic).
    covariance_type : str
        Covariance parameterization ('full', 'diag', 'tied', 'spherical').
    n_iter : int
        Maximum EM iterations.
    random_state : int
        Random seed for reproducibility.
    labels : dict[int, str] | None
        Human-readable regime labels.
    """

    def __init__(
        self,
        n_states: int = 3,
        covariance_type: str = "full",
        n_iter: int = 200,
        random_state: int = 42,
        labels: dict[int, str] | None = None,
    ) -> None:
        self.n_states = n_states
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.random_state = random_state
        self.labels = labels or {i: f"State_{i}" for i in range(n_states)}
        self.model: GaussianHMM | None = None
        self._fitted = False
        self._diagnostics = Diagnostics()
        self._scaler: StandardScaler | None = None

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def diagnostics(self) -> Diagnostics:
        return self._diagnostics

    def _to_array(self, X: pd.DataFrame | np.ndarray, scale: bool = True) -> np.ndarray:
        """Convert input to 2D numpy array, optionally applying the fitted scaler."""
        if isinstance(X, pd.DataFrame):
            arr = X.values.astype(np.float64)
        else:
            arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if scale and self._scaler is not None:
            arr = self._scaler.transform(arr)
        return arr

    def _regularize_covars(self, n_features: int, floor: float = 1e-3) -> None:
        """Add a small diagonal floor to covariance matrices for numerical stability."""
        if self.model is None:
            return
        if self.covariance_type == "full":
            covars = self.model.covars_.copy()
            eye = np.eye(n_features) * floor
            for i in range(len(covars)):
                covars[i] = (covars[i] + covars[i].T) / 2.0 + eye
            self.model._covars_ = covars
        elif self.covariance_type in ("diag", "spherical"):
            self.model._covars_ = np.maximum(self.model._covars_, floor)

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        n_restarts: int = 1,
    ) -> RegimeDetector:
        """Fit the HMM on a feature matrix.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix (e.g., from features.py).
        n_restarts : int
            Number of random restarts.  The run with the highest
            log-likelihood is kept.  Helps avoid local optima that
            collapse regimes.  A restart that ends in a covariance that is
            not positive-definite, or in transition probabilities that do
            not sum to 1, is skipped.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If ``n_restarts`` is below 1, if a feature is missing or infinite,
            if the covariance type is "full" or "tied" and a column is constant
            or a linear combination of others, or if every restart is skipped.
            The detector then keeps the model of an earlier fit.
        """
        if n_restarts < 1:
            raise ValueError(f"n_restarts must be at least 1, got {n_restarts}.")
        raw = self._to_array(X, scale=False)
        _require_finite(raw)
        # Standardize features to improve numerical conditioning
        scaler = StandardScaler()
        arr = scaler.fit_transform(raw)

        if self.covariance_type in ("full", "tied"):
            if isinstance(X, pd.DataFrame):
                names = [str(c) for c in X.columns]
            else:
                names = [f"column {j}" for j in range(arr.shape[1])]
            dependent = _describe_dependent_columns(arr, names)
            if dependent:
                raise ValueError(
                    f'covariance_type "{self.covariance_type}" needs linearly independent '
                    f"columns. Constant or combinations of others: {'; '.join(dependent)}. "
                    'Drop them, or use covariance_type "diag".'
                )

        best_model = None
        best_score = -np.inf
        restart_error = None

        for restart in range(n_restarts):
            seed = self.random_state + restart
            model = GaussianHMM(
                n_components=self.n_states,
                covariance_type=self.covariance_type,
                n_iter=self.n_iter,
                random_state=seed,
            )
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(arr)
                # No transition out of a state was seen, so none is more likely
                never_left = model.transmat_.sum(axis=1) == 0
                model.transmat_[never_left] = 1.0 / self.n_states
                score = model.score(arr)
            except ValueError as error:
                if not any(reason in str(error) for reason in SKIPPED_RESTART_ERRORS):
                    raise
                restart_error = error
                continue
            if score > best_score:
                best_score = score
                best_model = model

        if best_model is None and restart_error is not None:
            raise ValueError(
                f"All {n_restarts} restarts ended in a covariance that is not "
                "positive-definite or in transition probabilities that do not sum to 1. "
                'Use fewer states or columns, or covariance_type "diag".'
            ) from restart_error
        self.model = best_model
        self._scaler = scaler

        # Regularize covariance matrices to ensure positive-definiteness
        self._regularize_covars(arr.shape[1])

        self._fitted = True
        history = list(self.model.monitor_.history)
        self._diagnostics = Diagnostics(
            log_likelihood=float(self.model.score(arr)),
            n_iter=self.model.monitor_.iter,
            # hmmlearn's own flag is also True at the iteration limit and after a fall
            converged=len(history) >= 2 and bool(abs(history[-1] - history[-2]) < self.model.tol),
            monitor_history=history,
        )
        self._sort_states_by_volatility(arr)
        return self

    def _sort_states_by_volatility(self, X: np.ndarray) -> None:
        """Relabel states so that State 0 has lowest variance (Quiet)
        and the highest-variance state is last (Toxic)."""
        if self.model is None:
            return
        # Use trace of covariance as a volatility proxy
        # Use internal _covars_ for diag and spherical. After a fit both have the
        # compact shape n_components x n_features; spherical repeats one variance.
        if self.covariance_type in ("diag", "spherical"):
            raw_covars = self.model._covars_  # shape (n_components, n_features)
            vol = np.array([np.sum(c) for c in raw_covars])
        elif self.covariance_type == "full":
            raw_covars = self.model.covars_
            vol = np.array([np.trace(c) for c in raw_covars])
        else:  # tied
            return  # can't reorder with tied covariance

        order = np.argsort(vol)
        if np.array_equal(order, np.arange(self.n_states)):
            return  # already sorted

        self.model.means_ = self.model.means_[order]
        self.model.startprob_ = self.model.startprob_[order]
        self.model.transmat_ = self.model.transmat_[order][:, order]

        if self.covariance_type in ("diag", "spherical"):
            self.model._covars_ = raw_covars[order]
        elif self.covariance_type == "full":
            reordered = raw_covars[order].copy()
            # Enforce symmetry to avoid floating-point validation errors
            for i in range(len(reordered)):
                reordered[i] = (reordered[i] + reordered[i].T) / 2.0
            self.model._covars_ = reordered

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Decode most likely state sequence (Viterbi).

        **This is a smoother, not a filter.** Viterbi maximizes the joint
        likelihood of the whole path, so the label at time *t* depends on
        observations after *t*. It is the best retrospective estimate and
        is appropriate for visualization and post-hoc analysis, but using
        it as a trading signal is lookahead bias. Use
        :meth:`predict_filtered` for anything that must be causal.

        Returns
        -------
        states : ndarray of shape (n_samples,)
            Integer state labels at each timestep.
        """
        if not self._fitted:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        arr = self._to_array(X)
        return self.model.predict(arr)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Smoothed posterior state probabilities at each timestep.

        Forward-backward posteriors: P(z_t = k | o_1, ..., o_T) uses the
        **whole** sequence, so like :meth:`predict` these are smoothed and
        non-causal. Use :meth:`filtered_proba` for causal estimates.

        Returns
        -------
        probs : ndarray of shape (n_samples, n_states)
        """
        if not self._fitted:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        arr = self._to_array(X)
        return self.model.predict_proba(arr)

    def filtered_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Causal (filtered) posterior state probabilities.

        Runs the scaled forward algorithm only, so the value at time *t* is
        P(z_t = k | o_1, ..., o_t) and uses **no observation after t**:

            alpha_1 ∝ pi ⊙ b(o_1)
            alpha_t ∝ b(o_t) ⊙ (A^T alpha_{t-1})

        This is what a live system could compute at time *t*, which makes it
        the correct input for a backtest signal. Its prefix-invariance (the
        estimate at *t* never changes when later data arrives) is the
        property :meth:`predict_proba` and :meth:`predict` lack.

        Returns
        -------
        probs : ndarray of shape (n_samples, n_states)

        Raises
        ------
        ValueError
            If a feature is missing or infinite.
        """
        if not self._fitted:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        if len(X) == 0:
            return np.empty((0, self.n_states))
        _require_finite(self._to_array(X, scale=False))
        arr = self._to_array(X)

        log_b = self.model._compute_log_likelihood(arr)
        with np.errstate(divide="ignore"):
            log_pi = np.log(self.model.startprob_)
            log_A = np.log(self.model.transmat_)

        log_alpha = np.empty_like(log_b)
        log_alpha[0] = log_pi + log_b[0]
        log_alpha[0] -= logsumexp(log_alpha[0])
        for t in range(1, log_b.shape[0]):
            log_alpha[t] = log_b[t] + logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0)
            log_alpha[t] -= logsumexp(log_alpha[t])
        return np.exp(log_alpha)

    def predict_filtered(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Causal state estimates: argmax of the filtered posterior.

        The causal counterpart to :meth:`predict`. Use this for backtest
        signals; see :meth:`filtered_proba` for the mechanics.

        Returns
        -------
        states : ndarray of shape (n_samples,)
        """
        probs = self.filtered_proba(X)
        if probs.shape[0] == 0:
            return np.empty(0, dtype=int)
        return np.argmax(probs, axis=1).astype(int)

    def score(self, X: pd.DataFrame | np.ndarray) -> float:
        """Log-likelihood of the data under the fitted model."""
        if not self._fitted:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        return self.model.score(self._to_array(X))

    def bic(self, X: pd.DataFrame | np.ndarray) -> float:
        """Bayesian Information Criterion."""
        if not self._fitted:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        arr = self._to_array(X)
        n_samples, n_features = arr.shape
        n_params = self._count_params(n_features)
        ll = self.model.score(arr)  # total log-likelihood of the sequence
        return n_params * np.log(n_samples) - 2 * ll

    def aic(self, X: pd.DataFrame | np.ndarray) -> float:
        """Akaike Information Criterion."""
        if not self._fitted:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        arr = self._to_array(X)
        n_features = arr.shape[1]
        n_params = self._count_params(n_features)
        ll = self.model.score(arr)  # total log-likelihood of the sequence
        return 2 * n_params - 2 * ll

    def _count_params(self, n_features: int) -> int:
        """Count free parameters in the model."""
        k = self.n_states
        # Start probabilities: k-1
        # Transition matrix: k*(k-1)
        # Means: k * n_features
        n_params = (k - 1) + k * (k - 1) + k * n_features
        # Covariance parameters
        if self.covariance_type == "full":
            n_params += k * n_features * (n_features + 1) // 2
        elif self.covariance_type == "diag":
            n_params += k * n_features
        elif self.covariance_type == "spherical":
            n_params += k
        elif self.covariance_type == "tied":
            n_params += n_features * (n_features + 1) // 2
        return n_params

    def transition_matrix(self) -> np.ndarray:
        """Return the learned transition probability matrix."""
        if not self._fitted:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        return self.model.transmat_.copy()

    def regime_stats(
        self,
        X: pd.DataFrame | np.ndarray,
        returns: dict[str, np.ndarray] | None = None,
    ) -> RegimeStats:
        """Compute regime-conditional analysis.

        Parameters
        ----------
        X : array-like
            Feature matrix used for regime decoding.
        returns : dict mapping horizon label to return array, optional
            E.g., {"1s": ret_1s, "10s": ret_10s, "60s": ret_60s}.
            Each array should have the same length as X.

        Returns
        -------
        RegimeStats with means, stds, skews, kurtoses, durations,
        and transition_matrix.
        """
        states = self.predict(X)
        result = RegimeStats(transition_matrix=self.transition_matrix())

        # Use returns if provided, else use features for distribution stats
        data = returns or {}
        if not data:
            arr = self._to_array(X)
            data = {f"feature_{i}": arr[:, i] for i in range(arr.shape[1])}

        for state in range(self.n_states):
            mask = states == state
            if mask.sum() == 0:
                continue
            result.means[state] = {k: float(np.mean(v[mask])) for k, v in data.items()}
            result.stds[state] = {k: float(np.std(v[mask])) for k, v in data.items()}
            result.skews[state] = {k: float(sp_stats.skew(v[mask])) for k, v in data.items()}
            result.kurtoses[state] = {k: float(sp_stats.kurtosis(v[mask])) for k, v in data.items()}

        # Duration statistics
        result.durations = _compute_durations(states, self.n_states)
        return result

    def compare_threshold_regimes(
        self,
        X: pd.DataFrame | np.ndarray,
        threshold_states: np.ndarray,
    ) -> dict[str, Any]:
        """Compare HMM regimes against threshold-based regimes.

        Parameters
        ----------
        X : array-like
            Feature matrix.
        threshold_states : ndarray
            Regime labels from a simple threshold method.

        Returns
        -------
        dict with agreement_rate and confusion_matrix.
        """
        hmm_states = self.predict(X)
        agreement = np.mean(hmm_states == threshold_states)

        n_states_max = max(self.n_states, int(threshold_states.max()) + 1)
        confusion = np.zeros((n_states_max, n_states_max), dtype=int)
        for h, t in zip(hmm_states, threshold_states, strict=False):
            confusion[h, t] += 1

        return {
            "agreement_rate": float(agreement),
            "confusion_matrix": confusion,
        }


def select_model(
    X: pd.DataFrame | np.ndarray,
    state_range: range | list[int] | None = None,
    covariance_type: str = "full",
    n_iter: int = 200,
    random_state: int = 42,
) -> ModelSelection:
    """BIC/AIC model selection over a range of state counts.

    Each state count is fitted from several random starts and the best fit is
    kept, so that the criteria compare models and not failed optimizations.

    Parameters
    ----------
    X : array-like
        Feature matrix.
    state_range : iterable of ints
        Number of states to try (default: 2-5).

    Returns
    -------
    ModelSelection with results and best model count.
    """
    if state_range is None:
        state_range = range(2, 6)

    result = ModelSelection()
    for n in state_range:
        det = RegimeDetector(
            n_states=n,
            covariance_type=covariance_type,
            n_iter=n_iter,
            random_state=random_state,
        )
        det.fit(X, n_restarts=10)
        bic_val = det.bic(X)
        aic_val = det.aic(X)
        ll_val = det.score(X)
        result.n_states.append(n)
        result.bics.append(bic_val)
        result.aics.append(aic_val)
        result.log_likelihoods.append(ll_val)

    result.best_n_bic = result.n_states[int(np.argmin(result.bics))]
    result.best_n_aic = result.n_states[int(np.argmin(result.aics))]
    return result


def _compute_durations(states: np.ndarray, n_states: int) -> dict[int, dict[str, float]]:
    """Compute duration statistics per regime.

    Returns dict mapping state -> {mean, std, min, max, count}.
    """
    durations: dict[int, list[int]] = {s: [] for s in range(n_states)}
    if len(states) == 0:
        return {
            s: {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "count": 0}
            for s in range(n_states)
        }

    current_state = states[0]
    current_len = 1
    for s in states[1:]:
        if s == current_state:
            current_len += 1
        else:
            durations[current_state].append(current_len)
            current_state = s
            current_len = 1
    durations[current_state].append(current_len)

    result = {}
    for s in range(n_states):
        d = durations[s]
        if d:
            result[s] = {
                "mean": float(np.mean(d)),
                "std": float(np.std(d)),
                "min": float(np.min(d)),
                "max": float(np.max(d)),
                "count": len(d),
            }
        else:
            result[s] = {
                "mean": 0.0,
                "std": 0.0,
                "min": 0.0,
                "max": 0.0,
                "count": 0,
            }
    return result
