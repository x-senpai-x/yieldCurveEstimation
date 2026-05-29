"""Markov Switching Dynamic Nelson-Siegel model.

This module implements the paper-style state-space model with a hidden Markov
regime and an approximate Bayesian/Kalman filter that collapses the posterior
Gaussian mixture after each observation.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import dual_annealing, minimize
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from .nelson_siegel import fit_nelson_siegel_factors, nelson_siegel_loadings


@dataclass(frozen=True)
class FilterResult:
    log_likelihood: float
    states: np.ndarray
    covariances: np.ndarray
    regime_probabilities: np.ndarray


@dataclass(frozen=True)
class ForecastResult:
    mean: np.ndarray
    std: np.ndarray
    percentiles: np.ndarray
    regime_probabilities: np.ndarray
    raw_paths: np.ndarray
    state_paths: np.ndarray
    regime_paths: np.ndarray


@dataclass(frozen=True)
class MixtureForecastResult:
    mean: np.ndarray
    covariance: np.ndarray
    std: np.ndarray
    regime_probabilities: np.ndarray
    component_counts: np.ndarray
    component_weights: tuple[np.ndarray, ...]
    component_means: tuple[np.ndarray, ...]
    component_covariances: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class ModelSpec:
    """Parameter restrictions for paper-style model variants."""

    name: str
    n_regimes: int = 2
    switch_lambda: bool = True
    switch_mu: bool = True
    switch_a: bool = True
    switch_h: bool = False
    switch_q: bool = False
    a_form: str = "full"
    h_form: str = "diagonal"

    def __post_init__(self) -> None:
        if self.n_regimes < 1:
            raise ValueError("n_regimes must be at least 1")
        if self.a_form not in {"full", "diagonal"}:
            raise ValueError("a_form must be 'full' or 'diagonal'")
        if self.h_form not in {"full", "diagonal"}:
            raise ValueError("h_form must be 'full' or 'diagonal'")


def paper_model_specs() -> tuple[ModelSpec, ...]:
    """Return the five nested specifications discussed in the paper."""

    return (
        ModelSpec(
            name="model_1_dns",
            n_regimes=1,
            switch_lambda=False,
            switch_mu=False,
            switch_a=False,
            switch_h=False,
            switch_q=False,
            a_form="full",
            h_form="full",
        ),
        ModelSpec(
            name="model_2_switch_lambda_full",
            n_regimes=2,
            switch_lambda=True,
            switch_mu=False,
            switch_a=False,
            switch_h=False,
            switch_q=False,
            a_form="full",
            h_form="full",
        ),
        ModelSpec(
            name="model_3_switch_lambda_diagonal",
            n_regimes=2,
            switch_lambda=True,
            switch_mu=False,
            switch_a=False,
            switch_h=False,
            switch_q=False,
            a_form="diagonal",
            h_form="diagonal",
        ),
        ModelSpec(
            name="model_4_switch_lambda_mu_full",
            n_regimes=2,
            switch_lambda=True,
            switch_mu=True,
            switch_a=False,
            switch_h=False,
            switch_q=False,
            a_form="full",
            h_form="full",
        ),
        ModelSpec(
            name="model_5_switch_lambda_mu_a_diagonal",
            n_regimes=2,
            switch_lambda=True,
            switch_mu=True,
            switch_a=True,
            switch_h=False,
            switch_q=False,
            a_form="diagonal",
            h_form="diagonal",
        ),
    )


@dataclass(frozen=True)
class ModelSuiteResult:
    models: dict[str, "MSDNSModel"]
    comparison: pd.DataFrame


def fit_model_suite(
    yields: np.ndarray,
    maturities_months: np.ndarray,
    *,
    specs: tuple[ModelSpec, ...] | None = None,
    fit_kwargs: dict[str, Any] | None = None,
    seed: int | None = 42,
) -> ModelSuiteResult:
    """Fit the paper model suite and return AIC/BIC comparison metadata."""

    specs = paper_model_specs() if specs is None else specs
    fit_kwargs = {} if fit_kwargs is None else dict(fit_kwargs)
    models: dict[str, MSDNSModel] = {}
    rows = []
    for spec in specs:
        model = MSDNSModel(seed=seed, spec=spec)
        model.fit(yields, maturities_months, **fit_kwargs)
        summary = model.summary()
        models[spec.name] = model
        rows.append(
            {
                "model": spec.name,
                "n_regimes": spec.n_regimes,
                "a_form": spec.a_form,
                "h_form": spec.h_form,
                "switch_lambda": spec.switch_lambda,
                "switch_mu": spec.switch_mu,
                "switch_a": spec.switch_a,
                "switch_h": spec.switch_h,
                "switch_q": spec.switch_q,
                "n_params": model.n_params_,
                "log_likelihood": summary["log_likelihood"],
                "aic": summary["aic"],
                "bic": summary["bic"],
                "optimizer_success": summary["optimizer_success"],
                "optimizer_message": summary["optimizer_message"],
            }
        )
    comparison = pd.DataFrame(rows).sort_values("aic").reset_index(drop=True)
    return ModelSuiteResult(models=models, comparison=comparison)


class MSDNSModel:
    """Dynamic Nelson-Siegel model with optional Markov switching."""

    def __init__(
        self,
        n_regimes: int = 2,
        *,
        seed: int | None = 42,
        covariance: str = "diagonal",
        spec: ModelSpec | None = None,
    ) -> None:
        if spec is None:
            spec = ModelSpec(
                name="custom_all_switching",
                n_regimes=n_regimes,
                switch_lambda=n_regimes > 1,
                switch_mu=n_regimes > 1,
                switch_a=n_regimes > 1,
                switch_h=n_regimes > 1,
                switch_q=n_regimes > 1,
                a_form="full",
                h_form="diagonal",
            )
        n_regimes = spec.n_regimes
        if n_regimes < 1:
            raise ValueError("n_regimes must be at least 1")
        if covariance != "diagonal":
            raise ValueError("Only diagonal covariance is implemented in the refactor")
        if spec.h_form == "full" and covariance != "diagonal":
            raise ValueError("Only diagonal observation covariance is implemented")
        self.spec = spec
        self.n_regimes = int(n_regimes)
        self.seed = seed
        self.covariance = covariance
        self.rng = np.random.default_rng(seed)

        self.maturities_months: np.ndarray | None = None
        self.params_: np.ndarray | None = None
        self.optimizer_result_: Any | None = None
        self.stage_results_: dict[str, Any] = {}
        self.filter_result_: FilterResult | None = None
        self.n_params_: int | None = None
        self.aic_: float | None = None
        self.bic_: float | None = None
        self.is_fitted = False

    def fit(
        self,
        yields: np.ndarray,
        maturities_months: np.ndarray,
        *,
        optimization_method: str = "multi_stage",
        max_iterations: int = 300,
        initial_params: np.ndarray | None = None,
        raise_on_failure: bool = False,
    ) -> "MSDNSModel":
        """Estimate parameters by approximate maximum likelihood."""

        y = self._validate_yields(yields)
        self.maturities_months = np.asarray(maturities_months, dtype=float)
        if y.shape[1] != len(self.maturities_months):
            raise ValueError("yield columns must match maturities")

        start = initial_params if initial_params is not None else self._initialize_parameters(y)
        bounds = self._parameter_bounds(y.shape[1])

        if optimization_method == "multi_stage":
            anneal_iter = max(1, max_iterations // 3)
            local_iter = max(1, max_iterations // 3)
            final_iter = max(1, max_iterations - anneal_iter - local_iter)

            annealed = dual_annealing(
                self.negative_log_likelihood,
                bounds=bounds,
                args=(y,),
                x0=start,
                maxiter=anneal_iter,
                seed=self.seed,
                no_local_search=True,
            )
            self.stage_results_["annealing"] = annealed
            local = minimize(
                self.negative_log_likelihood,
                annealed.x,
                args=(y,),
                method="Nelder-Mead",
                options={"maxiter": local_iter, "xatol": 1e-4, "fatol": 1e-4},
            )
            self.stage_results_["nelder_mead"] = local
            result = minimize(
                self.negative_log_likelihood,
                local.x,
                args=(y,),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": final_iter},
            )
            self.stage_results_["final"] = result
        elif optimization_method == "local":
            result = minimize(
                self.negative_log_likelihood,
                start,
                args=(y,),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": max_iterations},
            )
            self.stage_results_["local"] = result
        elif optimization_method == "none":
            result = SimpleNamespace(
                x=np.asarray(start, dtype=float),
                success=True,
                message="No optimization requested",
                fun=np.nan,
            )
            self.stage_results_["none"] = result
        else:
            raise ValueError("optimization_method must be 'multi_stage', 'local', or 'none'")

        if not getattr(result, "success", False):
            message = f"MSDNS optimizer did not converge: {getattr(result, 'message', 'unknown')}"
            if raise_on_failure:
                raise RuntimeError(message)
            warnings.warn(message, RuntimeWarning, stacklevel=2)

        self.params_ = np.asarray(result.x, dtype=float)
        self.optimizer_result_ = result
        self.n_params_ = len(self.params_)
        self.filter_result_ = self.filter(y, params=self.params_)
        n_obs = y.shape[0]
        self.aic_ = 2 * self.n_params_ - 2 * self.filter_result_.log_likelihood
        self.bic_ = self.n_params_ * np.log(n_obs) - 2 * self.filter_result_.log_likelihood
        self.is_fitted = True
        return self

    def filter(self, yields: np.ndarray, params: np.ndarray | None = None) -> FilterResult:
        """Run the approximate paper filter for a parameter vector."""

        y = self._validate_yields(yields)
        if self.maturities_months is None:
            raise ValueError("maturities must be set by fit before filtering")
        if y.shape[1] != len(self.maturities_months):
            raise ValueError("yield columns must match maturities")
        params = self._require_params(params)
        parts = self._unpack_parameters(params, y.shape[1])

        transition = parts["transition"]
        regime_prob = _stationary_distribution(transition)
        initial_state_means, initial_state_covariances = self._initial_regime_state_distributions(parts)
        state_mean = regime_prob @ initial_state_means
        state_cov = _collapse_covariance(initial_state_means, initial_state_covariances, regime_prob)

        n_obs = y.shape[0]
        states = np.zeros((n_obs, 3))
        covariances = np.zeros((n_obs, 3, 3))
        regime_probabilities = np.zeros((n_obs, self.n_regimes))
        log_likelihood = 0.0

        for t in range(n_obs):
            predicted_states = np.zeros((self.n_regimes, 3))
            predicted_covariances = np.zeros((self.n_regimes, 3, 3))
            if t == 0:
                predicted_probs = regime_prob.copy()
                predicted_states[:] = initial_state_means
                predicted_covariances[:] = initial_state_covariances
            else:
                predicted_probs = regime_prob @ transition
                for regime in range(self.n_regimes):
                    predicted_states[regime] = (
                        parts["mu"][regime] + parts["a"][regime] @ state_mean
                    )
                    predicted_covariances[regime] = (
                        parts["a"][regime] @ state_cov @ parts["a"][regime].T
                        + parts["h"][regime]
                    )

            log_weights = np.full(self.n_regimes, -np.inf)
            updated_states = np.zeros((self.n_regimes, 3))
            updated_covariances = np.zeros((self.n_regimes, 3, 3))

            for regime in range(self.n_regimes):
                loadings = nelson_siegel_loadings(
                    self.maturities_months, parts["lambda"][regime]
                )
                innovation_covariance = (
                    loadings @ predicted_covariances[regime] @ loadings.T
                    + parts["q"][regime]
                )
                innovation_covariance = _make_positive_definite(innovation_covariance)
                innovation = y[t] - loadings @ predicted_states[regime]

                log_weights[regime] = np.log(max(predicted_probs[regime], 1e-300))
                log_weights[regime] += multivariate_normal.logpdf(
                    innovation,
                    mean=np.zeros(y.shape[1]),
                    cov=innovation_covariance,
                    allow_singular=False,
                )

                kalman_gain = np.linalg.solve(
                    innovation_covariance,
                    loadings @ predicted_covariances[regime],
                ).T
                updated_states[regime] = predicted_states[regime] + kalman_gain @ innovation
                updated_covariances[regime] = (
                    predicted_covariances[regime]
                    - kalman_gain @ loadings @ predicted_covariances[regime]
                )
                updated_covariances[regime] = _symmetrize(updated_covariances[regime])

            period_log_likelihood = float(logsumexp(log_weights))
            if not np.isfinite(period_log_likelihood):
                raise FloatingPointError("Non-finite likelihood in filter")
            log_likelihood += period_log_likelihood

            regime_prob = np.exp(log_weights - period_log_likelihood)
            state_mean = regime_prob @ updated_states
            state_cov = np.zeros((3, 3))
            for regime in range(self.n_regimes):
                diff = updated_states[regime] - state_mean
                state_cov += regime_prob[regime] * (
                    updated_covariances[regime] + np.outer(diff, diff)
                )
            state_cov = _make_positive_definite(_symmetrize(state_cov))

            states[t] = state_mean
            covariances[t] = state_cov
            regime_probabilities[t] = regime_prob

        return FilterResult(
            log_likelihood=float(log_likelihood),
            states=states,
            covariances=covariances,
            regime_probabilities=regime_probabilities,
        )

    def forecast(
        self,
        horizon: int,
        *,
        n_simulations: int = 1000,
        seed: int | None = None,
        include_observation_noise: bool = True,
    ) -> ForecastResult:
        """Forecast future yield distributions by Monte Carlo simulation."""

        if not self.is_fitted or self.params_ is None or self.filter_result_ is None:
            raise ValueError("Model must be fitted before forecasting")
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        if n_simulations <= 0:
            raise ValueError("n_simulations must be positive")

        rng = np.random.default_rng(self.seed if seed is None else seed)
        m = len(self.maturities_months)
        parts = self._unpack_parameters(self.params_, m)
        current_state_mean = self.filter_result_.states[-1]
        current_state_cov = _make_positive_definite(self.filter_result_.covariances[-1])
        current_probs = self.filter_result_.regime_probabilities[-1]

        raw_paths = np.zeros((horizon, m, n_simulations))
        state_paths = np.zeros((horizon, 3, n_simulations))
        regime_paths = np.zeros((horizon, n_simulations), dtype=int)

        for simulation in range(n_simulations):
            state = rng.multivariate_normal(current_state_mean, current_state_cov)
            regime = int(rng.choice(self.n_regimes, p=current_probs))
            for step in range(horizon):
                regime = int(rng.choice(self.n_regimes, p=parts["transition"][regime]))
                state_mean = parts["mu"][regime] + parts["a"][regime] @ state
                state = rng.multivariate_normal(state_mean, parts["h"][regime])
                loadings = nelson_siegel_loadings(
                    self.maturities_months, parts["lambda"][regime]
                )
                yield_mean = loadings @ state
                if include_observation_noise:
                    simulated_yields = rng.multivariate_normal(yield_mean, parts["q"][regime])
                else:
                    simulated_yields = yield_mean
                raw_paths[step, :, simulation] = simulated_yields
                state_paths[step, :, simulation] = state
                regime_paths[step, simulation] = regime

        regime_probabilities = np.zeros((horizon, self.n_regimes))
        for step in range(horizon):
            for regime in range(self.n_regimes):
                regime_probabilities[step, regime] = np.mean(regime_paths[step] == regime)

        return ForecastResult(
            mean=raw_paths.mean(axis=2),
            std=raw_paths.std(axis=2),
            percentiles=np.percentile(raw_paths, [5, 25, 50, 75, 95], axis=2),
            regime_probabilities=regime_probabilities,
            raw_paths=raw_paths,
            state_paths=state_paths,
            regime_paths=regime_paths,
        )

    def forecast_mixture(
        self,
        horizon: int,
        *,
        include_observation_noise: bool = True,
    ) -> MixtureForecastResult:
        """Forecast exactly by enumerating the finite Gaussian regime mixture.

        For two regimes and horizon 12, this keeps 4096 path components, matching
        the paper's tractable mixture forecast.
        """

        if not self.is_fitted or self.params_ is None or self.filter_result_ is None:
            raise ValueError("Model must be fitted before forecasting")
        if horizon <= 0:
            raise ValueError("horizon must be positive")

        m = len(self.maturities_months)
        parts = self._unpack_parameters(self.params_, m)
        current_state_mean = self.filter_result_.states[-1]
        current_state_cov = _make_positive_definite(self.filter_result_.covariances[-1])
        current_probs = self.filter_result_.regime_probabilities[-1]

        components = [(1.0, None, current_state_mean, current_state_cov)]
        means = np.zeros((horizon, m))
        covariances = np.zeros((horizon, m, m))
        regime_probabilities = np.zeros((horizon, self.n_regimes))
        component_counts = np.zeros(horizon, dtype=int)
        component_weights = []
        component_means = []
        component_covariances = []

        for step in range(horizon):
            next_components = []
            observation_weights = []
            observation_means = []
            observation_covariances = []

            for weight, previous_regime, state_mean, state_cov in components:
                if previous_regime is None:
                    next_regime_probs = current_probs @ parts["transition"]
                else:
                    next_regime_probs = parts["transition"][previous_regime]
                for regime in range(self.n_regimes):
                    transition_weight = weight * next_regime_probs[regime]
                    if transition_weight <= 0:
                        continue
                    next_state_mean = parts["mu"][regime] + parts["a"][regime] @ state_mean
                    next_state_cov = (
                        parts["a"][regime] @ state_cov @ parts["a"][regime].T
                        + parts["h"][regime]
                    )
                    next_state_cov = _make_positive_definite(next_state_cov)
                    loadings = nelson_siegel_loadings(
                        self.maturities_months, parts["lambda"][regime]
                    )
                    obs_mean = loadings @ next_state_mean
                    obs_cov = loadings @ next_state_cov @ loadings.T
                    if include_observation_noise:
                        obs_cov = obs_cov + parts["q"][regime]
                    obs_cov = _make_positive_definite(obs_cov)

                    next_components.append(
                        (transition_weight, regime, next_state_mean, next_state_cov)
                    )
                    observation_weights.append(transition_weight)
                    observation_means.append(obs_mean)
                    observation_covariances.append(obs_cov)
                    regime_probabilities[step, regime] += transition_weight

            weights = np.asarray(observation_weights, dtype=float)
            weights = weights / weights.sum()
            obs_means = np.asarray(observation_means)
            obs_covs = np.asarray(observation_covariances)
            means[step] = weights @ obs_means
            covariances[step] = _collapse_covariance(obs_means, obs_covs, weights)
            component_counts[step] = len(next_components)
            component_weights.append(weights.copy())
            component_means.append(obs_means.copy())
            component_covariances.append(obs_covs.copy())
            components = next_components

        return MixtureForecastResult(
            mean=means,
            covariance=covariances,
            std=np.sqrt(np.maximum(np.diagonal(covariances, axis1=1, axis2=2), 0.0)),
            regime_probabilities=regime_probabilities,
            component_counts=component_counts,
            component_weights=tuple(component_weights),
            component_means=tuple(component_means),
            component_covariances=tuple(component_covariances),
        )

    def negative_log_likelihood(self, params: np.ndarray, yields: np.ndarray) -> float:
        try:
            if not self._parameters_are_admissible(params, yields.shape[1]):
                return 1e12
            return -self.filter(yields, params=params).log_likelihood
        except Exception:
            return 1e12

    def summary(self) -> dict[str, Any]:
        if not self.is_fitted or self.params_ is None or self.filter_result_ is None:
            raise ValueError("Model has not been fitted")
        parts = self._unpack_parameters(self.params_, len(self.maturities_months))
        return {
            "n_regimes": self.n_regimes,
            "maturities_months": self.maturities_months.copy(),
            "log_likelihood": self.filter_result_.log_likelihood,
            "aic": self.aic_,
            "bic": self.bic_,
            "lambda": parts["lambda"].copy(),
            "mu": parts["mu"].copy(),
            "a": parts["a"].copy(),
            "h": parts["h"].copy(),
            "q": parts["q"].copy(),
            "transition": parts["transition"].copy(),
            "expected_durations": _expected_regime_durations(parts["transition"]),
            "average_regime_probabilities": self.filter_result_.regime_probabilities.mean(axis=0),
            "optimizer_success": bool(getattr(self.optimizer_result_, "success", False)),
            "optimizer_message": str(getattr(self.optimizer_result_, "message", "")),
        }

    def _initialize_parameters(self, yields: np.ndarray) -> np.ndarray:
        m = yields.shape[1]
        lambda_count = self._regime_count(self.spec.switch_lambda)
        mu_count = self._regime_count(self.spec.switch_mu)
        a_count = self._regime_count(self.spec.switch_a)
        h_count = self._regime_count(self.spec.switch_h)
        q_count = self._regime_count(self.spec.switch_q)

        if self.n_regimes == 1:
            lambdas_all = np.array([0.0609], dtype=float)
        elif self.n_regimes == 2:
            lambdas_all = np.array([0.12, 0.05], dtype=float)
        else:
            lambdas_all = np.linspace(0.05, 0.15, self.n_regimes)
        lambdas = lambdas_all if self.spec.switch_lambda else np.array([float(lambdas_all.mean())])

        factors = fit_nelson_siegel_factors(yields, self.maturities_months, float(lambdas_all.mean()))
        mu, a = _estimate_var1(factors)
        residuals = factors[1:] - (mu + factors[:-1] @ a.T)
        h_cov_raw = np.cov(residuals.T)
        if np.shape(h_cov_raw) != (3, 3) or not np.all(np.isfinite(h_cov_raw)):
            h_cov_raw = np.diag(np.maximum(np.var(residuals, axis=0), 1e-3))
        h_cov = _make_positive_definite(h_cov_raw)
        h_diag = np.maximum(np.diag(h_cov), 1e-3)
        fitted_yields = nelson_siegel_loadings(self.maturities_months, float(lambdas_all.mean())) @ factors.T
        q_diag = np.maximum(np.var(yields - fitted_yields.T, axis=0), 1e-4)

        mu_params = np.vstack(
            [mu + self.rng.normal(0.0, 0.02, size=3) for _ in range(mu_count)]
        )
        a_matrices = [
            _stabilize_transition_matrix(a + self.rng.normal(0.0, 0.01, size=(3, 3)))
            for _ in range(a_count)
        ]
        if self.spec.a_form == "diagonal":
            a_params = np.vstack([np.diag(matrix) for matrix in a_matrices])
        else:
            a_params = np.asarray(a_matrices).reshape(a_count, 9)

        if self.spec.h_form == "diagonal":
            h_params = np.vstack([h_diag for _ in range(h_count)])
        else:
            cholesky = np.linalg.cholesky(h_cov)
            h_params = np.vstack([_pack_cholesky(cholesky) for _ in range(h_count)])
        q_params = np.vstack([q_diag for _ in range(q_count)])

        logits = np.zeros((self.n_regimes, max(0, self.n_regimes - 1)))
        if self.n_regimes == 1:
            pass
        elif self.n_regimes == 2:
            logits[0, 0] = 2.5
            logits[1, 0] = -2.5
        else:
            logits[:, :] = -2.0
            for regime in range(self.n_regimes - 1):
                logits[regime, regime] = 2.0

        return np.concatenate(
            [
                lambdas,
                mu_params.ravel(),
                a_params.ravel(),
                h_params.ravel(),
                q_params.ravel(),
                logits.ravel(),
            ]
        )

    def _parameter_bounds(self, n_maturities: int) -> list[tuple[float, float]]:
        bounds: list[tuple[float, float]] = []
        bounds.extend([(0.005, 0.5)] * self._regime_count(self.spec.switch_lambda))
        bounds.extend([(-25.0, 25.0)] * (self._regime_count(self.spec.switch_mu) * 3))
        a_params_per_regime = 3 if self.spec.a_form == "diagonal" else 9
        bounds.extend(
            [(-0.999, 0.999)] * (self._regime_count(self.spec.switch_a) * a_params_per_regime)
        )
        h_count = self._regime_count(self.spec.switch_h)
        if self.spec.h_form == "diagonal":
            bounds.extend([(1e-7, 25.0)] * (h_count * 3))
        else:
            for _ in range(h_count):
                bounds.extend(
                    [
                        (1e-7, 5.0),
                        (-5.0, 5.0),
                        (1e-7, 5.0),
                        (-5.0, 5.0),
                        (-5.0, 5.0),
                        (1e-7, 5.0),
                    ]
                )
        bounds.extend([(1e-7, 25.0)] * (self._regime_count(self.spec.switch_q) * n_maturities))
        bounds.extend([(-8.0, 8.0)] * (self.n_regimes * max(0, self.n_regimes - 1)))
        return bounds

    def _unpack_parameters(self, params: np.ndarray, n_maturities: int) -> dict[str, np.ndarray]:
        params = np.asarray(params, dtype=float)
        idx = 0
        lambda_count = self._regime_count(self.spec.switch_lambda)
        lambdas_raw = params[idx : idx + lambda_count]
        idx += lambda_count
        lambdas = _expand_regime_parameter(lambdas_raw, self.n_regimes)

        mu_count = self._regime_count(self.spec.switch_mu)
        mu_raw = params[idx : idx + mu_count * 3].reshape(mu_count, 3)
        idx += mu_count * 3
        mu = _expand_regime_parameter(mu_raw, self.n_regimes)

        a_count = self._regime_count(self.spec.switch_a)
        if self.spec.a_form == "diagonal":
            a_raw = params[idx : idx + a_count * 3].reshape(a_count, 3)
            idx += a_count * 3
            a = np.asarray([np.diag(diag) for diag in _expand_regime_parameter(a_raw, self.n_regimes)])
        else:
            a_raw = params[idx : idx + a_count * 9].reshape(a_count, 3, 3)
            idx += a_count * 9
            a = _expand_regime_parameter(a_raw, self.n_regimes)

        h_count = self._regime_count(self.spec.switch_h)
        if self.spec.h_form == "diagonal":
            h_raw = params[idx : idx + h_count * 3].reshape(h_count, 3)
            idx += h_count * 3
            h = np.asarray(
                [np.diag(np.maximum(diag, 1e-10)) for diag in _expand_regime_parameter(h_raw, self.n_regimes)]
            )
        else:
            h_raw = params[idx : idx + h_count * 6].reshape(h_count, 6)
            idx += h_count * 6
            h = np.asarray(
                [
                    _cholesky_covariance(chol_params)
                    for chol_params in _expand_regime_parameter(h_raw, self.n_regimes)
                ]
            )

        q_count = self._regime_count(self.spec.switch_q)
        q_diag_raw = params[idx : idx + q_count * n_maturities].reshape(q_count, n_maturities)
        idx += q_count * n_maturities
        q_diag = _expand_regime_parameter(q_diag_raw, self.n_regimes)
        logits = params[idx : idx + self.n_regimes * max(0, self.n_regimes - 1)].reshape(
            self.n_regimes, max(0, self.n_regimes - 1)
        )

        transition = np.zeros((self.n_regimes, self.n_regimes))
        if self.n_regimes == 1:
            transition[0, 0] = 1.0
        else:
            for row in range(self.n_regimes):
                row_logits = np.concatenate([logits[row], np.array([0.0])])
                row_logits -= row_logits.max()
                exp_logits = np.exp(row_logits)
                transition[row] = exp_logits / exp_logits.sum()

        return {
            "lambda": lambdas,
            "mu": mu,
            "a": a,
            "h": h,
            "q": np.asarray([np.diag(np.maximum(diag, 1e-10)) for diag in q_diag]),
            "transition": transition,
        }

    def _regime_count(self, switches: bool) -> int:
        return self.n_regimes if switches and self.n_regimes > 1 else 1

    def _parameters_are_admissible(self, params: np.ndarray, n_maturities: int) -> bool:
        if not np.all(np.isfinite(params)):
            return False
        parts = self._unpack_parameters(params, n_maturities)
        if np.any(parts["lambda"] <= 0):
            return False
        for matrix in parts["a"]:
            if np.max(np.abs(np.linalg.eigvals(matrix))) >= 0.999:
                return False
        return True

    def _initial_regime_state_distributions(
        self, parts: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        means = np.zeros((self.n_regimes, 3))
        covariances = np.zeros((self.n_regimes, 3, 3))
        identity = np.eye(3)

        for regime in range(self.n_regimes):
            a = parts["a"][regime]
            h = parts["h"][regime]
            try:
                means[regime] = np.linalg.solve(identity - a, parts["mu"][regime])
            except np.linalg.LinAlgError:
                means[regime] = np.linalg.lstsq(identity - a, parts["mu"][regime], rcond=None)[0]

            if np.max(np.abs(np.linalg.eigvals(a))) < 0.999:
                try:
                    covariances[regime] = solve_discrete_lyapunov(a, h)
                except Exception:
                    covariances[regime] = h
            else:
                covariances[regime] = h * 100.0
            covariances[regime] = _make_positive_definite(covariances[regime])

        return means, covariances

    def _require_params(self, params: np.ndarray | None) -> np.ndarray:
        if params is None:
            if self.params_ is None:
                raise ValueError("params must be provided before fitting")
            return self.params_
        return np.asarray(params, dtype=float)

    @staticmethod
    def _validate_yields(yields: np.ndarray) -> np.ndarray:
        y = np.asarray(yields, dtype=float)
        if y.ndim != 2:
            raise ValueError("yields must be a two-dimensional array")
        if y.shape[0] < 2 or y.shape[1] < 3:
            raise ValueError("yields must have at least two rows and three maturities")
        if np.isnan(y).any():
            raise ValueError("yields contains NaN values")
        return y


def _estimate_var1(factors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = factors[:-1]
    y = factors[1:]
    design = np.column_stack([np.ones(len(x)), x])
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    mu = coefficients[0]
    a = coefficients[1:].T
    return mu, a


def _expand_regime_parameter(values: np.ndarray, n_regimes: int) -> np.ndarray:
    values = np.asarray(values)
    if len(values) == n_regimes:
        return values
    if len(values) != 1:
        raise ValueError("Parameter can only be common or regime-specific")
    return np.repeat(values, n_regimes, axis=0)


def _pack_cholesky(cholesky: np.ndarray) -> np.ndarray:
    return np.array(
        [
            cholesky[0, 0],
            cholesky[1, 0],
            cholesky[1, 1],
            cholesky[2, 0],
            cholesky[2, 1],
            cholesky[2, 2],
        ],
        dtype=float,
    )


def _cholesky_covariance(params: np.ndarray) -> np.ndarray:
    diagonal_floor = 1e-10
    lower = np.array(
        [
            [max(params[0], diagonal_floor), 0.0, 0.0],
            [params[1], max(params[2], diagonal_floor), 0.0],
            [params[3], params[4], max(params[5], diagonal_floor)],
        ],
        dtype=float,
    )
    return _make_positive_definite(lower @ lower.T)


def _expected_regime_durations(transition: np.ndarray) -> np.ndarray:
    diagonal = np.diag(transition)
    durations = np.full(len(diagonal), np.inf)
    mask = diagonal < 1.0
    durations[mask] = 1.0 / (1.0 - diagonal[mask])
    return durations


def _stabilize_transition_matrix(matrix: np.ndarray, radius: float = 0.98) -> np.ndarray:
    eigen_radius = float(np.max(np.abs(np.linalg.eigvals(matrix))))
    if eigen_radius >= radius:
        return matrix * (radius / eigen_radius)
    return matrix


def _stationary_distribution(transition: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eig(transition.T)
    index = int(np.argmin(np.abs(values - 1.0)))
    stationary = np.real(vectors[:, index])
    if stationary.sum() < 0:
        stationary *= -1
    stationary = np.maximum(stationary, 0.0)
    if stationary.sum() == 0 or not np.all(np.isfinite(stationary)):
        return np.ones(transition.shape[0]) / transition.shape[0]
    return stationary / stationary.sum()


def _collapse_covariance(
    means: np.ndarray,
    covariances: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    collapsed_mean = weights @ means
    collapsed_covariance = np.zeros_like(covariances[0])
    for index, weight in enumerate(weights):
        diff = means[index] - collapsed_mean
        collapsed_covariance += weight * (covariances[index] + np.outer(diff, diff))
    return _make_positive_definite(_symmetrize(collapsed_covariance))


def _symmetrize(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.T)


def _make_positive_definite(matrix: np.ndarray, jitter: float = 1e-8) -> np.ndarray:
    result = _symmetrize(matrix)
    for _ in range(8):
        try:
            np.linalg.cholesky(result)
            return result
        except np.linalg.LinAlgError:
            result = result + np.eye(result.shape[0]) * jitter
            jitter *= 10.0
    eigenvalues = np.linalg.eigvalsh(result)
    min_eigenvalue = float(eigenvalues.min())
    if min_eigenvalue <= 0:
        result = result + np.eye(result.shape[0]) * (-min_eigenvalue + jitter)
    return _symmetrize(result)
