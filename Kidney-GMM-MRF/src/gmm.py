"""
gmm.py  —  Two-class multi-component Gaussian Mixture Model classifier.

Fixes over legacy GMMModifiedEM:
  1. Removes the _pdf() upper log-density clipping bug (clip(..., -700, 0)) that
     capped Gaussian densities at 1.0 and broke EM monotonicity.
  2. Models foreground (K_fg=4) and background (K_bg=8) with separate full-covariance
     Gaussian mixtures so multi-modal endoscopic backgrounds (tools, fat, red wall,
     specular highlights, dark shadows) are each represented cleanly.
  3. Computes exact log-likelihoods log P(x|FG) and log P(x|BG) via log-sum-exp,
     and applies balanced class priors (pi_fg = 0.5) to compute posterior P(FG|x)
     and P(BG|x) = 1 - P(FG|x) without class-imbalance collapse.
"""

import numpy as np
from sklearn.mixture import GaussianMixture
from src.config import (
    GMM_FG_COMPONENTS, GMM_BG_COMPONENTS,
    GMM_COV_TYPE, GMM_REG_COVAR,
    GMM_MAX_ITER, GMM_TOL, GMM_PI_FG,
    FEATURE_MODE, FEATURE_NAMES, RANDOM_STATE,
)


class DualGMMClassifier:
    """Separate foreground and background multi-component GMMs with Bayesian posterior."""

    def __init__(
        self,
        n_fg: int = GMM_FG_COMPONENTS,
        n_bg: int = GMM_BG_COMPONENTS,
        covariance_type: str = GMM_COV_TYPE,
        reg_covar: float = GMM_REG_COVAR,
        pi_fg: float = GMM_PI_FG,
        random_state: int = RANDOM_STATE,
    ):
        self.n_fg = int(n_fg)
        self.n_bg = int(n_bg)
        self.covariance_type = covariance_type
        self.reg_covar = float(reg_covar)
        self.pi_fg = float(pi_fg)
        self.pi_bg = 1.0 - float(pi_fg)
        self.random_state = int(random_state)
        self.feature_mode = FEATURE_MODE
        self.feature_names = list(FEATURE_NAMES)

        self.gmm_fg = GaussianMixture(
            n_components=self.n_fg,
            covariance_type=self.covariance_type,
            reg_covar=self.reg_covar,
            max_iter=GMM_MAX_ITER,
            tol=GMM_TOL,
            random_state=self.random_state,
        )
        self.gmm_bg = GaussianMixture(
            n_components=self.n_bg,
            covariance_type=self.covariance_type,
            reg_covar=self.reg_covar,
            max_iter=GMM_MAX_ITER,
            tol=GMM_TOL,
            random_state=self.random_state,
        )
        self.n_features = None
        self.n_fg_samples = 0
        self.n_bg_samples = 0
        self.fitted = False

    def fit(self, fg_samples: np.ndarray, bg_samples: np.ndarray, verbose: bool = True) -> "DualGMMClassifier":
        """Fit foreground and background GMMs independently on reconstructed samples."""
        if len(fg_samples) < self.n_fg or len(bg_samples) < self.n_bg:
            raise ValueError("Insufficient FG or BG samples to fit GMM.")
        if fg_samples.shape[1] != bg_samples.shape[1]:
            raise ValueError("FG and BG feature dimensions do not match.")

        self.n_features = int(fg_samples.shape[1])
        self.n_fg_samples = int(len(fg_samples))
        self.n_bg_samples = int(len(bg_samples))

        self.gmm_fg.fit(fg_samples.astype(np.float64))
        self.gmm_bg.fit(bg_samples.astype(np.float64))
        self.fitted = True

        if verbose:
            print(f"  FG GMM ({self.n_fg} comps, N={self.n_fg_samples:,}): "
                  f"converged={self.gmm_fg.converged_}, n_iter={self.gmm_fg.n_iter_}, "
                  f"avg_ll={self.gmm_fg.lower_bound_:.4f}")
            print(f"  BG GMM ({self.n_bg} comps, N={self.n_bg_samples:,}): "
                  f"converged={self.gmm_bg.converged_}, n_iter={self.gmm_bg.n_iter_}, "
                  f"avg_ll={self.gmm_bg.lower_bound_:.4f}")
        return self

    def score_log_likelihoods(self, feat: np.ndarray) -> tuple:
        """
        Compute per-pixel foreground and background log-likelihoods:
          log P(x | FG), log P(x | BG)
        """
        if not self.fitted:
            raise RuntimeError("DualGMMClassifier is not fitted yet.")
        if feat.shape[1] != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {feat.shape[1]}.")
        x = feat.astype(np.float64)
        ll_fg = self.gmm_fg.score_samples(x)
        ll_bg = self.gmm_bg.score_samples(x)
        return ll_fg, ll_bg

    def predict_proba_both(self, feat: np.ndarray) -> tuple:
        """
        Compute numerically stable foreground and background posteriors:
          P(FG | x) = sigmoid(log P(x|FG) + log(pi_fg) - log P(x|BG) - log(pi_bg))
          P(BG | x) = 1 - P(FG | x)
        Returns (p_fg, p_bg, ll_fg, ll_bg).
        """
        ll_fg, ll_bg = self.score_log_likelihoods(feat)
        log_prior_ratio = np.log(max(self.pi_fg, 1e-12)) - np.log(max(self.pi_bg, 1e-12))
        logit = np.clip((ll_fg - ll_bg) + log_prior_ratio, -50.0, 50.0)
        p_fg = (1.0 / (1.0 + np.exp(-logit))).astype(np.float32)
        p_bg = (1.0 - p_fg).astype(np.float32)
        return p_fg, p_bg, ll_fg.astype(np.float32), ll_bg.astype(np.float32)

    def predict_proba(self, feat: np.ndarray) -> np.ndarray:
        """Return P(FG | x) for backward compatibility."""
        p_fg, _, _, _ = self.predict_proba_both(feat)
        return p_fg

    def get_state(self) -> dict:
        return {
            "model_type": "DualGMMClassifier",
            "feature_mode": self.feature_mode,
            "feature_names": self.feature_names,
            "n_features": self.n_features,
            "n_fg": self.n_fg,
            "n_bg": self.n_bg,
            "covariance_type": self.covariance_type,
            "reg_covar": self.reg_covar,
            "pi_fg": self.pi_fg,
            "pi_bg": self.pi_bg,
            "n_fg_samples": self.n_fg_samples,
            "n_bg_samples": self.n_bg_samples,
            "fg_weights": self.gmm_fg.weights_.tolist(),
            "fg_means": self.gmm_fg.means_.tolist(),
            "fg_lower_bound": float(self.gmm_fg.lower_bound_),
            "fg_n_iter": int(self.gmm_fg.n_iter_),
            "bg_weights": self.gmm_bg.weights_.tolist(),
            "bg_means": self.gmm_bg.means_.tolist(),
            "bg_lower_bound": float(self.gmm_bg.lower_bound_),
            "bg_n_iter": int(self.gmm_bg.n_iter_),
        }


class GMMModifiedEM:
    """Legacy single-component shared-sigma GMM retained solely for unpickling legacy checkpoints."""

    def __init__(self):
        self.mu_fg = None
        self.mu_bg = None
        self.sigma = None
        self.pi_fg = 0.5
        self.pi_bg = 0.5
        self.log_likelihood_history = []
        self.n_iter = 0
        self.fitted = False

    def _pdf(self, x: np.ndarray, mu: np.ndarray) -> np.ndarray:
        eps = 1e-300
        diff = x - mu
        log_coeff = -0.5 * np.sum(np.log(2 * np.pi * self.sigma ** 2))
        log_exponent = -0.5 * np.sum((diff / (self.sigma + eps)) ** 2, axis=1)
        return np.exp(np.clip(log_coeff + log_exponent, -700, 0)).clip(eps)

    def _e_step(self, x: np.ndarray) -> tuple:
        eps = 1e-300
        pdf_fg = self._pdf(x, self.mu_fg) * self.pi_fg
        pdf_bg = self._pdf(x, self.mu_bg) * self.pi_bg
        total = np.maximum(pdf_fg + pdf_bg, eps)
        return pdf_fg / total, pdf_bg / total

    def predict_proba(self, feat: np.ndarray) -> np.ndarray:
        r_fg, _ = self._e_step(feat.astype(np.float64))
        return r_fg.astype(np.float32)

