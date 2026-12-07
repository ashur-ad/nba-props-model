"""Minutes x rate model that outputs a full distribution for PTS, REB, AST.

Structure (fit only on games before the prediction date):
  1. Minutes | plays: gradient boosting for the mean, a second gradient boosting for the spread,
     and the pooled shape of standardized residuals. Props are voided when a
     player sits, so for pricing we only need minutes given that he plays.
  2. Per-minute rate: his exponentially weighted rate, shrunk toward the
     league rate for his minutes tier (empirical Bayes, K minutes of prior).
  3. Context: a Poisson GLM with offset log(minutes * rate) learns multipliers
     for opponent defense, pace, home, rest and teammates who are out.
  4. Noise: negative binomial with a dispersion fit per stat.
Simulation draws minutes once per path and reuses it for all three stats, so
PTS, REB and AST stay correlated, and sums them per path for the combos (PRA, PR, PA, RA).
"""
from sklearn.ensemble import HistGradientBoostingRegressor
import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

STATS = ["PTS", "REB", "AST"]
# combo props: summed along each simulated path, so they keep the shared-minutes correlation
COMBOS = {"PRA": ("PTS", "REB", "AST"), "PR": ("PTS", "REB"), "PA": ("PTS", "AST"), "RA": ("REB", "AST")}
MIN_FEATS = ["F_MIN_EW5", "F_MIN_EW15", "F_MIN_LAST", "F_MIN_SD", "F_PLAY_RATE10",
             "F_PLAYED_LAST", "F_DNP_STREAK", "F_N_GAMES", "F_DAYS_SINCE", "F_B2B",
             "F_TM_OUT_MIN_IR", "F_TM_NEW_OUT_MIN_IR", "F_OWN_P_OUT", "F_OWN_QUESTIONABLE",
             "F_OWN_LISTED", "F_IR_COVERED", "F_NET_DIFF", "F_ABS_NET_DIFF", "HOME"]
# Teammate absences come from the last official injury report posted 30+ minutes
# before tip, not from who actually sat, so late scratches can't leak in.
K_PRIOR = 250.0  # minutes of league-average evidence mixed into every rate
GB_PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                 min_samples_leaf=50, random_state=0)


def _tier(m):
    return pd.cut(m, [-1, 12, 20, 28, 34, 60], labels=False)


class PropModel:
    def fit(self, tr: pd.DataFrame):
        tr = tr[(tr.PLAYED == 1) & tr.F_MIN_EW15.notna()].copy()
        X = tr[MIN_FEATS]
        self.min_mu = HistGradientBoostingRegressor(**GB_PARAMS).fit(X, tr.MIN)
        resid = tr.MIN - self.min_mu.predict(X)
        self.min_sd = HistGradientBoostingRegressor(**GB_PARAMS).fit(X, resid.abs())
        z = resid / np.clip(self.min_sd.predict(X), 1.0, None)
        self.z_pool = np.sort(z.to_numpy())

        # league per-minute prior by minutes tier
        tr["TIER"] = _tier(tr.F_MIN_EW15)
        self.prior = {s: (tr.groupby("TIER")[s].sum() / tr.groupby("TIER").MIN.sum()).to_dict() for s in STATS}
        self.league = {s: tr[s].sum() / tr.MIN.sum() for s in STATS}

        self.glm, self.r = {}, {}
        for s in STATS:
            rate = self._rate(tr, s)
            base = tr.MIN * rate
            ok = base > 0.5
            Xc = self._context(tr, s)[ok]
            self.glm[s] = PoissonRegressor(alpha=1e-4, max_iter=300).fit(
                Xc, tr[s][ok] / base[ok], sample_weight=base[ok])
            mu = base[ok] * self.glm[s].predict(Xc)
            # NB2 dispersion by method of moments: Var = mu + mu^2 / r
            excess = ((tr[s][ok] - mu) ** 2 - mu).sum() / (mu ** 2).sum()
            self.r[s] = 1.0 / max(excess, 1e-3)
        return self

    def _rate(self, df, s):
        raw = (df[f"EW_{s}"] / df.EW_MIN.replace(0, np.nan)).fillna(self.league[s])
        tier = _tier(df.F_MIN_EW15)
        prior = tier.map(self.prior[s]).fillna(self.league[s])
        n = df.EW_N.clip(upper=3000)
        return (raw * n + prior * K_PRIOR) / (n + K_PRIOR)

    def _context(self, df, s):
        lg_allow = {"PTS": 114.0, "REB": 44.0, "AST": 26.0}[s]
        return pd.DataFrame({
            "opp": np.log(df[f"O_ALLOW_{s}"].fillna(lg_allow) / lg_allow),
            "pace": np.log(df.F_PACE.fillna(100.0) / 100.0),
            "home": df.HOME,
            "b2b": df.F_B2B,
            "tm_out": df.F_TM_OUT_MIN_IR / 48.0,
            "tm_new": df.F_TM_NEW_OUT_MIN_IR / 48.0,
            "own_q": df.F_OWN_QUESTIONABLE,
            "net": df.F_NET_DIFF.fillna(0) / 10.0,
        }).fillna(0.0)

    def simulate(self, df: pd.DataFrame, n_sims=2000, seed=0):
        """Return dict stat -> array (rows, n_sims) of simulated outcomes, plus minutes."""
        rng = np.random.default_rng(seed)
        X = df[MIN_FEATS]
        mu_m = self.min_mu.predict(X)
        sd_m = np.clip(self.min_sd.predict(X), 1.0, None)
        z = rng.choice(self.z_pool, size=(len(df), n_sims))
        mins = np.clip(mu_m[:, None] + sd_m[:, None] * z, 0.0, 53.0)
        out = {"MIN": mins}
        for s in STATS:
            per_min = (self._rate(df, s) * self.glm[s].predict(self._context(df, s))).to_numpy()
            mu = mins * per_min[:, None]
            r = self.r[s]
            lam = rng.gamma(shape=r, scale=np.maximum(mu, 1e-9) / r)  # gamma-Poisson = NB
            out[s] = rng.poisson(lam)
        for c, parts in COMBOS.items():
            out[c] = sum(out[s] for s in parts)
        return out
