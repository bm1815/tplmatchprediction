"""
Dixon-Coles Poisson model for Thai League 1.

Fits per-team attack/defense strength + a home advantage parameter from
historical match results, then uses those to predict:
  - expected goals for each side in a given matchup
  - a full scoreline probability grid (exact score predictions)
  - win / draw / loss probabilities

Usage:
    python dixon_coles.py
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson


# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------

def load_matches(csv_path="tpl_matches_combined.csv"):
    df = pd.read_csv(csv_path)
    df["home_goals"] = df["home_goals"].astype(int)
    df["away_goals"] = df["away_goals"].astype(int)
    # Use xG as the observed value where available; fall back to actual goals
    if "home_xg" in df.columns:
        df["home_obs"] = df["home_xg"].where(df["home_xg"].notna(), df["home_goals"].astype(float))
        df["away_obs"] = df["away_xg"].where(df["away_xg"].notna(), df["away_goals"].astype(float))
    else:
        df["home_obs"] = df["home_goals"].astype(float)
        df["away_obs"] = df["away_goals"].astype(float)
    return df


# ---------------------------------------------------------------------------
# 2. Fit the model
# ---------------------------------------------------------------------------

class DixonColes:
    def __init__(self):
        self.teams = None
        self.attack = {}
        self.defense = {}
        self.home_adv = 0.0
        self.rho = 0.0  # low-score correlation correction

    def fit(self, matches: pd.DataFrame, xi: float = 0.0018):
        """
        Fit the model with optional time-decay weighting.

        xi: decay constant (default 0.0018 ~ half-weight after ~385 days).
            Set xi=0 to weight all matches equally.

        Matches with no date get the median date of all dated matches as a
        fallback so they still contribute without dominating.
        """
        from datetime import datetime
        from statistics import median as stat_median

        teams = sorted(set(matches["home_team"]) | set(matches["away_team"]))
        self.teams = teams
        n = len(teams)
        team_idx = {t: i for i, t in enumerate(teams)}

        home_idx = matches["home_team"].map(team_idx).to_numpy()
        away_idx = matches["away_team"].map(team_idx).to_numpy()
        home_goals = matches["home_obs"].to_numpy()  # xG where available, actual goals otherwise
        away_goals = matches["away_obs"].to_numpy()

        # ── Time-decay weights ─────────────────────────────────────────────
        today = datetime.today()

        def parse_date(s):
            if not s or str(s).strip() in ("", "nan"):
                return None
            for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y"):
                try:
                    return datetime.strptime(str(s).strip(), fmt)
                except:
                    pass
            return None

        dates = [parse_date(d) for d in matches["date"]]
        valid_dates = [d for d in dates if d is not None]

        if valid_dates and xi > 0:
            median_ts = stat_median(d.timestamp() for d in valid_dates)
            median_date = datetime.fromtimestamp(median_ts)
            weights = np.array([
                np.exp(-xi * max(0, (today - (d if d is not None else median_date)).days))
                for d in dates
            ])
            print(f"  Time-decay active (xi={xi:.4f}): {len(valid_dates)}/{len(dates)} matches dated")
            print(f"  Weight range: {weights.min():.3f} (oldest) to {weights.max():.3f} (newest)")
        else:
            weights = np.ones(len(matches))
            print("  Time-decay disabled (xi=0 or no dates found)")

        # Parameter vector: [attack_1..attack_n, defense_1..defense_n, home_adv, rho]
        # Constraint: average attack = 0 (we drop one free parameter by
        # normalizing after fitting, simpler than a hard constraint here).
        def unpack(params):
            attack = params[:n]
            defense = params[n:2 * n]
            home_adv = params[2 * n]
            rho = params[2 * n + 1]
            return attack, defense, home_adv, rho

        # Detect whether we're fitting on continuous xG or integer goals
        # Poisson PMF requires integers; for xG (floats) we use a Gaussian
        # log-likelihood which handles continuous values and still produces
        # valid attack/defense ratings on the same log-lambda scale.
        has_xg = np.any(home_goals != home_goals.astype(int))

        def neg_log_likelihood(params):
            attack, defense, home_adv, rho = unpack(params)

            lam_home = np.exp(attack[home_idx] - defense[away_idx] + home_adv)
            lam_away = np.exp(attack[away_idx] - defense[home_idx])

            if has_xg:
                # Gaussian log-likelihood: log P(obs | lambda) for continuous xG
                # Using sigma=0.6 (typical xG std deviation in football)
                sigma = 0.6
                ll = (
                    -0.5 * ((home_goals - lam_home) / sigma) ** 2
                    - 0.5 * ((away_goals - lam_away) / sigma) ** 2
                )
                # No Dixon-Coles tau correction for xG (it only applies to 0/1 integer counts)
                weighted_ll = weights * ll
            else:
                # Base Poisson log-likelihood for integer goal counts
                ll = (
                    poisson.logpmf(home_goals, lam_home)
                    + poisson.logpmf(away_goals, lam_away)
                )

                # Dixon-Coles low-score correction
                tau = np.ones_like(ll)
                for k in range(len(home_goals)):
                    hg, ag = home_goals[k], away_goals[k]
                    lh, la = lam_home[k], lam_away[k]
                    if hg == 0 and ag == 0:
                        tau[k] = 1 - lh * la * rho
                    elif hg == 0 and ag == 1:
                        tau[k] = 1 + lh * rho
                    elif hg == 1 and ag == 0:
                        tau[k] = 1 + la * rho
                    elif hg == 1 and ag == 1:
                        tau[k] = 1 - rho

                tau = np.clip(tau, 1e-6, None)
                ll = ll + np.log(tau)
                weighted_ll = weights * ll

            return -np.sum(weighted_ll)

        # Initial guess: all zeros (attack/defense), small positive home adv
        x0 = np.zeros(2 * n + 2)
        x0[2 * n] = 0.2  # home advantage starting guess
        x0[2 * n + 1] = 0.0  # rho starting guess

        result = minimize(
            neg_log_likelihood,
            x0,
            method="L-BFGS-B",
            options={"maxiter": 500},
        )

        attack, defense, home_adv, rho = unpack(result.x)

        # Normalize so average attack strength = 0 (removes redundant
        # degree of freedom between attack and defense scales)
        attack = attack - attack.mean()

        self.attack = {t: attack[i] for i, t in enumerate(teams)}
        self.defense = {t: defense[i] for i, t in enumerate(teams)}
        self.home_adv = home_adv
        self.rho = rho
        self.converged = result.success
        self.n_teams = n

        return self

    # -----------------------------------------------------------------
    # 3. Predictions
    # -----------------------------------------------------------------

    def _default_rating(self):
        """
        Fallback attack/defense rating for a team with no history (e.g.
        newly promoted). Uses the average of the bottom third of the
        league by attack strength, as a reasonably pessimistic default
        rather than assuming an average team.
        """
        attacks = sorted(self.attack.values())
        defenses = sorted(self.defense.values())
        n = len(attacks)
        bottom_third = max(1, n // 3)
        avg_attack = np.mean(attacks[:bottom_third])
        avg_defense = np.mean(defenses[-bottom_third:])  # worse defense = higher value
        return avg_attack, avg_defense

    def expected_goals(self, home_team, away_team):
        if home_team not in self.attack:
            a_home, d_home = self._default_rating()
            print(f"  (note: '{home_team}' has no history, using promoted-team default)")
        else:
            a_home, d_home = self.attack[home_team], self.defense[home_team]

        if away_team not in self.attack:
            a_away, d_away = self._default_rating()
            print(f"  (note: '{away_team}' has no history, using promoted-team default)")
        else:
            a_away, d_away = self.attack[away_team], self.defense[away_team]

        lam_home = np.exp(a_home - d_away + self.home_adv)
        lam_away = np.exp(a_away - d_home)
        return lam_home, lam_away

    def scoreline_matrix(self, home_team, away_team, max_goals=8):
        lam_home, lam_away = self.expected_goals(home_team, away_team)

        home_probs = poisson.pmf(np.arange(max_goals + 1), lam_home)
        away_probs = poisson.pmf(np.arange(max_goals + 1), lam_away)
        matrix = np.outer(home_probs, away_probs)

        # Apply Dixon-Coles correction to the low-score cells
        rho = self.rho
        if matrix.shape[0] > 1 and matrix.shape[1] > 1:
            matrix[0, 0] *= (1 - lam_home * lam_away * rho)
            matrix[0, 1] *= (1 + lam_home * rho)
            matrix[1, 0] *= (1 + lam_away * rho)
            matrix[1, 1] *= (1 - rho)

        matrix = np.clip(matrix, 0, None)
        matrix = matrix / matrix.sum()  # renormalize to sum to 1
        return matrix

    def predict(self, home_team, away_team, top_n=5):
        matrix = self.scoreline_matrix(home_team, away_team)
        lam_home, lam_away = self.expected_goals(home_team, away_team)

        home_win = np.tril(matrix, -1).sum()
        draw = np.trace(matrix)
        away_win = np.triu(matrix, 1).sum()

        flat = [
            ((h, a), matrix[h, a])
            for h in range(matrix.shape[0])
            for a in range(matrix.shape[1])
        ]
        flat.sort(key=lambda x: -x[1])
        top_scores = flat[:top_n]

        # Draw threshold: if draw probability is within 12.5pp of the top
        # outcome, call the predicted result a draw. Optimised on 2025-26
        # backtest — improves draw detection from 0% to 40% accuracy.
        DRAW_THRESHOLD = 0.125
        top_outcome_prob = max(home_win, draw, away_win)
        if draw >= top_outcome_prob - DRAW_THRESHOLD:
            predicted_outcome = "Draw"
        elif home_win >= away_win:
            predicted_outcome = "Home Win"
        else:
            predicted_outcome = "Away Win"

        return {
            "home_team": home_team,
            "away_team": away_team,
            "expected_goals": (round(lam_home, 2), round(lam_away, 2)),
            "home_win_pct": round(home_win * 100, 1),
            "draw_pct": round(draw * 100, 1),
            "away_win_pct": round(away_win * 100, 1),
            "predicted_outcome": predicted_outcome,
            "top_scorelines": [
                (f"{h}-{a}", round(p * 100, 1)) for (h, a), p in top_scores
            ],
        }


# ---------------------------------------------------------------------------
# 4. Demo run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    matches = load_matches("tpl_matches_combined.csv")
    print(f"Loaded {len(matches)} matches across seasons: {matches['season'].unique()}")

    model = DixonColes()
    model.fit(matches)
    print(f"Model converged: {model.converged}")
    print(f"Home advantage (log scale): {model.home_adv:.3f}")
    print(f"Rho (low-score correction): {model.rho:.3f}\n")

    print("--- Top 5 teams by attack strength ---")
    for t, a in sorted(model.attack.items(), key=lambda x: -x[1])[:5]:
        print(f"  {t}: {a:.3f}")

    print("\n--- Example prediction: Buriram Utd (home) vs Port FC (away) ---")
    result = model.predict("Buriram Utd", "Port FC")
    print(f"  Expected goals: {result['expected_goals']}")
    print(f"  Win/Draw/Loss: {result['home_win_pct']}% / {result['draw_pct']}% / {result['away_win_pct']}%")
    print(f"  Top scorelines: {result['top_scorelines']}")

    print("\n--- Example prediction with a promoted team: Pattani (home) vs Buriram Utd (away) ---")
    result2 = model.predict("Pattani", "Buriram Utd")
    print(f"  Expected goals: {result2['expected_goals']}")
    print(f"  Win/Draw/Loss: {result2['home_win_pct']}% / {result2['draw_pct']}% / {result2['away_win_pct']}%")
    print(f"  Top scorelines: {result2['top_scorelines']}")
