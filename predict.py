"""
Thai League 1 Score Predictor -- command-line interface.

Commands:
  list        -- show this season's 16 teams
  ratings     -- show attack & defense ratings for all teams
  quit        -- exit

Otherwise: type a home team, then an away team to get a prediction.

Usage:
    python predict.py
"""

from dixon_coles import DixonColes, load_matches

CURRENT_SEASON_TEAMS = [
    "Ayutthaya Utd", "Bangkok Utd", "Buriram Utd", "Chiangrai Utd",
    "Chonburi", "Lamphun Warrior", "Pathum Utd", "Port FC",
    "Prachuap", "Ratchaburi", "Rayong", "Sukhothai", "Uthai Thani",
    "Pattani FC", "Rasi Salai United", "Sisaket United",
]

PROMOTED = {"Pattani FC", "Rasi Salai United", "Sisaket United"}


def build_elo_ratings(matches, K=30, home_adv=100, base=1500):
    """
    Build Elo ratings chronologically from all match data.
    Returns a dict of {team: elo_rating} after processing every match.
    """
    import pandas as pd
    df = matches.sort_values("date").reset_index(drop=True)
    ratings = {}
    for _, row in df.iterrows():
        home, away = row["home_team"], row["away_team"]
        hg, ag = int(row["home_goals"]), int(row["away_goals"])
        if home not in ratings: ratings[home] = base
        if away not in ratings: ratings[away] = base
        r_home = ratings[home] + home_adv
        r_away = ratings[away]
        exp_home = 1 / (1 + 10 ** ((r_away - r_home) / 400))
        if hg > ag:   score = 1.0
        elif hg < ag: score = 0.0
        else:         score = 0.5
        ratings[home] += K * (score - exp_home)
        ratings[away] += K * ((1 - score) - (1 - exp_home))
    return ratings


def print_team_list():
    print("\n  2026-27 Thai League 1 teams:")
    for t in sorted(CURRENT_SEASON_TEAMS):
        tag = "  [promoted]" if t in PROMOTED else ""
        print(f"    - {t}{tag}")
    print()


def print_ratings(model, elo_ratings=None):
    current_with_ratings = [t for t in CURRENT_SEASON_TEAMS if t in model.attack]
    promoted_no_rating   = [t for t in CURRENT_SEASON_TEAMS if t not in model.attack]

    # Sort by DC net strength (attack + defense)
    ranked = sorted(current_with_ratings, key=lambda t: -(model.attack[t] + model.defense[t]))

    # Build Elo rank lookup for current teams
    elo_rank = {}
    if elo_ratings:
        elo_current = {t: elo_ratings.get(t, 1500) for t in CURRENT_SEASON_TEAMS}
        for rank, t in enumerate(sorted(elo_current, key=lambda x: -elo_current[x]), 1):
            elo_rank[t] = (rank, elo_current[t])

    print()
    print("  ── Dixon-Coles Ratings (based on xG & goals, time-decay weighted) ──")
    print(f"  {'#':>3}  {'Team':<22}  {'Attack':>8}  {'Defense':>9}  {'Net':>6}  {'Elo Rank':>9}  {'Elo':>6}")
    print(f"  {'-'*3}  {'-'*22}  {'-'*8}  {'-'*9}  {'-'*6}  {'-'*9}  {'-'*6}")
    for i, t in enumerate(ranked, 1):
        atk = model.attack[t]
        dfs = model.defense[t]
        net = atk + dfs
        if elo_ratings and t in elo_rank:
            er, ev = elo_rank[t]
            elo_str = f"#{er:<3}  {ev:>6.0f}"
        else:
            elo_str = "  n/a    n/a"
        print(f"  {i:>3}  {t:<22}  {atk:>+8.3f}  {dfs:>+9.3f}  {net:>+6.3f}  {elo_str}")

    if promoted_no_rating:
        print(f"\n  Promoted (no League 1 history — default rating used):")
        for t in promoted_no_rating:
            ev = elo_ratings.get(t, 1500) if elo_ratings else 1500
            er = elo_rank.get(t, (0, ev))[0]
            print(f"    - {t:<22}  DC: default   Elo: #{er} ({ev:.0f})")

    print()
    print("  DC Attack:   higher = scores more goals")
    print("  DC Defense:  higher = concedes fewer (positive = strong defender)")
    print("  DC Net:      combined DC strength  |  Elo: form-based, updates each match")
    print()

    if elo_ratings:
        print("  ── Elo Ranking (pure results-based, responds faster to recent form) ──")
        elo_sorted = sorted(
            [(t, elo_ratings.get(t, 1500)) for t in CURRENT_SEASON_TEAMS],
            key=lambda x: -x[1]
        )
        print(f"  {'#':>3}  {'Team':<22}  {'Elo Rating':>10}  {'DC Rank':>8}")
        print(f"  {'-'*3}  {'-'*22}  {'-'*10}  {'-'*8}")
        dc_rank = {t: i for i, t in enumerate(ranked, 1)}
        for i, (t, ev) in enumerate(elo_sorted, 1):
            dc_r = dc_rank.get(t, "n/a")
            promoted_tag = "  [promoted]" if t in PROMOTED else ""
            print(f"  {i:>3}  {t:<22}  {ev:>10.0f}  {str(dc_r):>8}{promoted_tag}")
        print()


def print_prediction(model, home, away):
    result = model.predict(home, away)
    xg_home, xg_away = result["expected_goals"]
    top_score, top_pct = result["top_scorelines"][0]

    h_label = f"{result['home_team']} (H)"
    a_label = f"{result['away_team']} (A)"
    width = max(len(h_label), len(a_label), 40)
    divider = "=" * (width + 20)

    outcome = result["predicted_outcome"]
    if outcome == "Home Win":
        outcome_str = f"► {result['home_team']} WIN"
    elif outcome == "Away Win":
        outcome_str = f"► {result['away_team']} WIN"
    else:
        outcome_str = "► DRAW"

    print(f"\n  {divider}")
    print(f"  {h_label}  vs  {a_label}")
    print(f"  {divider}")
    print(f"  Expected goals    :  {xg_home:.2f}  -  {xg_away:.2f}")
    print(f"  Win / Draw / Loss :  {result['home_win_pct']}%  /  {result['draw_pct']}%  /  {result['away_win_pct']}%")
    print(f"  Predicted result  :  {outcome_str}")
    print()
    print(f"  ★ Most likely scoreline :  {top_score}  ({top_pct}% probability)")
    print()
    print(f"  Top 5 scorelines:")
    for score, pct in result["top_scorelines"]:
        bar = "█" * int(pct / 2)
        marker = " ◄" if score == top_score else ""
        print(f"    {score:6s}  {pct:5.1f}%  {bar}{marker}")
    print()


def resolve(name, model):
    """Match a typed name to a current-season team, with partial matching."""
    if name in CURRENT_SEASON_TEAMS:
        return name
    candidates = [t for t in CURRENT_SEASON_TEAMS if name.lower() in t.lower()]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        print(f"  ! '{name}' matches multiple teams: {', '.join(candidates)}")
        print(f"    Please be more specific.")
        return None
    print(f"  ! '{name}' isn't in the 2026-27 roster.")
    print(f"    Type 'list' to see valid team names.")
    return None


def main():
    print("\nLoading Thai League 1 data and fitting model...")
    matches = load_matches("tpl_matches_combined.csv")
    model = DixonColes().fit(matches)
    elo_ratings = build_elo_ratings(matches)
    print(f"  Model ready — {len(matches)} historical matches, time-decay active.\n")
    print("  Commands: 'list' = teams  |  'ratings' = team strengths  |  'quit' = exit")
    print("  Otherwise: enter home team then away team for a prediction.\n")

    while True:
        home = input("Home team: ").strip()
        if not home:
            continue
        if home.lower() in ("quit", "exit", "q"):
            break
        if home.lower() == "list":
            print_team_list()
            continue
        if home.lower() == "ratings":
            print_ratings(model, elo_ratings)
            continue

        away = input("Away team: ").strip()
        if not away:
            continue
        if away.lower() in ("quit", "exit", "q"):
            break
        if away.lower() == "list":
            print_team_list()
            continue
        if away.lower() == "ratings":
            print_ratings(model, elo_ratings)
            continue

        home_resolved = resolve(home, model)
        away_resolved = resolve(away, model)
        if home_resolved is None or away_resolved is None:
            continue

        print_prediction(model, home_resolved, away_resolved)


if __name__ == "__main__":
    main()
