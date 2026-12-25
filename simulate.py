"""
Thai League 1 -- Match Simulation Heatmap
==========================================
Runs 10,000 Poisson simulations for a given matchup and produces a
self-contained HTML file with an xG scoreline heatmap.

Usage:
    python simulate.py
    python simulate.py "Buriram Utd" "Port FC"

Output:
    match_simulation.html  (open in any browser)
"""

import sys
import numpy as np
from dixon_coles import DixonColes, load_matches

N_SIMS   = 10_000
MAX_GOALS = 6   # grid goes 0-6 on each axis; anything higher is clipped in

CURRENT_SEASON_TEAMS = [
    "Ayutthaya Utd", "Bangkok Utd", "Buriram Utd", "Chiangrai Utd",
    "Chonburi", "Lamphun Warrior", "Pathum Utd", "Port FC",
    "Prachuap", "Ratchaburi", "Rayong", "Sukhothai", "Uthai Thani",
    "Pattani FC", "Rasi Salai United", "Sisaket United",
]


# ── Resolve partial team name ──────────────────────────────────────────────
def resolve(name):
    if name in CURRENT_SEASON_TEAMS:
        return name
    candidates = [t for t in CURRENT_SEASON_TEAMS if name.lower() in t.lower()]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        print(f"  '{name}' matches: {', '.join(candidates)} — be more specific.")
        return None
    print(f"  '{name}' not found. Type 'list' to see teams.")
    return None


# ── Run simulation ─────────────────────────────────────────────────────────
def simulate(model, home, away, n=N_SIMS):
    lam_h, lam_a = model.expected_goals(home, away)
    home_goals = np.random.poisson(lam_h, n)
    away_goals = np.random.poisson(lam_a, n)

    grid = np.zeros((MAX_GOALS + 1, MAX_GOALS + 1))
    for hg, ag in zip(home_goals, away_goals):
        grid[min(hg, MAX_GOALS), min(ag, MAX_GOALS)] += 1
    grid /= n

    home_wins = int((home_goals > away_goals).sum())
    draws     = int((home_goals == away_goals).sum())
    away_wins = int((home_goals < away_goals).sum())

    top_idx = np.unravel_index(grid.argmax(), grid.shape)
    top_score = f"{top_idx[0]}-{top_idx[1]}"
    top_pct   = grid[top_idx] * 100

    hw_pct = home_wins / n * 100
    d_pct  = draws     / n * 100
    aw_pct = away_wins / n * 100

    # Apply same draw threshold as predict()
    DRAW_THRESHOLD = 12.5  # in percentage points
    top_outcome_pct = max(hw_pct, d_pct, aw_pct)
    if d_pct >= top_outcome_pct - DRAW_THRESHOLD:
        predicted_outcome = "Draw"
    elif hw_pct >= aw_pct:
        predicted_outcome = f"{home} Win"
    else:
        predicted_outcome = f"{away} Win"

    return {
        "lam_h": lam_h, "lam_a": lam_a,
        "grid": grid,
        "home_wins": hw_pct,
        "draws":     d_pct,
        "away_wins": aw_pct,
        "top_score": top_score,
        "top_pct":   top_pct,
        "predicted_outcome": predicted_outcome,
    }


# ── Build HTML ─────────────────────────────────────────────────────────────
def build_html(home, away, sim):
    grid = sim["grid"]
    max_prob = grid.max()

    def cell_color(prob):
        # Deep navy → electric teal gradient
        t = (prob / max_prob) ** 0.55  # gamma for better mid-range contrast
        r = int(10  + t * (0   - 10))
        g = int(20  + t * (210 - 20))
        b = int(60  + t * (190 - 60))
        alpha = 0.12 + t * 0.88
        return f"rgba({r},{g},{b},{alpha:.2f})"

    def text_color(prob):
        t = (prob / max_prob) ** 0.55
        return "#ffffff" if t > 0.35 else "#94a3b8"

    # Build grid rows (home goals = row index, away goals = col index)
    rows_html = ""
    for hg in range(MAX_GOALS + 1):
        cells = f'<td class="row-label">{hg}</td>'
        for ag in range(MAX_GOALS + 1):
            p = grid[hg, ag]
            pct = p * 100
            bg = cell_color(p)
            tc = text_color(p)
            is_top = (hg == int(sim["top_score"].split("-")[0]) and
                      ag == int(sim["top_score"].split("-")[1]))
            star = " ★" if is_top else ""
            cells += (
                f'<td style="background:{bg};color:{tc}" '
                f'title="{hg}-{ag}: {pct:.2f}%">'
                f'<span class="score-label">{hg}-{ag}</span>'
                f'<span class="pct-label">{pct:.1f}%{star}</span>'
                f'</td>'
            )
        rows_html += f"<tr>{cells}</tr>\n"

    col_headers = '<td class="corner-label">H \\ A</td>' + "".join(
        f'<th class="col-label">{ag}</th>' for ag in range(MAX_GOALS + 1)
    )

    legend_stops = " ".join(
        f'<span style="background:{cell_color(i/8)};width:28px;height:14px;'
        f'display:inline-block;border-radius:3px"></span>'
        for i in range(9)
    )

    # Outcome bars
    def bar(pct, color):
        return (
            f'<div class="bar-track">'
            f'<div class="bar-fill" style="width:{min(pct,100):.1f}%;background:{color}"></div>'
            f'</div>'
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{home} vs {away} — TPL Simulation</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}

  body {{
    background: #070d1a;
    color: #e2e8f0;
    font-family: 'Inter', sans-serif;
    min-height: 100vh;
    padding: 32px 20px 60px;
  }}

  .container {{ max-width: 900px; margin: 0 auto; }}

  /* Header */
  .header {{ text-align: center; margin-bottom: 36px; }}
  .league-badge {{
    display: inline-block;
    font-size: 11px; font-weight: 700; letter-spacing: 2px;
    color: #00d4aa; text-transform: uppercase;
    border: 1px solid rgba(0,212,170,0.3);
    border-radius: 20px; padding: 4px 14px; margin-bottom: 16px;
  }}
  .matchup {{
    font-size: clamp(22px, 5vw, 36px);
    font-weight: 800; letter-spacing: -0.5px; line-height: 1.1;
    color: #f8fafc;
  }}
  .matchup .vs {{ color: #475569; font-weight: 400; margin: 0 10px; font-size: 0.7em; }}
  .sub {{
    margin-top: 10px; font-size: 13px; color: #64748b;
    font-family: 'JetBrains Mono', monospace;
  }}

  /* Outcome strip */
  .outcomes {{
    display: grid; grid-template-columns: 1fr 1fr 1fr;
    gap: 12px; margin-bottom: 32px;
  }}
  .outcome-card {{
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 12px; padding: 16px 12px; text-align: center;
  }}
  .outcome-label {{ font-size: 11px; font-weight: 600; letter-spacing: 1.5px;
    text-transform: uppercase; color: #64748b; margin-bottom: 6px; }}
  .outcome-pct {{
    font-size: 28px; font-weight: 800;
    font-family: 'JetBrains Mono', monospace; line-height: 1;
  }}
  .outcome-team {{ font-size: 11px; color: #94a3b8; margin-top: 4px; }}
  .bar-track {{ background: rgba(255,255,255,0.07); border-radius: 4px;
    height: 5px; margin-top: 10px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 4px;
    transition: width 0.6s cubic-bezier(.4,0,.2,1); }}

  /* Top score callout */
  .top-score-banner {{
    background: linear-gradient(135deg, rgba(0,212,170,0.12), rgba(0,150,200,0.08));
    border: 1px solid rgba(0,212,170,0.25);
    border-radius: 14px; padding: 18px 24px;
    margin-bottom: 28px; display: flex;
    align-items: center; justify-content: space-between;
    flex-wrap: wrap; gap: 10px;
  }}
  .top-score-left {{ font-size: 13px; color: #94a3b8; }}
  .top-score-left strong {{ color: #e2e8f0; display: block;
    font-size: 12px; letter-spacing: 1px; text-transform: uppercase;
    margin-bottom: 2px; }}
  .top-score-value {{
    font-size: 42px; font-weight: 800;
    font-family: 'JetBrains Mono', monospace;
    color: #00d4aa; letter-spacing: 2px;
  }}
  .top-score-prob {{ font-size: 13px; color: #64748b; margin-top: 2px; }}

  /* xG line */
  .xg-row {{
    text-align: center; margin-bottom: 28px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 15px; color: #64748b;
  }}
  .xg-row span {{ color: #00d4aa; font-weight: 600; }}

  /* Heatmap */
  .heatmap-wrap {{
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px; padding: 24px 20px;
    margin-bottom: 20px; overflow-x: auto;
  }}
  .heatmap-title {{
    font-size: 11px; font-weight: 700; letter-spacing: 2px;
    text-transform: uppercase; color: #475569; margin-bottom: 16px;
  }}
  .axis-label {{
    font-size: 11px; font-weight: 600; letter-spacing: 1px;
    text-transform: uppercase; color: #475569;
    margin-bottom: 6px; text-align: center;
  }}
  .home-axis-wrap {{
    display: flex; gap: 8px; align-items: flex-start;
  }}
  .home-axis-label {{
    writing-mode: vertical-rl; text-orientation: mixed;
    transform: rotate(180deg);
    font-size: 11px; font-weight: 600; letter-spacing: 1px;
    text-transform: uppercase; color: #475569;
    padding: 10px 0; align-self: center;
  }}

  table.heatmap {{ border-collapse: separate; border-spacing: 4px;
    table-layout: fixed; }}
  table.heatmap td, table.heatmap th {{
    width: 76px; height: 62px;
    border-radius: 8px; text-align: center; vertical-align: middle;
    cursor: default; transition: transform 0.15s, box-shadow 0.15s;
    position: relative;
  }}
  table.heatmap td:hover {{ transform: scale(1.07);
    box-shadow: 0 0 0 2px rgba(0,212,170,0.5); z-index: 2; }}
  .row-label, .col-label, .corner-label {{
    background: transparent !important;
    color: #475569 !important;
    font-family: 'JetBrains Mono', monospace;
    font-size: 13px; font-weight: 600;
  }}
  .corner-label {{ color: #334155 !important; font-size: 10px; }}
  .score-label {{ display: block; font-size: 12px; font-weight: 700;
    font-family: 'JetBrains Mono', monospace; line-height: 1.2; }}
  .pct-label {{ display: block; font-size: 10px; font-weight: 500;
    line-height: 1.2; opacity: 0.9; }}

  /* Legend */
  .legend {{
    display: flex; align-items: center; gap: 10px;
    font-size: 11px; color: #475569; margin-top: 14px;
    justify-content: flex-end;
  }}

  /* Footer */
  .footer {{ text-align: center; font-size: 11px; color: #334155;
    margin-top: 40px; font-family: 'JetBrains Mono', monospace; }}
</style>
</head>
<body>
<div class="container">

  <div class="header">
    <div class="league-badge">Thai League 1 · 2026/27</div>
    <div class="matchup">
      {home}<span class="vs">vs</span>{away}
    </div>
    <div class="sub">{N_SIMS:,} Poisson simulations · Dixon-Coles model with time-decay</div>
  </div>

  <div class="outcomes">
    <div class="outcome-card">
      <div class="outcome-label">Home Win</div>
      <div class="outcome-pct" style="color:#00d4aa">{sim["home_wins"]:.1f}%</div>
      <div class="outcome-team">{home}</div>
      {bar(sim["home_wins"], "#00d4aa")}
    </div>
    <div class="outcome-card">
      <div class="outcome-label">Draw</div>
      <div class="outcome-pct" style="color:#94a3b8">{sim["draws"]:.1f}%</div>
      <div class="outcome-team">—</div>
      {bar(sim["draws"], "#475569")}
    </div>
    <div class="outcome-card">
      <div class="outcome-label">Away Win</div>
      <div class="outcome-pct" style="color:#f59e0b">{sim["away_wins"]:.1f}%</div>
      <div class="outcome-team">{away}</div>
      {bar(sim["away_wins"], "#f59e0b")}
    </div>
  </div>

  <div class="top-score-banner">
    <div class="top-score-left">
      <strong>★ Most likely scoreline</strong>
      {home} {sim["top_score"].split("-")[0]} – {sim["top_score"].split("-")[1]} {away}
      <div style="margin-top:8px;font-size:12px;color:#00d4aa;font-weight:700;letter-spacing:1px">
        ► Predicted result: {sim["predicted_outcome"]}
      </div>
    </div>
    <div>
      <div class="top-score-value">{sim["top_score"]}</div>
      <div class="top-score-prob">{sim["top_pct"]:.1f}% of simulations</div>
    </div>
  </div>

  <div class="xg-row">
    Expected goals &nbsp;·&nbsp;
    {home}: <span>{sim["lam_h"]:.2f}</span>
    &nbsp;&nbsp;|&nbsp;&nbsp;
    {away}: <span>{sim["lam_a"]:.2f}</span>
  </div>

  <div class="heatmap-wrap">
    <div class="heatmap-title">Scoreline probability heatmap</div>
    <div class="axis-label">← Away goals (0–{MAX_GOALS}+) →</div>
    <div class="home-axis-wrap">
      <div class="home-axis-label">← Home goals (0–{MAX_GOALS}+) →</div>
      <div>
        <table class="heatmap">
          <tr>{col_headers}</tr>
          {rows_html}
        </table>
      </div>
    </div>
    <div class="legend">
      <span>Low probability</span>
      {legend_stops}
      <span>High probability</span>
    </div>
  </div>

  <div class="footer">
    Hover over any cell for exact probability · Rows = home goals · Columns = away goals
  </div>

</div>
</body>
</html>"""
    return html


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    print("\nLoading model...")
    matches = load_matches("tpl_matches_combined.csv")
    model = DixonColes().fit(matches)
    print(f"  Ready — {len(matches)} matches, time-decay active.\n")

    # Team names from CLI args or interactive prompt
    if len(sys.argv) == 3:
        home_raw, away_raw = sys.argv[1], sys.argv[2]
    else:
        print("  Type 'list' to see available teams.\n")
        home_raw = input("Home team: ").strip()
        if home_raw.lower() == "list":
            print("\n  " + "\n  ".join(sorted(CURRENT_SEASON_TEAMS)) + "\n")
            home_raw = input("Home team: ").strip()
        away_raw = input("Away team: ").strip()
        if away_raw.lower() == "list":
            print("\n  " + "\n  ".join(sorted(CURRENT_SEASON_TEAMS)) + "\n")
            away_raw = input("Away team: ").strip()

    home = resolve(home_raw)
    away = resolve(away_raw)
    if not home or not away:
        return

    print(f"\n  Simulating {N_SIMS:,} matches: {home} vs {away}...")
    np.random.seed(42)
    sim = simulate(model, home, away)

    print(f"  Home win: {sim['home_wins']:.1f}%  Draw: {sim['draws']:.1f}%  Away win: {sim['away_wins']:.1f}%")
    print(f"  Most likely scoreline: {sim['top_score']} ({sim['top_pct']:.1f}%)")

    html = build_html(home, away, sim)
    fname = f"match_simulation.html"
    with open(fname, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\n  Saved → {fname}")
    print("  Open that file in your browser to see the heatmap.\n")


if __name__ == "__main__":
    main()
