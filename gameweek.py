"""
Thai League 1 — gameweek pipeline (self-contained)
==================================================

Two modes, run from the project folder:

  1) PREDICT a gameweek (before matches are played):
       python gameweek.py predict --gw 5 --fixtures fixtures_gw5.csv

  2) RECORD results and score the predictions (after matches are played):
       python gameweek.py results --gw 5 --results results_gw5.csv

  3) Rebuild only the tracker dashboard:
       python gameweek.py tracker

Files it reads and writes (all in the same folder as this script):
  tpl_matches_combined.csv   master match database (appended to by 'results')
  prediction_tracker.json    scored prediction log (appended to by 'results')
  predictions_gwN.html       output of 'predict'
  review_gwN.html            output of 'results'
  tracker.html               season dashboard (rebuilt by 'results' and 'tracker')

FIXTURES CSV (for 'predict'), one row per match:
  date,home,away
  2026-10-17,Buriram Utd,Port FC
  ...
  Team names may be the display names used on fixture sites (e.g.
  "Buriram United") -- they are normalised through NAME_MAP below.

RESULTS CSV (for 'results'), one row per match:
  date,home,away,home_score,away_score,home_xg,away_xg,odds_home,odds_draw,odds_away
  2026-10-17,Buriram United,Port FC,2,1,1.85,1.10,1.60,3.90,5.00
  Only home_score and away_score are required. xG and odds are optional
  (leave blank if unknown). Odds are decimal and used for the market comparison.

Prediction rule (unchanged from the model):
  * Dixon-Coles fitted on all data available BEFORE the gameweek being scored
  * 10,000 Poisson simulations per match (seed 42, reproducible)
  * Draw threshold: call a draw when draw% is within 12.5pp of the top outcome
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd

from dixon_coles import DixonColes, load_matches

# ── Configuration (keep these fixed across gameweeks) ─────────────────────
N_SIMS = 10_000
MAX_GOALS = 6
DRAW_THRESHOLD = 12.5          # percentage points
SEED = 42
SEASON = "2026-27"
MASTER_CSV = "tpl_matches_combined.csv"
TRACKER_JSON = "prediction_tracker.json"
PROMOTED = {"Pattani FC", "Rasi Salai United", "Sisaket United"}

# Any name that appears in fixture/result sources -> the model's team name.
# Add to this if a new spelling appears; unknown names are reported as errors.
NAME_MAP = {
    "Buriram United": "Buriram Utd", "Buriram Utd": "Buriram Utd",
    "BG Pathum United": "Pathum Utd", "Pathum Utd": "Pathum Utd",
    "Chiangrai United": "Chiangrai Utd", "Chiangrai Utd": "Chiangrai Utd",
    "Chonburi FC": "Chonburi", "Chonburi": "Chonburi",
    "Bangkok United": "Bangkok Utd", "Bangkok Utd": "Bangkok Utd",
    "Sisaket United": "Sisaket United",
    "Rasisalai United": "Rasi Salai United", "Rasi Salai United": "Rasi Salai United",
    "Port FC": "Port FC",
    "Rayong FC": "Rayong", "Rayong": "Rayong",
    "Prachuap FC": "Prachuap", "Prachuap": "Prachuap",
    "Lamphun Warrior": "Lamphun Warrior",
    "Uthai Thani FC": "Uthai Thani", "Uthai Thani": "Uthai Thani",
    "Sukhothai FC": "Sukhothai", "Sukhothai": "Sukhothai",
    "Ayutthaya United FC": "Ayutthaya Utd", "Ayutthaya Utd": "Ayutthaya Utd",
    "Ratchaburi FC": "Ratchaburi", "Ratchaburi": "Ratchaburi",
    "Pattani FC": "Pattani FC",
}


def norm(name):
    name = str(name).strip()
    if name not in NAME_MAP:
        sys.exit(f"ERROR: unknown team name '{name}'. Add it to NAME_MAP in gameweek.py.")
    return NAME_MAP[name]


# ── Core prediction ────────────────────────────────────────────────────────
def simulate(model, home, away):
    """Return dict with xG, W/D/L %, predicted outcome, top score, top-5, grid."""
    np.random.seed(SEED)
    lam_h, lam_a = model.expected_goals(home, away)
    hg = np.random.poisson(lam_h, N_SIMS)
    ag = np.random.poisson(lam_a, N_SIMS)

    grid = np.zeros((MAX_GOALS + 1, MAX_GOALS + 1))
    for h, a in zip(hg, ag):
        grid[min(h, MAX_GOALS), min(a, MAX_GOALS)] += 1
    grid /= N_SIMS

    hw = (hg > ag).mean() * 100
    d = (hg == ag).mean() * 100
    aw = (hg < ag).mean() * 100

    top_idx = np.unravel_index(grid.argmax(), grid.shape)
    top_score = f"{top_idx[0]}-{top_idx[1]}"
    top_pct = grid[top_idx] * 100

    top_out = max(hw, d, aw)
    if d >= top_out - DRAW_THRESHOLD:
        pred = "D"
    elif hw >= aw:
        pred = "H"
    else:
        pred = "A"

    flat = [((h, a), grid[h, a] * 100) for h in range(MAX_GOALS + 1) for a in range(MAX_GOALS + 1)]
    flat.sort(key=lambda x: -x[1])

    return dict(lam_h=lam_h, lam_a=lam_a, hw=hw, d=d, aw=aw,
                top_score=top_score, top_pct=top_pct, pred=pred,
                top5=flat[:5], grid=grid)


def market_pred(oh, od, oa):
    """Fair probabilities from decimal odds, plus the same draw-threshold rule."""
    rh, rd, ra = 1 / oh, 1 / od, 1 / oa
    m = rh + rd + ra
    fh, fd, fa = rh / m * 100, rd / m * 100, ra / m * 100
    top = max(fh, fd, fa)
    if fd >= top - DRAW_THRESHOLD:
        pred = "D"
    elif fh >= fa:
        pred = "H"
    else:
        pred = "A"
    return pred, fh, fd, fa


def outcome_of(h, a):
    return "H" if h > a else ("A" if h < a else "D")


def fit_before(date_cutoff=None, exclude_dates=None):
    """Fit the model on all rows, optionally excluding some 2026-27 dates."""
    m = load_matches(MASTER_CSV)
    if exclude_dates:
        m = m[~((m["season"] == SEASON) & (m["date"].isin(exclude_dates)))]
    return DixonColes().fit(m.copy())


# ── HTML helpers ──────────────────────────────────────────────────────────
def cell_color(p, mp):
    if mp == 0:
        return "rgba(10,20,60,0.1)"
    t = (p / mp) ** 0.55
    return f"rgba({int(10 + t * -10)},{int(20 + t * 190)},{int(60 + t * 130)},{0.12 + t * 0.88:.2f})"


def text_color(p, mp):
    if mp == 0:
        return "#94a3b8"
    return "#ffffff" if (p / mp) ** 0.55 > 0.35 else "#94a3b8"


def label(o):
    return {"H": "Home Win", "D": "Draw", "A": "Away Win"}.get(o, "—")


def ocol(o):
    return {"H": "#00d4aa", "D": "#94a3b8", "A": "#f59e0b"}.get(o, "#64748b")


def heatmap_html(grid, top_score, actual=None):
    mp = grid.max()
    th, ta = map(int, top_score.split("-"))
    ah, aa = actual if actual else (-1, -1)
    hdr = '<td class="corner">H\\A</td>' + "".join(f'<th class="col-lbl">{a}</th>' for a in range(MAX_GOALS + 1))
    rows = ""
    for h in range(MAX_GOALS + 1):
        cells = f'<td class="row-lbl">{h}</td>'
        for a in range(MAX_GOALS + 1):
            p = grid[h, a]
            bg, tc = cell_color(p, mp), text_color(p, mp)
            is_top = (h == th and a == ta)
            is_act = (h == ah and a == aa)
            style = ""
            if is_act:
                style = "box-shadow:0 0 0 2.5px #f59e0b;z-index:3;position:relative;"
            elif is_top:
                style = "box-shadow:0 0 0 2px rgba(0,212,170,0.7);z-index:2;position:relative;"
            mark = "★" if is_top else ("●" if is_act else "")
            cells += (f'<td style="background:{bg};color:{tc};{style}" title="{h}-{a}: {p*100:.2f}%">'
                      f'<span class="sc">{h}-{a}</span><span class="pc">{p*100:.1f}%{mark}</span></td>')
        rows += f"<tr>{cells}</tr>\n"
    return f'<table class="heatmap"><tr>{hdr}</tr>{rows}</table>'


def top5_html(top5, top_score, actual=None):
    th, ta = map(int, top_score.split("-"))
    out = ""
    for (h, a), pct in top5:
        it = (h == th and a == ta)
        ia = actual is not None and (h, a) == actual
        bold = "font-weight:700;" if (it or ia) else ""
        color = "#f59e0b" if ia else ("#00d4aa" if it else "#94a3b8")
        suffix = " ●" if ia else (" ★" if it else "")
        out += (f'<div class="s5row"><span class="s5label" style="{bold}color:{color}">{h}-{a}</span>'
                f'<div class="s5bw"><div class="s5b" style="width:{int(pct * 3.5)}px"></div></div>'
                f'<span class="s5pct" style="{bold}">{pct:.1f}%{suffix}</span></div>')
    return out


CSS = """
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
body{background:#070d1a;color:#e2e8f0;font-family:'Segoe UI',system-ui,sans-serif;padding:0 0 60px}
.ph{background:linear-gradient(135deg,#0f1e3c,#0d2847);border-bottom:3px solid #00897b;padding:28px 24px 22px;text-align:center}
.badge{display:inline-block;font-size:11px;font-weight:700;letter-spacing:2px;color:#00d4aa;text-transform:uppercase;border:1px solid rgba(0,212,170,0.3);border-radius:20px;padding:4px 14px;margin-bottom:10px}
.pt{font-size:clamp(20px,4vw,32px);font-weight:800;color:#f8fafc}
.ps2{margin-top:5px;font-size:12px;color:#64748b}
.ss{display:flex;justify-content:center;gap:28px;margin-top:18px;flex-wrap:wrap}
.si{text-align:center}.sn{font-size:24px;font-weight:800;font-family:monospace}.sl{font-size:10px;color:#64748b;letter-spacing:1px;text-transform:uppercase}
.ct{max-width:1100px;margin:0 auto;padding:0 16px}
.dh{margin:28px 0 14px;font-size:12px;font-weight:700;letter-spacing:2px;text-transform:uppercase;color:#475569;border-left:3px solid #00897b;padding-left:10px}
.mc{background:rgba(255,255,255,0.03);border:1px solid;border-radius:16px;margin-bottom:20px;overflow:hidden}
.mh{background:linear-gradient(90deg,#0f1e3c,#0d2847);padding:12px 18px;border-bottom:1px solid rgba(255,255,255,0.07);display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}
.md{font-size:10px;color:#475569;letter-spacing:1px;text-transform:uppercase}
.mt{font-size:17px;font-weight:800;color:#f1f5f9;margin:3px 0 2px}
.vs{color:#334155;font-weight:400;margin:0 7px}
.xl{font-size:11px;color:#64748b;font-family:monospace}.xl b{color:#00d4aa}
.ptag{font-size:9px;font-weight:700;background:rgba(245,158,11,0.15);color:#f59e0b;border:1px solid rgba(245,158,11,0.3);border-radius:4px;padding:1px 5px;vertical-align:middle}
.rb{border:1px solid;border-radius:10px;padding:10px 14px;text-align:center;min-width:130px}
.rbi{font-size:20px;font-weight:800;line-height:1}.rbs{font-size:11px;font-weight:700;letter-spacing:1px;text-transform:uppercase;margin-top:2px}
.rbt{font-size:11px;color:#94a3b8;margin-top:4px}.rbt b{color:#e2e8f0}
.cb{display:flex;flex-wrap:wrap}
.lp{flex:0 0 270px;padding:14px 16px 14px 18px;border-right:1px solid rgba(255,255,255,0.06);display:flex;flex-direction:column;gap:12px}
.pl{font-size:10px;color:#64748b;letter-spacing:1px;text-transform:uppercase;margin-bottom:2px}
.oi{display:flex;align-items:center;gap:6px;margin-bottom:5px}
.ol{font-size:10px;color:#94a3b8;width:88px;flex-shrink:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ot{flex:1;background:rgba(255,255,255,0.07);border-radius:3px;height:5px;overflow:hidden}
.of{height:100%;border-radius:3px}
.op{font-size:11px;font-weight:700;font-family:monospace;width:40px;text-align:right;flex-shrink:0}
.ov{font-size:10px;color:#475569;width:36px;text-align:right;font-family:monospace;flex-shrink:0}
.pb{background:rgba(0,212,170,0.05);border:1px solid rgba(0,212,170,0.15);border-radius:10px;padding:10px}
.po{font-size:13px;font-weight:700;margin:2px 0 8px}
.ps{font-size:26px;font-weight:800;font-family:monospace;color:#00d4aa;line-height:1}
.pp{font-size:10px;color:#64748b;margin-top:2px}
.s5row{display:flex;align-items:center;gap:5px;margin-bottom:4px}
.s5label{font-family:monospace;font-size:10px;width:26px;flex-shrink:0}
.s5bw{flex:1;height:5px;background:rgba(255,255,255,0.06);border-radius:2px;overflow:hidden}
.s5b{height:100%;background:linear-gradient(90deg,#00897b,#00d4aa);border-radius:2px}
.s5pct{font-size:10px;color:#64748b;width:38px;text-align:right;flex-shrink:0}
.rp{flex:1;min-width:0;padding:14px 18px;overflow-x:auto}
.ht{font-size:10px;color:#475569;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:4px}
.hw{display:flex;gap:6px;align-items:flex-start}
.hy{writing-mode:vertical-rl;text-orientation:mixed;transform:rotate(180deg);font-size:10px;color:#334155;align-self:center;white-space:nowrap}
table.heatmap{border-collapse:separate;border-spacing:3px;table-layout:fixed}
table.heatmap td,table.heatmap th{width:56px;height:44px;border-radius:6px;text-align:center;vertical-align:middle}
.corner,.col-lbl,.row-lbl{background:transparent!important;color:#334155!important;font-size:10px;font-weight:600;font-family:monospace}
.corner{color:#1e293b!important;font-size:9px}
.sc{display:block;font-size:10px;font-weight:700;font-family:monospace;line-height:1.3}
.pc{display:block;font-size:9px;line-height:1.2;opacity:0.9}
.sum{max-width:1000px;margin:24px auto 0;padding:0 16px}
.st{font-size:11px;font-weight:700;letter-spacing:2px;text-transform:uppercase;color:#475569;margin-bottom:10px;border-left:3px solid #00897b;padding-left:10px}
table.sum-tbl{width:100%;border-collapse:collapse;font-size:12px}
table.sum-tbl th{background:#0f1e3c;color:#94a3b8;font-weight:600;padding:8px 10px;text-align:left;font-size:11px}
table.sum-tbl td{padding:7px 10px;border-bottom:1px solid rgba(255,255,255,0.05);color:#cbd5e1}
table.sum-tbl tr:nth-child(even) td{background:rgba(255,255,255,0.02)}
.ft{text-align:center;font-size:10px;color:#1e293b;margin-top:40px;font-family:monospace}
@media(max-width:700px){.lp{flex:0 0 100%;border-right:none;border-bottom:1px solid rgba(255,255,255,0.06)}}
"""


def page(title, header_html, body_html, footer):
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>{CSS}</style></head><body>{header_html}{body_html}
<div class="ft">{footer}</div></body></html>"""


def card_predict(home, away, date_label, gw, p, mkt=None):
    tag = lambda t: ' <span class="ptag">NEW</span>' if t in PROMOTED else ""
    mkt_block = ""
    if mkt:
        mp, fh, fd, fa, oh, od, oa = mkt
        mkt_block = f"""<div class="pl" style="margin-top:6px">Betting market</div>
        <div class="oi"><div class="ol">{home}</div><div class="ot"><div class="of" style="width:{min(fh,100):.1f}%;background:#00d4aa"></div></div><div class="op" style="color:#00d4aa">{fh:.1f}%</div><div class="ov">({oh})</div></div>
        <div class="oi"><div class="ol">Draw</div><div class="ot"><div class="of" style="width:{min(fd,100):.1f}%;background:#64748b"></div></div><div class="op" style="color:#94a3b8">{fd:.1f}%</div><div class="ov">({od})</div></div>
        <div class="oi"><div class="ol">{away}</div><div class="ot"><div class="of" style="width:{min(fa,100):.1f}%;background:#f59e0b"></div></div><div class="op" style="color:#f59e0b">{fa:.1f}%</div><div class="ov">({oa})</div></div>
        <div style="font-size:10px;color:#64748b">Market pick: <b style="color:{ocol(mp)}">{label(mp)}</b></div>"""
    outcome_name = {"H": f"{home} Win", "A": f"{away} Win", "D": "Draw"}[p["pred"]]
    return f"""<div class="mc" style="border-color:rgba(0,212,170,0.25)">
<div class="mh"><div><div class="md">{date_label} · GW{gw}</div>
<div class="mt">{home}{tag(home)} <span class="vs">vs</span> {away}{tag(away)}</div>
<div class="xl">Expected goals: <b>{p['lam_h']:.2f}</b> — <b>{p['lam_a']:.2f}</b></div></div></div>
<div class="cb"><div class="lp">
<div class="pl">Model</div>
<div class="oi"><div class="ol">{home}</div><div class="ot"><div class="of" style="width:{min(p['hw'],100):.1f}%;background:#00d4aa"></div></div><div class="op" style="color:#00d4aa">{p['hw']:.1f}%</div></div>
<div class="oi"><div class="ol">Draw</div><div class="ot"><div class="of" style="width:{min(p['d'],100):.1f}%;background:#64748b"></div></div><div class="op" style="color:#94a3b8">{p['d']:.1f}%</div></div>
<div class="oi"><div class="ol">{away}</div><div class="ot"><div class="of" style="width:{min(p['aw'],100):.1f}%;background:#f59e0b"></div></div><div class="op" style="color:#f59e0b">{p['aw']:.1f}%</div></div>
{mkt_block}
<div class="pb"><div class="pl">Predicted result</div><div class="po" style="color:{ocol(p['pred'])}">► {outcome_name}</div>
<div class="pl">Most probable score</div><div class="ps">{p['top_score']}</div><div class="pp">{p['top_pct']:.1f}% of simulations</div></div>
<div class="pl">Top 5 scorelines</div>{top5_html(p['top5'], p['top_score'])}
</div><div class="rp"><div class="ht">Scoreline probability heatmap</div>
<div class="hw"><div class="hy">← Home goals</div>{heatmap_html(p['grid'], p['top_score'])}</div>
<div style="font-size:10px;color:#334155;margin-top:4px;text-align:center">Columns = away goals →</div>
</div></div></div>"""


def card_review(r, p):
    ah, aa = map(int, r["actual_score"].split("-"))
    ok = r["model_correct"]
    col, bg = ("#00d4aa", "#052e1a") if ok else ("#ef4444", "#2d0a0a")
    mk = r.get("mkt_correct")
    mkt_block = ""
    if r.get("odds_home"):
        mp, fh, fd, fa = market_pred(r["odds_home"], r["odds_draw"], r["odds_away"])
        mc = "#00d4aa" if mk else ("#ef4444" if mk is False else "#64748b")
        mkt_block = (f'<div style="font-size:10px;color:#64748b">Market pick: '
                     f'<b style="color:{mc}">{label(mp)}</b> '
                     f'({"✓" if mk else "✗" if mk is False else "—"})</div>')
    return f"""<div class="mc" style="border-color:{col}">
<div class="mh"><div><div class="md">{r['date']} · GW{r['gw']}</div>
<div class="mt">{r['home']} <span class="vs">vs</span> {r['away']}</div>
<div class="xl">Model xG: <b>{p['lam_h']:.2f}</b> — <b>{p['lam_a']:.2f}</b></div></div>
<div class="rb" style="background:{bg};border-color:{col}">
<div class="rbi" style="color:{col}">{'✓' if ok else '✗'}</div>
<div class="rbs" style="color:{col}">{'Correct' if ok else 'Incorrect'}</div>
<div class="rbt">Actual: <b>{r['actual_score']}</b></div>
<div class="rbt">Predicted: <b>{label(r['model_pred'])}</b></div></div></div>
<div class="cb"><div class="lp">
<div class="pl">Model</div>
<div class="oi"><div class="ol">{r['home']}</div><div class="ot"><div class="of" style="width:{min(p['hw'],100):.1f}%;background:#00d4aa"></div></div><div class="op" style="color:#00d4aa">{p['hw']:.1f}%</div></div>
<div class="oi"><div class="ol">Draw</div><div class="ot"><div class="of" style="width:{min(p['d'],100):.1f}%;background:#64748b"></div></div><div class="op" style="color:#94a3b8">{p['d']:.1f}%</div></div>
<div class="oi"><div class="ol">{r['away']}</div><div class="ot"><div class="of" style="width:{min(p['aw'],100):.1f}%;background:#f59e0b"></div></div><div class="op" style="color:#f59e0b">{p['aw']:.1f}%</div></div>
{mkt_block}
<div class="pb"><div class="pl">Predicted score</div><div class="ps" style="color:#00d4aa">{p['top_score']}</div>
<div class="pl" style="margin-top:6px">Actual score</div><div class="ps" style="color:#f59e0b">{r['actual_score']}</div>
<div class="pp">{'★ Exact match' if r['exact_correct'] else 'Not an exact match'}</div></div>
<div class="pl">Top 5 scorelines <span style="color:#475569">★ predicted ● actual</span></div>
{top5_html(p['top5'], p['top_score'], actual=(ah, aa))}
</div><div class="rp"><div class="ht">Scoreline probability heatmap</div>
<div style="font-size:10px;color:#334155;margin-bottom:4px">Teal outline = predicted · Orange outline = actual</div>
<div class="hw"><div class="hy">← Home goals</div>{heatmap_html(p['grid'], p['top_score'], actual=(ah, aa))}</div>
</div></div></div>"""


def tracker_html(records):
    n = len(records)
    gws = sorted(set(r["gw"] for r in records))
    m_ok = sum(r["model_correct"] for r in records)
    k_ok = sum(1 for r in records if r.get("mkt_correct") is True)
    k_n = sum(1 for r in records if r.get("mkt_correct") is not None)
    e_ok = sum(r["exact_correct"] for r in records)
    rows_gw = ""
    for gw in gws:
        g = [r for r in records if r["gw"] == gw]
        gm = sum(r["model_correct"] for r in g)
        gk = sum(1 for r in g if r.get("mkt_correct") is True)
        ge = sum(r["exact_correct"] for r in g)
        rows_gw += (f'<tr><td>GW{gw}</td><td>{len(g)}</td><td style="color:#00d4aa">{gm}/{len(g)}</td>'
                    f'<td style="color:#f59e0b">{gk}/{len(g)}</td><td style="color:#a78bfa">{ge}/{len(g)}</td></tr>')
    rows_log = ""
    for r in records:
        mi = "✓" if r["model_correct"] else "✗"
        ki = ("✓" if r.get("mkt_correct") else ("✗" if r.get("mkt_correct") is False else "—"))
        rows_log += (f'<tr><td>GW{r["gw"]}</td><td>{r["home"]} vs {r["away"]}</td>'
                     f'<td>{label(r["model_pred"])}</td><td>{r["actual_score"]}</td>'
                     f'<td style="color:{"#00d4aa" if r["model_correct"] else "#ef4444"}">{mi}</td>'
                     f'<td>{ki}</td><td>{"★" if r["exact_correct"] else ""}</td></tr>')
    header = f"""<div class="ph"><div class="badge">Thai League 1 · {SEASON}</div>
<div class="pt">Prediction Accuracy Tracker</div>
<div class="ps2">{n} matches · {len(gws)} gameweeks · updated {datetime.now():%d %b %Y}</div>
<div class="ss">
<div class="si"><div class="sn" style="color:#00d4aa">{m_ok}/{n}</div><div class="sl">Model {m_ok/n*100:.0f}%</div></div>
<div class="si"><div class="sn" style="color:#f59e0b">{k_ok}/{k_n}</div><div class="sl">Market {k_ok/max(k_n,1)*100:.0f}%</div></div>
<div class="si"><div class="sn" style="color:#a78bfa">{e_ok}/{n}</div><div class="sl">Exact scores {e_ok/n*100:.0f}%</div></div>
</div></div>"""
    body = f"""<div class="sum"><div class="st">By gameweek</div>
<table class="sum-tbl"><tr><th>GW</th><th>Matches</th><th>Model</th><th>Market</th><th>Exact</th></tr>{rows_gw}</table></div>
<div class="sum" style="margin-top:28px"><div class="st">Match log</div>
<table class="sum-tbl"><tr><th>GW</th><th>Match</th><th>Model pick</th><th>Actual</th><th>Model</th><th>Market</th><th>Exact</th></tr>{rows_log}</table></div>"""
    return page(f"Tracker — {SEASON}", header, body, f"Thai League 1 {SEASON} · Dixon-Coles")


def rebuild_tracker():
    with open(TRACKER_JSON) as f:
        records = json.load(f)["records"]
    with open("tracker.html", "w", encoding="utf-8") as f:
        f.write(tracker_html(records))
    print(f"tracker.html rebuilt ({len(records)} matches)")


# ── Mode 1: predict ───────────────────────────────────────────────────────
def cmd_predict(gw, fixtures_path):
    fx = pd.read_csv(fixtures_path)
    fx = fx.dropna(subset=["home", "away", "date"]).reset_index(drop=True)
    dates = sorted(set(str(d).strip() for d in fx["date"]))
    print(f"Fitting model on all data available before GW{gw} ({len(fx)} fixtures)...")
    model = fit_before()  # all rows in master CSV are already played; no excluding needed for future fixtures

    cards = []
    summary_rows = ""
    for _, f in fx.iterrows():
        h, a, d = norm(f["home"]), norm(f["away"]), str(f["date"]).strip()
        p = simulate(model, h, a)
        cards.append((d, card_predict(h, a, d, gw, p)))
        summary_rows += (f"<tr><td>{h} vs {a}</td><td>{d}</td><td>{label(p['pred'])}</td>"
                         f"<td>{p['hw']:.1f} / {p['d']:.1f} / {p['aw']:.1f}</td>"
                         f"<td>{p['top_score']}</td></tr>")
        print(f"  {h} vs {a}: {label(p['pred'])}  {p['hw']:.1f}/{p['d']:.1f}/{p['aw']:.1f}  → {p['top_score']}")

    body = ""
    for d in dates:
        body += f'<div class="dh">{d}</div>'
        body += "".join(c for dd, c in cards if dd == d)
    summary = f"""<div class="sum"><div class="st">Summary</div>
<table class="sum-tbl"><tr><th>Match</th><th>Date</th><th>Predicted</th><th>H / D / A %</th><th>Most probable</th></tr>{summary_rows}</table></div>"""
    header = f"""<div class="ph"><div class="badge">Thai League 1 · {SEASON}</div>
<div class="pt">Gameweek {gw} Match Predictions</div>
<div class="ps2">10,000 simulations · Dixon-Coles with time-decay and xG · draw threshold 12.5pp</div></div>"""
    out = f"predictions_gw{gw}.html"
    with open(out, "w", encoding="utf-8") as f:
        f.write(page(f"GW{gw} Predictions", header, f'<div class="ct">{summary}{body}</div>',
                     f"GW{gw} predictions · generated {datetime.now():%d %b %Y}"))
    print(f"\nWrote {out}")


# ── Mode 2: results ───────────────────────────────────────────────────────
def cmd_results(gw, results_path):
    rs = pd.read_csv(results_path)
    rs = rs.dropna(subset=["home", "away", "home_score", "away_score"]).reset_index(drop=True)
    rs["home_n"] = rs["home"].map(norm)
    rs["away_n"] = rs["away"].map(norm)
    # Guard: skip matches already in the tracker (per match, not per gameweek),
    # so a gameweek can be recorded in parts as matches are played.
    with open(TRACKER_JSON) as f:
        tracker = json.load(f)
    done = {(r["date"], r["home"], r["away"]) for r in tracker["records"]}
    keys = list(zip(rs["date"].astype(str).str.strip(), rs["home_n"], rs["away_n"]))
    is_new = [k not in done for k in keys]
    skipped = len(rs) - sum(is_new)
    if skipped:
        print(f"Skipping {skipped} match(es) already recorded in {TRACKER_JSON}")
    rs = rs[is_new].reset_index(drop=True)
    if rs.empty:
        sys.exit("Nothing new to record: every match in this file is already in the tracker.")
    dates = [str(d).strip() for d in rs["date"]]

    # 1) Model as it stood BEFORE this gameweek (the honest prediction)
    print(f"Refitting model without GW{gw} dates to reproduce the pre-match predictions...")
    master = load_matches(MASTER_CSV)
    pre = master[~((master["season"] == SEASON) & (master["date"].isin(dates)))].copy()
    model = DixonColes().fit(pre)

    # 2) Append the results to the master CSV
    new_rows = []
    for _, r in rs.iterrows():
        new_rows.append({
            "date": str(r["date"]).strip(), "home_team": r["home_n"], "away_team": r["away_n"],
            "home_goals": int(r["home_score"]), "away_goals": int(r["away_score"]),
            "home_xg": round(float(r["home_xg"]), 2) if pd.notna(r.get("home_xg")) else None,
            "away_xg": round(float(r["away_xg"]), 2) if pd.notna(r.get("away_xg")) else None,
            "season": SEASON,
        })
    master_raw = pd.read_csv(MASTER_CSV)
    pd.concat([master_raw, pd.DataFrame(new_rows)], ignore_index=True).to_csv(MASTER_CSV, index=False)
    print(f"Appended {len(new_rows)} matches to {MASTER_CSV}")

    # 3) Score predictions and write review + tracker entries
    cards, rec, summary_rows = [], [], ""
    for i, r in rs.iterrows():
        h, a = r["home_n"], r["away_n"]
        hs, as_ = int(r["home_score"]), int(r["away_score"])
        p = simulate(model, h, a)
        actual_out = outcome_of(hs, as_)
        correct = p["pred"] == actual_out
        exact = p["top_score"] == f"{hs}-{as_}"

        odds_ok = pd.notna(r.get("odds_home")) and pd.notna(r.get("odds_draw")) and pd.notna(r.get("odds_away"))
        mkt_pred, mkt_correct = None, None
        odds = {"odds_home": None, "odds_draw": None, "odds_away": None, "odds_source": "N/A"}
        if odds_ok:
            oh, od, oa = float(r["odds_home"]), float(r["odds_draw"]), float(r["odds_away"])
            mkt_pred, _, _, _ = market_pred(oh, od, oa)
            mkt_correct = mkt_pred == actual_out
            odds = {"odds_home": oh, "odds_draw": od, "odds_away": oa, "odds_source": "manual"}

        rec_row = {
            "gw": gw, "date": str(r["date"]).strip(), "home": h, "away": a,
            "actual_score": f"{hs}-{as_}", "actual_outcome": actual_out,
            "model_pred": p["pred"], "model_correct": bool(correct),
            "model_hw": round(p["hw"], 1), "model_d": round(p["d"], 1), "model_aw": round(p["aw"], 1),
            "top_score": p["top_score"], "top_pct": round(p["top_pct"], 1),
            "exact_correct": bool(exact),
            "mkt_pred": mkt_pred if mkt_pred else "N/A", "mkt_correct": mkt_correct,
            **odds, "notes": "",
        }
        rec.append(rec_row)
        cards.append(card_review({**rec_row, "gw": gw}, p))
        mk_txt = "—" if mkt_correct is None else ("✓" if mkt_correct else "✗")
        summary_rows += (f"<tr><td>{h} vs {a}</td><td>{label(p['pred'])}</td>"
                         f"<td>{label(actual_out)}</td><td>{p['top_score']}</td>"
                         f"<td>{hs}-{as_}{' ★' if exact else ''}</td>"
                         f"<td style='color:{'#00d4aa' if correct else '#ef4444'}'>{'✓' if correct else '✗'}</td>"
                         f"<td>{mk_txt}</td></tr>")
        print(f"  {'✓' if correct else '✗'} {h} vs {a}: pred={p['pred']} actual={actual_out} "
              f"[{hs}-{as_}]  top={p['top_score']}{' ★' if exact else ''}")

    tracker["records"].extend(rec)
    with open(TRACKER_JSON, "w") as f:
        json.dump(tracker, f, indent=2)

    m_ok = sum(r["model_correct"] for r in rec)
    k_ok = sum(1 for r in rec if r["mkt_correct"] is True)
    k_n = sum(1 for r in rec if r["mkt_correct"] is not None)
    e_ok = sum(r["exact_correct"] for r in rec)
    header = f"""<div class="ph"><div class="badge">Thai League 1 · {SEASON}</div>
<div class="pt">Gameweek {gw} — Prediction Review</div>
<div class="ps2">Pre-match predictions vs actual results</div>
<div class="ss">
<div class="si"><div class="sn" style="color:#00d4aa">{m_ok}/{len(rec)}</div><div class="sl">Model correct</div></div>
<div class="si"><div class="sn" style="color:#f59e0b">{k_ok}/{k_n}</div><div class="sl">Market correct</div></div>
<div class="si"><div class="sn" style="color:#a78bfa">{e_ok}/{len(rec)}</div><div class="sl">Exact scores</div></div>
</div></div>"""
    summary = f"""<div class="sum"><div class="st">Quick summary</div>
<table class="sum-tbl"><tr><th>Match</th><th>Model</th><th>Actual</th><th>Model score</th><th>Actual score</th><th>Model</th><th>Market</th></tr>{summary_rows}</table></div>"""
    out = f"review_gw{gw}_{min(dates)}_to_{max(dates)}.html"
    with open(out, "w", encoding="utf-8") as f:
        f.write(page(f"GW{gw} Review", header, f'<div class="ct">{summary}<div style="height:24px"></div>{"".join(cards)}</div>',
                     f"GW{gw} review · generated {datetime.now():%d %b %Y}"))
    print(f"\nWrote {out}")
    rebuild_tracker()


# ── Entry point ───────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="TPL gameweek pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("predict", help="predict a gameweek from a fixtures CSV")
    p1.add_argument("--gw", type=int, required=True)
    p1.add_argument("--fixtures", required=True)
    p2 = sub.add_parser("results", help="record results and score the predictions")
    p2.add_argument("--gw", type=int, required=True)
    p2.add_argument("--results", required=True)
    sub.add_parser("tracker", help="rebuild tracker.html only")
    args = ap.parse_args()

    if args.cmd == "predict":
        cmd_predict(args.gw, args.fixtures)
    elif args.cmd == "results":
        cmd_results(args.gw, args.results)
    elif args.cmd == "tracker":
        rebuild_tracker()


if __name__ == "__main__":
    main()
