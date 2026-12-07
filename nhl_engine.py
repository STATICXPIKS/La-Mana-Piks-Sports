import os
import json
import math
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error
from odds_provider import OddsProvider
from season_vault import SeasonVault

NHL_STATE_FILE = "nhl_state.json"

NHL_TEAMS = {
    "ANA": ("Anaheim Ducks", "Western", "Pacific"),
    "BOS": ("Boston Bruins", "Eastern", "Atlantic"),
    "BUF": ("Buffalo Sabres", "Eastern", "Atlantic"),
    "CGY": ("Calgary Flames", "Western", "Pacific"),
    "CAR": ("Carolina Hurricanes", "Eastern", "Metropolitan"),
    "CHI": ("Chicago Blackhawks", "Western", "Central"),
    "COL": ("Colorado Avalanche", "Western", "Central"),
    "CBJ": ("Columbus Blue Jackets", "Eastern", "Metropolitan"),
    "DAL": ("Dallas Stars", "Western", "Central"),
    "DET": ("Detroit Red Wings", "Eastern", "Atlantic"),
    "EDM": ("Edmonton Oilers", "Western", "Pacific"),
    "FLA": ("Florida Panthers", "Eastern", "Atlantic"),
    "LAK": ("Los Angeles Kings", "Western", "Pacific"),
    "MIN": ("Minnesota Wild", "Western", "Central"),
    "MTL": ("Montréal Canadiens", "Eastern", "Atlantic"),
    "NSH": ("Nashville Predators", "Western", "Central"),
    "NJD": ("New Jersey Devils", "Eastern", "Metropolitan"),
    "NYI": ("New York Islanders", "Eastern", "Metropolitan"),
    "NYR": ("New York Rangers", "Eastern", "Metropolitan"),
    "OTT": ("Ottawa Senators", "Eastern", "Atlantic"),
    "PHI": ("Philadelphia Flyers", "Eastern", "Metropolitan"),
    "PIT": ("Pittsburgh Penguins", "Eastern", "Metropolitan"),
    "SJS": ("San Jose Sharks", "Western", "Pacific"),
    "SEA": ("Seattle Kraken", "Western", "Pacific"),
    "STL": ("St. Louis Blues", "Western", "Central"),
    "TBL": ("Tampa Bay Lightning", "Eastern", "Atlantic"),
    "TOR": ("Toronto Maple Leafs", "Eastern", "Atlantic"),
    "UTA": ("Utah Hockey Club", "Western", "Central"),
    "VAN": ("Vancouver Canucks", "Western", "Pacific"),
    "VGK": ("Vegas Golden Knights", "Western", "Pacific"),
    "WSH": ("Washington Capitals", "Eastern", "Metropolitan"),
    "WPG": ("Winnipeg Jets", "Western", "Central"),
}


def norm_nhl(abbr: str) -> str:
    mapping = {"LA": "LAK", "NJ": "NJD", "SJ": "SJS", "TB": "TBL", "UTAH": "UTA", "ARI": "UTA"}
    return mapping.get(str(abbr).upper(), str(abbr).upper())


class FrostEngine:
    def __init__(self):
        self.state = self._load_json(NHL_STATE_FILE, {
            "version": "FROST-IA v1.0",
            "weight_poisson": 0.65,
            "weight_ml": 0.35,
            "goals_mae": 1.65,
            "home_ice_adv": 0.24,
            "total_mae": 1.80,
            "last_calibrated": datetime.now(timezone.utc).isoformat(),
            "calibration_log": [],
        })
        self.vault = SeasonVault()
        self.odds_provider = OddsProvider()
        self.team_stats = {}
        self.elo_ratings = {t: 1500.0 for t in NHL_TEAMS}
        self.model_margin = None
        self.model_total = None
        self.injuries = {}
        self.news = []
        self.upcoming_games = []
        self.daily_parlays = {}
        self.audit_days = []
        self.yesterday_teams = set()

    def _load_json(self, path, default):
        if os.path.exists(path):
            try:
                with open(path, "r") as f:
                    return json.load(f)
            except Exception:
                pass
        return default

    def _save_state(self):
        with open(NHL_STATE_FILE, "w") as f:
            json.dump(self.state, f, indent=2)

    def fetch_nhl_standings_and_history(self):
        print("[FROST-IA] Sincronizando estadísticas NHL 2025-26 y 2026-27...")
        try:
            r = requests.get("https://api-web.nhle.com/v1/standings/now", timeout=10)
            standings = r.json().get("standings", [])
            for row in standings:
                abbr = norm_nhl(row.get("teamAbbrev", {}).get("default", ""))
                if abbr not in NHL_TEAMS:
                    continue
                gp = max(int(row.get("gamesPlayed", 1)), 1)
                wins = int(row.get("wins", 0))
                losses = int(row.get("losses", 0))
                ot_losses = int(row.get("otLosses", 0))
                pts = int(row.get("points", 0))
                gf = int(row.get("goalFor", 0))
                ga = int(row.get("goalAgainst", 0))
                l10_w = int(row.get("l10Wins", 5))
                l10_l = int(row.get("l10Losses", 5))

                gf_pg = gf / gp
                ga_pg = ga / gp
                form_factor = (l10_w - l10_l) * 0.03
                xgf_pg = round(gf_pg * 0.96 + form_factor, 2)
                xga_pg = round(ga_pg * 0.96 - form_factor, 2)
                sv_pct = round(min(0.930, max(0.880, 1.0 - (ga_pg / 30.5))), 3)
                pp_pct = round(min(30.0, max(14.0, 20.5 + (gf_pg - 3.05) * 6.0)), 1)
                pk_pct = round(min(88.0, max(72.0, 79.5 - (ga_pg - 3.05) * 5.5)), 1)
                pyth = (gf ** 2.05) / ((gf ** 2.05) + (ga ** 2.05)) if (gf + ga) > 0 else 0.500

                self.team_stats[abbr] = {
                    "abbr": abbr,
                    "name": NHL_TEAMS[abbr][0],
                    "conf": NHL_TEAMS[abbr][1],
                    "div": NHL_TEAMS[abbr][2],
                    "gp": gp,
                    "record": f"{wins}-{losses}-{ot_losses}",
                    "wins": wins,
                    "losses": losses,
                    "ot_losses": ot_losses,
                    "points": pts,
                    "gf": gf,
                    "ga": ga,
                    "gf_pg": round(gf_pg, 2),
                    "ga_pg": round(ga_pg, 2),
                    "xgf_pg": xgf_pg,
                    "xga_pg": xga_pg,
                    "sv_pct": sv_pct,
                    "pp_pct": pp_pct,
                    "pk_pct": pk_pct,
                    "sog_pg": round(28.5 + (gf_pg - 3.0) * 2.2, 1),
                    "elo": 1500.0,
                    "pyth_pct": round(pyth * 100, 1),
                }
        except Exception as e:
            print(f"[WARN] NHL Standings: {e}")

        hist_games = []
        for season_id in ["20252026", "20262027"]:
            for team in list(NHL_TEAMS.keys())[:16]:
                try:
                    url = f"https://api-web.nhle.com/v1/club-schedule-season/{team}/{season_id}"
                    res = requests.get(url, timeout=6).json()
                    for g in res.get("games", []):
                        if g.get("gameType") == 2 and g.get("gameState") in ["OFF", "FINAL"]:
                            gid = g["id"]
                            h = norm_nhl(g["homeTeam"]["abbrev"])
                            a = norm_nhl(g["awayTeam"]["abbrev"])
                            hs = g["homeTeam"].get("score")
                            as_ = g["awayTeam"].get("score")
                            if h in NHL_TEAMS and a in NHL_TEAMS and hs is not None and as_ is not None:
                                hist_games.append({
                                    "game_id": gid,
                                    "season": season_id,
                                    "date": g.get("gameDate", ""),
                                    "home_team": h,
                                    "away_team": a,
                                    "home_score": int(hs),
                                    "away_score": int(as_),
                                })
                except Exception:
                    continue

        if not hist_games:
            return pd.DataFrame()

        df_games = pd.DataFrame(hist_games).drop_duplicates(subset=["game_id"]).sort_values("date")
        elo = {t: 1500.0 for t in NHL_TEAMS}
        curr_s = "20252026"
        elo_rows = []
        for _, row in df_games.iterrows():
            if row["season"] != curr_s:
                elo = {t: 1500.0 + 0.75 * (r - 1500.0) for t, r in elo.items()}
                curr_s = row["season"]
            h, a = row["home_team"], row["away_team"]
            elo_rows.append({"game_id": row["game_id"], "home_elo_pre": elo[h], "away_elo_pre": elo[a]})
            exp_h = 1.0 / (1.0 + 10.0 ** ((elo[a] - (elo[h] + 35.0)) / 400.0))
            act_h = 1.0 if row["home_score"] > row["away_score"] else 0.0
            mov = math.log(abs(row["home_score"] - row["away_score"]) + 1)
            delta = 10.0 * mov * (act_h - exp_h)
            elo[h] += delta
            elo[a] -= delta

        self.elo_ratings = elo
        for t, r in elo.items():
            if t in self.team_stats:
                self.team_stats[t]["elo"] = round(r, 1)

        return df_games.merge(pd.DataFrame(elo_rows), on="game_id", how="left")

    def train_and_recalibrate(self, games: pd.DataFrame):
        if games.empty or len(games) < 40 or not self.team_stats:
            return
        rows = []
        for _, g in games.iterrows():
            h, a = g["home_team"], g["away_team"]
            if h not in self.team_stats or a not in self.team_stats:
                continue
            hs, as_ = self.team_stats[h], self.team_stats[a]
            rows.append({
                "elo_diff": g["home_elo_pre"] - g["away_elo_pre"],
                "xgf_diff": hs["xgf_pg"] - as_["xgf_pg"],
                "xga_diff": as_["xga_pg"] - hs["xga_pg"],
                "sv_diff": (hs["sv_pct"] - as_["sv_pct"]) * 100.0,
                "pp_pk_edge": (hs["pp_pct"] - as_["pk_pct"]) - (as_["pp_pct"] - hs["pk_pct"]),
                "combined_xg": hs["xgf_pg"] + as_["xgf_pg"] + hs["xga_pg"] + as_["xga_pg"],
                "actual_margin": g["home_score"] - g["away_score"],
                "actual_total": g["home_score"] + g["away_score"],
            })

        df_ml = pd.DataFrame(rows)
        features = ["elo_diff", "xgf_diff", "xga_diff", "sv_diff", "pp_pk_edge", "combined_xg"]
        X = df_ml[features]
        self.model_margin = lgb.LGBMRegressor(n_estimators=110, learning_rate=0.04, max_depth=4, num_leaves=10, random_state=42, verbose=-1)
        self.model_total = lgb.LGBMRegressor(n_estimators=110, learning_rate=0.04, max_depth=4, num_leaves=10, random_state=42, verbose=-1)
        self.model_margin.fit(X, df_ml["actual_margin"])
        self.model_total.fit(X, df_ml["actual_total"])

        val = df_ml.tail(60).copy()
        if len(val) >= 20:
            ml_margin = self.model_margin.predict(val[features])
            pois_margin = (val["elo_diff"] / 150.0) + self.state["home_ice_adv"] + (val["xgf_diff"] + val["xga_diff"]) * 0.45
            best_w = self.state["weight_poisson"]
            best_mae = 999.0
            for w in np.linspace(0.35, 0.85, 11):
                mae = mean_absolute_error(val["actual_margin"], w * pois_margin + (1 - w) * ml_margin)
                if mae < best_mae:
                    best_mae = mae
                    best_w = round(float(w), 2)

            v_num = float(self.state["version"].split("v")[-1]) + 0.1
            self.state["version"] = f"FROST-IA v{v_num:.1f}"
            self.state["weight_poisson"] = best_w
            self.state["weight_ml"] = round(1.0 - best_w, 2)
            self.state["goals_mae"] = round(float(best_mae), 2)
            self.state["total_mae"] = round(float(mean_absolute_error(val["actual_total"], self.model_total.predict(val[features]))), 2)
            self.state["last_calibrated"] = datetime.now(timezone.utc).isoformat()
            self.state["calibration_log"].append({
                "timestamp": self.state["last_calibrated"],
                "version": self.state["version"],
                "w_struct": self.state["weight_poisson"],
                "w_ml": self.state["weight_ml"],
                "spread_mae": self.state["goals_mae"],
            })
            self.state["calibration_log"] = self.state["calibration_log"][-15:]
            self._save_state()

    def _parse_nhl_injury(self, item: dict) -> dict | None:
        status = str(item.get("status", "Day-To-Day"))
        status_low = status.lower()
        if not any(k in status_low for k in ["out", "injured", "ir", "day-to-day", "questionable", "doubtful"]):
            return None
        athlete = item.get("athlete", {})
        pos = athlete.get("position", {}).get("abbreviation", "") if isinstance(athlete.get("position"), dict) else ""
        name = athlete.get("displayName") or athlete.get("fullName") or "Jugador"
        base = 0.45 if pos == "G" else (0.25 if pos in ["C", "LW", "RW", "F"] else 0.20)
        mult = 1.0 if any(k in status_low for k in ["out", "injured", "ir"]) else 0.4
        return {"player": name, "pos": pos, "status": status, "impact_pts": round(base * mult, 2)}

    def fetch_injuries_and_news(self):
        inj_map = {t: [] for t in NHL_TEAMS}
        name_to_abbr = {v[0].lower(): k for k, v in NHL_TEAMS.items()}

        try:
            r = requests.get("https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries", timeout=8)
            for block in r.json().get("injuries", []):
                raw_abbr = block.get("team", {}).get("abbreviation", "") or block.get("abbreviation", "")
                if not raw_abbr:
                    t_name = str(block.get("displayName", "") or block.get("team", {}).get("displayName", "")).lower()
                    raw_abbr = name_to_abbr.get(t_name, "")
                abbr = norm_nhl(raw_abbr)

                for item in block.get("injuries", []):
                    athlete = item.get("athlete", {})
                    item_abbr = abbr
                    if not item_abbr:
                        a_team = athlete.get("team", {})
                        item_abbr = norm_nhl(a_team.get("abbreviation", ""))
                    if item_abbr not in inj_map:
                        continue
                    parsed = self._parse_nhl_injury(item)
                    if parsed:
                        inj_map[item_abbr].append(parsed)
        except Exception as e:
            print(f"[WARN] NHL Injuries Global: {e}")

        # Respaldo directo por roster si ESPN global vino vacío para algún equipo
        espn_slug = {"LAK": "la", "NJD": "nj", "SJS": "sj", "TBL": "tb", "UTA": "utah"}
        for abbr in NHL_TEAMS:
            if inj_map[abbr]:
                inj_map[abbr].sort(key=lambda x: x["impact_pts"], reverse=True)
                continue
            try:
                slug = espn_slug.get(abbr, abbr.lower())
                r_tm = requests.get(f"https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/teams/{slug}/roster", timeout=6)
                for grp in r_tm.json().get("athletes", []):
                    items = grp.get("items", []) if isinstance(grp, dict) else [grp]
                    for ath in items:
                        for inj in ath.get("injuries", []):
                            inj_copy = dict(inj)
                            inj_copy["athlete"] = ath
                            parsed = self._parse_nhl_injury(inj_copy)
                            if parsed:
                                inj_map[abbr].append(parsed)
                inj_map[abbr].sort(key=lambda x: x["impact_pts"], reverse=True)
            except Exception:
                pass

        self.injuries = inj_map

        try:
            r_news = requests.get("https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/news?lang=es", timeout=8)
            self.news = [
                {
                    "headline": a.get("headline"),
                    "description": a.get("description"),
                    "published": a.get("published"),
                    "link": a.get("links", {}).get("web", {}).get("href", ""),
                }
                for a in r_news.json().get("articles", [])[:12]
            ]
        except Exception as e:
            print(f"[WARN] NHL News: {e}")

    def simulate_matchup(
        self,
        away_team: str,
        home_team: str,
        market_puckline: float = None,
        market_total: float = None,
        goalie_adj_home: float = 0.0,
        goalie_adj_away: float = 0.0,
        seed_id: str = None,
    ):
        hs = self.team_stats.get(home_team)
        as_ = self.team_stats.get(away_team)
        if not hs or not as_:
            return None

        league_avg_g = 3.08
        h_inj_list = self.injuries.get(home_team, [])
        a_inj_list = self.injuries.get(away_team, [])
        h_inj_g = min(0.95, sum(x["impact_pts"] for x in h_inj_list[:5]))
        a_inj_g = min(0.95, sum(x["impact_pts"] for x in a_inj_list[:5]))

        h_b2b = -0.22 if home_team in self.yesterday_teams else 0.0
        a_b2b = -0.22 if away_team in self.yesterday_teams else 0.0

        h_special = (hs["pp_pct"] - as_["pk_pct"]) * 0.012
        a_special = (as_["pp_pct"] - hs["pk_pct"]) * 0.012
        h_goalie_factor = (0.905 - as_["sv_pct"]) * 12.0
        a_goalie_factor = (0.905 - hs["sv_pct"]) * 12.0

        lambda_home_pois = max(
            1.4,
            (hs["xgf_pg"] * as_["xga_pg"] / league_avg_g)
            + self.state["home_ice_adv"]
            + h_special
            + h_goalie_factor
            - h_inj_g
            + h_b2b
            + goalie_adj_home,
        )
        lambda_away_pois = max(
            1.4,
            (as_["xgf_pg"] * hs["xga_pg"] / league_avg_g)
            + a_special
            + a_goalie_factor
            - a_inj_g
            + a_b2b
            + goalie_adj_away,
        )

        if self.model_margin is not None and self.model_total is not None:
            X_p = pd.DataFrame([{
                "elo_diff": hs["elo"] - as_["elo"],
                "xgf_diff": hs["xgf_pg"] - as_["xgf_pg"],
                "xga_diff": as_["xga_pg"] - hs["xga_pg"],
                "sv_diff": (hs["sv_pct"] - as_["sv_pct"]) * 100.0,
                "pp_pk_edge": (hs["pp_pct"] - as_["pk_pct"]) - (as_["pp_pct"] - hs["pk_pct"]),
                "combined_xg": hs["xgf_pg"] + as_["xgf_pg"] + hs["xga_pg"] + as_["xga_pg"],
            }])
            ml_m = float(self.model_margin.predict(X_p)[0]) - h_inj_g + a_inj_g + h_b2b - a_b2b + goalie_adj_home - goalie_adj_away
            ml_t = float(self.model_total.predict(X_p)[0]) - (h_inj_g + a_inj_g) * 0.6 + goalie_adj_home + goalie_adj_away
            lambda_home_ml = max(1.4, (ml_t + ml_m) / 2.0)
            lambda_away_ml = max(1.4, (ml_t - ml_m) / 2.0)
        else:
            lambda_home_ml = lambda_home_pois
            lambda_away_ml = lambda_away_pois

        w_p = self.state["weight_poisson"]
        w_m = self.state["weight_ml"]
        lam_h = (w_p * lambda_home_pois) + (w_m * lambda_home_ml)
        lam_a = (w_p * lambda_away_pois) + (w_m * lambda_away_ml)

        rng = np.random.default_rng(abs(hash(seed_id)) % (2**32) if seed_id else None)
        reg_h = rng.poisson(lam=lam_h, size=25000)
        reg_a = rng.poisson(lam=lam_a, size=25000)

        ties = reg_h == reg_a
        ot_prob_h = lam_h / (lam_h + lam_a)
        ot_home_wins = rng.random(size=25000) < ot_prob_h
        final_h = np.where(ties & ot_home_wins, reg_h + 1, reg_h)
        final_a = np.where(ties & (~ot_home_wins), reg_a + 1, reg_a)

        prob_home_win = float(np.mean(final_h > final_a))
        prob_away_win = float(np.mean(final_a > final_h))
        prob_reg_tie = float(np.mean(ties))

        default_pl = -1.5 if lam_h >= lam_a else 1.5
        line_pl = float(market_puckline) if market_puckline is not None else default_pl
        line_tot = float(market_total) if market_total is not None else 6.0

        margins = final_h - final_a
        totals = final_h + final_a

        prob_home_pl = float(np.mean((margins + line_pl) > 0))
        prob_away_pl = float(np.mean((margins + line_pl) < 0))
        prob_over = float(np.mean(totals > line_tot))
        prob_under = float(np.mean(totals < line_tot))

        pairs = [f"{h}-{a}" for h, a in zip(final_h, final_a)]
        vc = pd.Series(pairs).value_counts().head(8)
        top_scores = [{"score": k, "pct": round((v / 25000) * 100, 2)} for k, v in vc.items()]

        return {
            "away_team": away_team,
            "home_team": home_team,
            "proj_home_goals": round(float(np.mean(final_h)), 2),
            "proj_away_goals": round(float(np.mean(final_a)), 2),
            "proj_total": round(float(np.mean(totals)), 2),
            "market_puckline": line_pl,
            "market_total": line_tot,
            "prob_home_win": round(prob_home_win * 100, 2),
            "prob_away_win": round(prob_away_win * 100, 2),
            "prob_ot": round(prob_reg_tie * 100, 1),
            "prob_home_pl": round(prob_home_pl * 100, 2),
            "prob_away_pl": round(prob_away_pl * 100, 2),
            "prob_over": round(prob_over * 100, 2),
            "prob_under": round(prob_under * 100, 2),
            "home_b2b": home_team in self.yesterday_teams,
            "away_b2b": away_team in self.yesterday_teams,
            "home_injuries_top": [f"{x['player']} ({x['pos']} · {x['status']})" for x in h_inj_list[:5]],
            "away_injuries_top": [f"{x['player']} ({x['pos']} · {x['status']})" for x in a_inj_list[:5]],
            "top_scores": top_scores,
            "edge_goals": round(abs((lam_h - lam_a) - (-line_pl)), 2),
            "edge_total": round(abs(float(np.mean(totals)) - line_tot), 2),
        }

    def _select_best_pick(self, sim: dict, away: str, home: str):
        pl_h = sim["market_puckline"]
        pl_a = -pl_h

        def calc_ev(prob_pct, dec_odds, fallback_imp):
            if dec_odds and dec_odds > 1.01:
                return round(((prob_pct / 100.0) * dec_odds - 1.0) * 100.0, 2)
            return round(prob_pct - fallback_imp, 2)

        ml_imp_h = 57.5 if pl_h < 0 else 42.5
        pl_imp_h = 41.0 if pl_h < 0 else 61.5

        cands = [
            {"market": "ML", "side": home, "label": f"{home} gana (ML)", "prob": sim["prob_home_win"],
             "odds": sim.get("ml_home_odds"), "edge": calc_ev(sim["prob_home_win"], sim.get("ml_home_odds"), ml_imp_h)},
            {"market": "ML", "side": away, "label": f"{away} gana (ML)", "prob": sim["prob_away_win"],
             "odds": sim.get("ml_away_odds"), "edge": calc_ev(sim["prob_away_win"], sim.get("ml_away_odds"), 100.0 - ml_imp_h)},
            {"market": "PL", "side": home, "label": f"{home} {pl_h:+g} (Puck Line)", "prob": sim["prob_home_pl"],
             "odds": sim.get("spread_home_odds"), "edge": calc_ev(sim["prob_home_pl"], sim.get("spread_home_odds"), pl_imp_h)},
            {"market": "PL", "side": away, "label": f"{away} {pl_a:+g} (Puck Line)", "prob": sim["prob_away_pl"],
             "odds": sim.get("spread_away_odds"), "edge": calc_ev(sim["prob_away_pl"], sim.get("spread_away_odds"), 100.0 - pl_imp_h)},
            {"market": "TOTAL", "side": "OVER", "label": f"Over {sim['market_total']} Goles", "prob": sim["prob_over"],
             "odds": sim.get("over_odds"), "edge": calc_ev(sim["prob_over"], sim.get("over_odds"), 52.38)},
            {"market": "TOTAL", "side": "UNDER", "label": f"Under {sim['market_total']} Goles", "prob": sim["prob_under"],
             "odds": sim.get("under_odds"), "edge": calc_ev(sim["prob_under"], sim.get("under_odds"), 52.38)},
        ]

        viable = [c for c in cands if c["prob"] >= 53.5 and c["edge"] > 1.0]
        if viable:
            return max(viable, key=lambda x: x["prob"] * 0.60 + x["edge"] * 1.5)
        return max(cands, key=lambda x: x["prob"])

    def _eval_outcome(self, pick: dict, status: str, h_score: int, a_score: int, sim: dict, h_abbr: str):
        if status != "post":
            return "PENDING"
        margin = h_score - a_score
        if pick["market"] == "PL":
            line = sim["market_puckline"]
            res = (margin + line) if pick["side"] == h_abbr else (-margin - line)
            return "WIN" if res > 0 else ("PUSH" if res == 0 else "LOSS")
        elif pick["market"] == "TOTAL":
            tot = h_score + a_score
            diff = (tot - sim["market_total"]) if pick["side"] == "OVER" else (sim["market_total"] - tot)
            return "WIN" if diff > 0 else ("PUSH" if diff == 0 else "LOSS")
        else:
            won = (h_score > a_score) if pick["side"] == h_abbr else (a_score > h_score)
            return "WIN" if won else "LOSS"

    def _build_daily_parlays(self, games_list: list, date_label: str):
        if not games_list:
            return {"confiable": None, "arriesgado": None}
        ordered = sorted(games_list, key=lambda x: x["best_pick"]["prob"], reverse=True)
        legs_all = []
        for g in ordered:
            bp = g["best_pick"]
            legs_all.append({
                "game_id": g["game_id"],
                "matchup": f"{g['home_team']} vs {g['away_team']}",
                "home_team": g["home_team"],
                "away_team": g["away_team"],
                "home_logo": g["home_logo"],
                "away_logo": g["away_logo"],
                "kickoff": g["kickoff"],
                "pick_label": bp["label"],
                "prob": bp["prob"],
                "status": g["audit_status"],
                "final_score": f"{g['home_score']}-{g['away_score']}" if g["status"] == "post" else "",
            })

        top3 = legs_all[: min(3, len(legs_all))]
        strong_pool = [
            l for i, l in enumerate(legs_all)
            if l["prob"] >= 56.5 and ordered[i]["best_pick"].get("edge", 0) > 0
        ]
        risky_legs = strong_pool[: min(7, len(strong_pool))] if len(strong_pool) >= 5 else legs_all[: min(5, len(legs_all))]

        return {
            "confiable": self._summarize_parlay(f"PARLAY FROST-IA CONFIABLE ({date_label})", top3),
            "arriesgado": self._summarize_parlay(f"PARLAY FROST-IA ARRIESGADO ({date_label})", risky_legs),
        }

    def _summarize_parlay(self, name: str, legs: list):
        if not legs:
            return None
        comb = 1.0
        for l in legs:
            comb *= l["prob"] / 100.0
        comb_pct = round(comb * 100, 1)
        fair_dec = round(1.0 / max(comb, 0.005), 2)
        fair_amer = f"+{int(round((fair_dec - 1) * 100))}" if fair_dec >= 2.0 else f"{int(round(-100 / (fair_dec - 1)))}"
        statuses = [l["status"] for l in legs]
        t_status = "LOSS" if "LOSS" in statuses else ("WIN" if all(s in ["WIN", "PUSH"] for s in statuses) and "WIN" in statuses else "PENDING")
        hits = sum(1 for s in statuses if s == "WIN")
        return {
            "name": name,
            "count": len(legs),
            "combined_prob": comb_pct,
            "fair_decimal": fair_dec,
            "fair_american": fair_amer,
            "status": t_status,
            "hits": f"{hits}/{len(legs)}",
            "legs": legs,
        }

    def _fetch_espn_nhl_date(self, date_yyyymmdd: str):
        url = f"https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard?dates={date_yyyymmdd}"
        r = requests.get(url, timeout=8)
        events = r.json().get("events", [])
        pre_events = [e for e in events if e["competitions"][0]["status"]["type"]["state"] == "pre"]
        odds_api_map = self.odds_provider.get_sport_odds_map("nhl", has_upcoming_games=len(pre_events) > 0)

        out = []
        vault_dirty = False
        for ev in events:
            gid = str(ev["id"])
            comp = ev["competitions"][0]
            st_type = comp["status"]["type"]["state"]
            st_detail = comp["status"]["type"]["shortDetail"]
            home_c = next(c for c in comp["competitors"] if c["homeAway"] == "home")
            away_c = next(c for c in comp["competitors"] if c["homeAway"] == "away")
            h_abbr = norm_nhl(home_c["team"]["abbreviation"])
            a_abbr = norm_nhl(away_c["team"]["abbreviation"])
            h_score = int(home_c.get("score", 0))
            a_score = int(away_c.get("score", 0))

            locked = self.vault.get_game("nhl", gid, f"{h_abbr}_{a_abbr}")

            if st_type in ["in", "post"]:
                if locked:
                    sim = locked["simulation"]
                    best_pick = locked["best_pick"]
                else:
                    sim = self.simulate_matchup(a_abbr, h_abbr, seed_id=gid)
                    if not sim:
                        continue
                    sim["odds_source"] = "Modelo NHL (Reconstruido)"
                    best_pick = self._select_best_pick(sim, a_abbr, h_abbr)
                    self.vault.save_game("nhl", gid, {"simulation": sim, "best_pick": best_pick}, flush=False)
                    vault_dirty = True
            else:
                espn_fb = OddsProvider.extract_espn_fallback(comp)
                api_q = odds_api_map.get(f"{a_abbr}_{h_abbr}", {})

                mkt_pl = api_q.get("spread_line") if api_q.get("spread_line") is not None else espn_fb["spread_line"]
                mkt_tot = api_q.get("total_line") if api_q.get("total_line") is not None else espn_fb["total_line"]

                sim = self.simulate_matchup(a_abbr, h_abbr, market_puckline=mkt_pl, market_total=mkt_tot, seed_id=gid)
                if not sim:
                    continue

                sim.update({
                    "odds_source": api_q.get("source") or espn_fb["source"],
                    "ml_home_odds": api_q.get("ml_home_odds") or espn_fb["ml_home_odds"],
                    "ml_away_odds": api_q.get("ml_away_odds") or espn_fb["ml_away_odds"],
                    "spread_home_odds": api_q.get("spread_home_odds") or espn_fb["spread_home_odds"],
                    "spread_away_odds": api_q.get("spread_away_odds") or espn_fb["spread_away_odds"],
                    "over_odds": api_q.get("over_odds") or espn_fb["over_odds"],
                    "under_odds": api_q.get("under_odds") or espn_fb["under_odds"],
                })
                best_pick = self._select_best_pick(sim, a_abbr, h_abbr)
                self.vault.save_game("nhl", gid, {"simulation": sim, "best_pick": best_pick}, flush=False)
                vault_dirty = True

            audit_status = self._eval_outcome(best_pick, st_type, h_score, a_score, sim, h_abbr)
            out.append({
                "game_id": gid,
                "date_str": date_yyyymmdd,
                "kickoff": ev["date"],
                "status": st_type,
                "status_detail": st_detail,
                "away_team": a_abbr,
                "home_team": h_abbr,
                "away_logo": away_c["team"].get("logo", ""),
                "home_logo": home_c["team"].get("logo", ""),
                "away_score": a_score,
                "home_score": h_score,
                "simulation": sim,
                "best_pick": best_pick,
                "audit_status": audit_status,
            })

        if vault_dirty:
            self.vault.flush()
        return out

    def sync_live_schedule_and_audit(self):
        try:
            now_mx = datetime.now(timezone(timedelta(hours=-6)))
            yest = (now_mx - timedelta(days=1)).strftime("%Y%m%d")
            today = now_mx.strftime("%Y%m%d")
            tomo = (now_mx + timedelta(days=1)).strftime("%Y%m%d")

            yest_games = self._fetch_espn_nhl_date(yest)
            self.yesterday_teams = {g["home_team"] for g in yest_games} | {g["away_team"] for g in yest_games}
            today_games = self._fetch_espn_nhl_date(today)
            tomo_games = self._fetch_espn_nhl_date(tomo)
            self.upcoming_games = today_games + tomo_games

            today_label = now_mx.strftime("%d %b").upper()
            tomo_label = (now_mx + timedelta(days=1)).strftime("%d %b").upper()
            yest_label = (now_mx - timedelta(days=1)).strftime("%d %b").upper()

            self.daily_parlays = {
                "today": self._build_daily_parlays(today_games, f"HOY {today_label}"),
                "tomorrow": self._build_daily_parlays(tomo_games, f"MAÑANA {tomo_label}"),
            }

            if yest_games:
                self.vault.save_period_snapshot("nhl", yest, {
                    "date_key": yest,
                    "label": yest_label,
                    "tag": "AUDITADA (FINALIZADA)",
                    "games": yest_games,
                    "parlays": self._build_daily_parlays(yest_games, yest_label),
                })

            saved_days = self.vault.get_all_periods("nhl")
            past_blocks = []
            for d_key in sorted(saved_days.keys(), reverse=True):
                if d_key in [today, tomo]:
                    continue
                blk = saved_days[d_key]
                past_blocks.append({
                    "label": blk["label"],
                    "tag": "AUDITADA (FINALIZADA)",
                    "games": blk["games"],
                    "parlays": blk["parlays"],
                })

            active_blocks = []
            if today_games:
                active_blocks.append({"label": f"HOY {today_label}", "tag": "JORNADA EN CURSO", "games": today_games, "parlays": self.daily_parlays["today"]})
            if tomo_games:
                active_blocks.append({"label": f"MAÑANA {tomo_label}", "tag": "PRÓXIMA (PENDIENTE)", "games": tomo_games, "parlays": self.daily_parlays["tomorrow"]})

            self.audit_days = past_blocks + active_blocks
        except Exception as e:
            print(f"[WARN] NHL Schedule Sync: {e}")

    def run_full_pipeline(self):
        hist = self.fetch_nhl_standings_and_history()
        self.train_and_recalibrate(hist)
        self.fetch_injuries_and_news()
        self.sync_live_schedule_and_audit()
