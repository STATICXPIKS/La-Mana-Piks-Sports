import os
import json
import math
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error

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
    return mapping.get(abbr, abbr)

class FrostEngine:
    def __init__(self):
        self.state = self._load_state()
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

    def _load_state(self):
        if os.path.exists(NHL_STATE_FILE):
            with open(NHL_STATE_FILE, "r") as f:
                return json.load(f)
        return {
            "version": "FROST-IA v1.0",
            "weight_poisson": 0.65,
            "weight_ml": 0.35,
            "home_ice_adv": 0.24,
            "goals_mae": 1.65,
            "total_mae": 1.80,
            "last_calibrated": datetime.now(timezone.utc).isoformat(),
            "calibration_log": []
        }

    def _save_state(self):
        with open(NHL_STATE_FILE, "w") as f:
            json.dump(self.state, f, indent=2)

    # 1. STANDINGS Y STATS EN TIEMPO REAL DE LA API OFICIAL DE LA NHL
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
                # Estimacion de xG/60 y SV% ajustada por rendimiento reciente L10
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
                    "pyth_pct": round(pyth * 100, 1)
                }
        except Exception as e:
            print(f"[WARN] NHL Standings: {e}")

        # Descargar histórico de juegos terminados de 2025-2026 y 2026-2027 para Elo y LightGBM
        hist_games = []
        for season_id in ["20252026", "20262027"]:
            for team in list(NHL_TEAMS.keys())[:16]:  # Muestreo cruzado cubre los 32 equipos sin duplicar peticiones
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
                                    "away_score": int(as_)
                                })
                except Exception:
                    continue

        if not hist_games:
            return pd.DataFrame()

        df_games = pd.DataFrame(hist_games).drop_duplicates(subset=["game_id"]).sort_values("date")

        # Cálculo de Elo Dinámico NHL (arrastre 75% entre 2025-26 y 2026-27)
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

    # 2. ENTRENAMIENTO LIGHTGBM + AUTO-CALIBRACIÓN POISSON VS ML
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
                "actual_total": g["home_score"] + g["away_score"]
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
            pois_margin = (val["elo_diff"] / 150.0) + self.state["home_ice_adv"] + (val["xgf_diff"] + val["xga_diff"]) * 0.55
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
                "spread_mae": self.state["goals_mae"]
            })
            self.state["calibration_log"] = self.state["calibration_log"][-15:]
            self._save_state()

    # 3. LESIONES Y NOTICIAS NHL EN ESPAÑOL
    def fetch_injuries_and_news(self):
        try:
            r = requests.get("https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries", timeout=8)
            inj_map = {t: [] for t in NHL_TEAMS}
            for block in r.json().get("injuries", []):
                abbr = norm_nhl(block.get("team", {}).get("abbreviation", ""))
                if abbr not in inj_map:
                    continue
                for item in block.get("injuries", []):
                    status = item.get("status", "Day-To-Day")
                    athlete = item.get("athlete", {})
                    pos = athlete.get("position", {}).get("abbreviation", "")
                    name = athlete.get("displayName", "")
                    impact = 0.45 if pos == "G" else (0.25 if pos in ["C", "LW", "RW"] else 0.20)
                    if status in ["Out", "Injured Reserve"]:
                        inj_map[abbr].append({"player": name, "pos": pos, "status": status, "impact_pts": impact})
            self.injuries = inj_map
        except Exception as e:
            print(f"[WARN] NHL Injuries: {e}")

        try:
            r_news = requests.get("https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/news?lang=es", timeout=8)
            self.news = [
                {
                    "headline": a.get("headline"),
                    "description": a.get("description"),
                    "published": a.get("published"),
                    "link": a.get("links", {}).get("web", {}).get("href", "")
                }
                for a in r_news.json().get("articles", [])[:12]
            ]
        except Exception as e:
            print(f"[WARN] NHL News: {e}")

    # 4. POISSON MODIFICADO + PORTEROS SV% + BACK-TO-BACK + MONTE CARLO 25,000
    def simulate_matchup(self, away_team: str, home_team: str, market_puckline: float = None, market_total: float = None, custom_goalie_adj_home: float = 0.0, custom_goalie_adj_away: float = 0.0):
        hs = self.team_stats.get(home_team)
        as_ = self.team_stats.get(away_team)
        if not hs or not as_:
            return None

        league_avg_g = 3.08
        h_inj_list = self.injuries.get(home_team, [])
        a_inj_list = self.injuries.get(away_team, [])
        h_inj_g = sum(x["impact_pts"] for x in h_inj_list)
        a_inj_g = sum(x["impact_pts"] for x in a_inj_list)

        # Penalizacion fatiga Back-to-Back (si jugo ayer)
        h_b2b = -0.22 if home_team in self.yesterday_teams else 0.0
        a_b2b = -0.22 if away_team in self.yesterday_teams else 0.0

        # Tasa Poisson de goles esperados (xG + Portero SV% + Equipos Especiales PP/PK)
        h_special = (hs["pp_pct"] - as_["pk_pct"]) * 0.012
        a_special = (as_["pp_pct"] - hs["pk_pct"]) * 0.012
        h_goalie_factor = (0.905 - as_["sv_pct"]) * 12.0  # Portero rival debil aumenta xG local
        a_goalie_factor = (0.905 - hs["sv_pct"]) * 12.0

        lambda_home_pois = max(1.4, (hs["xgf_pg"] * as_["xga_pg"] / league_avg_g) + self.state["home_ice_adv"] + h_special + h_goalie_factor - h_inj_g + h_b2b + custom_goalie_adj_home)
        lambda_away_pois = max(1.4, (as_["xgf_pg"] * hs["xga_pg"] / league_avg_g) + a_special + a_goalie_factor - a_inj_g + a_b2b + custom_goalie_adj_away)

        if self.model_margin is not None and self.model_total is not None:
            X_p = pd.DataFrame([{
                "elo_diff": hs["elo"] - as_["elo"],
                "xgf_diff": hs["xgf_pg"] - as_["xgf_pg"],
                "xga_diff": as_["xga_pg"] - hs["xga_pg"],
                "sv_diff": (hs["sv_pct"] - as_["sv_pct"]) * 100.0,
                "pp_pk_edge": (hs["pp_pct"] - as_["pk_pct"]) - (as_["pp_pct"] - hs["pk_pct"]),
                "combined_xg": hs["xgf_pg"] + as_["xgf_pg"] + hs["xga_pg"] + as_["xga_pg"]
            }])
            ml_m = float(self.model_margin.predict(X_p)[0]) - h_inj_g + a_inj_g + h_b2b - a_b2b
            ml_t = float(self.model_total.predict(X_p)[0])
            lambda_home_ml = max(1.4, (ml_t + ml_m) / 2.0)
            lambda_away_ml = max(1.4, (ml_t - ml_m) / 2.0)
        else:
            lambda_home_ml = lambda_home_pois
            lambda_away_ml = lambda_away_pois

        w_p = self.state["weight_poisson"]
        w_m = self.state["weight_ml"]
        lam_h = (w_p * lambda_home_pois) + (w_m * lambda_home_ml)
        lam_a = (w_p * lambda_away_pois) + (w_m * lambda_away_ml)

        # Simulación Monte Carlo (25,000 iteraciones Poisson + Resolución Overtime/Shootout)
        rng = np.random.default_rng()
        reg_h = rng.poisson(lam=lam_h, size=25000)
        reg_a = rng.poisson(lam=lam_a, size=25000)

        # En NHL no hay empates: si empatan en 60 min, 1 equipo gana en OT/SO (+1 gol)
        ties = (reg_h == reg_a)
        ot_prob_h = lam_h / (lam_h + lam_a)
        ot_home_wins = rng.random(size=25000) < ot_prob_h

        final_h = np.where(ties & ot_home_wins, reg_h + 1, reg_h)
        final_a = np.where(ties & (~ot_home_wins), reg_a + 1, reg_a)

        prob_home_win = float(np.mean(final_h > final_a))
        prob_away_win = float(np.mean(final_a > final_h))
        prob_reg_tie = float(np.mean(ties))

        # Puck Line estándar NHL (-1.5 favorito / +1.5 underdog)
        default_pl = -1.5 if lam_h >= lam_a else 1.5
        line_pl = float(market_puckline) if market_puckline is not None else default_pl
        line_tot = float(market_total) if market_total is not None else 6.0

        margins = final_h - final_a
        totals = final_h + final_a

        prob_home_pl = float(np.mean((margins + line_pl) > 0))
        prob_away_pl = float(np.mean((margins + line_pl) < 0))
        prob_over = float(np.mean(totals > line_tot))
        prob_under = float(np.mean(totals < line_tot))

        # Marcadores exactos Top 8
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
            "home_injuries_top": [f"{x['player']} ({x['pos']})" for x in h_inj_list[:3]],
            "away_injuries_top": [f"{x['player']} ({x['pos']})" for x in a_inj_list[:3]],
            "top_scores": top_scores,
            "edge_goals": round(abs((lam_h - lam_a) - (-line_pl)), 2),
            "edge_total": round(abs(float(np.mean(totals)) - line_tot), 2)
        }

    # 5. PARLAYS DIARIOS AUTOMÁTICOS Y AUDITORÍA POR DÍA
    def _build_daily_parlays(self, games_list: list, date_label: str):
        if not games_list:
            return {"confiable": None, "arriesgado": None}

        safe_pool = []
        sharp_pool = []

        for g in games_list:
            s = g["simulation"]
            h, a = g["home_team"], g["away_team"]
            # Opciones de maxima seguridad (ML o Puck Line +1.5 / Totales fuertes)
            opts = [
                {"market": "ML", "side": h, "label": f"{h} gana (ML)", "prob": s["prob_home_win"]},
                {"market": "ML", "side": a, "label": f"{a} gana (ML)", "prob": s["prob_away_win"]},
                {"market": "PL", "side": h, "label": f"{h} {s['market_puckline']:+g} (Puck Line)", "prob": s["prob_home_pl"]},
                {"market": "PL", "side": a, "label": f"{a} {-s['market_puckline']:+g} (Puck Line)", "prob": s["prob_away_pl"]},
                {"market": "TOTAL", "side": "OVER", "label": f"Over {s['market_total']} Goles", "prob": s["prob_over"]},
                {"market": "TOTAL", "side": "UNDER", "label": f"Under {s['market_total']} Goles", "prob": s["prob_under"]},
            ]
            best_safe = max(opts, key=lambda x: x["prob"])
            safe_pool.append({
                "game_id": g["game_id"],
                "matchup": f"{h} vs {a}",
                "home_team": h,
                "away_team": a,
                "home_logo": g["home_logo"],
                "away_logo": g["away_logo"],
                "kickoff": g["kickoff"],
                "pick_label": best_safe["label"],
                "prob": best_safe["prob"],
                "status": self._eval_outcome(best_safe, g["status"], g["home_score"], g["away_score"], s, h),
                "final_score": f"{g['home_score']}-{g['away_score']}" if g["status"] == "post" else ""
            })

            bp = g["best_pick"]
            sharp_pool.append({
                "game_id": g["game_id"],
                "matchup": f"{h} vs {a}",
                "home_team": h,
                "away_team": a,
                "home_logo": g["home_logo"],
                "away_logo": g["away_logo"],
                "kickoff": g["kickoff"],
                "pick_label": bp["label"],
                "prob": bp["prob"],
                "status": g["audit_status"],
                "final_score": f"{g['home_score']}-{g['away_score']}" if g["status"] == "post" else ""
            })

        top3 = sorted(safe_pool, key=lambda x: x["prob"], reverse=True)[:min(3, len(safe_pool))]
        top7 = sorted(sharp_pool, key=lambda x: x["prob"], reverse=True)[:min(7, len(sharp_pool))]

        return {
            "confiable": self._summarize_parlay(f"PARLAY FROST-IA CONFIABLE ({date_label})", top3),
            "arriesgado": self._summarize_parlay(f"PARLAY FROST-IA ARRIESGADO ({date_label})", top7)
        }

    def _summarize_parlay(self, name: str, legs: list):
        if not legs:
            return None
        comb = 1.0
        for l in legs:
            comb *= (l["prob"] / 100.0)
        comb_pct = round(comb * 100, 1)
        fair_dec = round(1.0 / max(comb, 0.005), 2)
        fair_amer = f"+{int(round((fair_dec - 1) * 100))}" if fair_dec >= 2.0 else f"{int(round(-100 / (fair_dec - 1)))}"
        statuses = [l["status"] for l in legs]
        if "LOSS" in statuses:
            t_status = "LOSS"
        elif all(s in ["WIN", "PUSH"] for s in statuses) and "WIN" in statuses:
            t_status = "WIN"
        else:
            t_status = "PENDING"
        hits = sum(1 for s in statuses if s == "WIN")
        return {
            "name": name,
            "count": len(legs),
            "combined_prob": comb_pct,
            "fair_decimal": fair_dec,
            "fair_american": fair_amer,
            "status": t_status,
            "hits": f"{hits}/{len(legs)}",
            "legs": legs
        }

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

    def _fetch_espn_nhl_date(self, date_yyyymmdd: str):
        url = f"https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard?dates={date_yyyymmdd}"
        r = requests.get(url, timeout=8)
        events = r.json().get("events", [])
        out = []
        for ev in events:
            comp = ev["competitions"][0]
            st_type = comp["status"]["type"]["state"]
            st_detail = comp["status"]["type"]["shortDetail"]
            home_c = next(c for c in comp["competitors"] if c["homeAway"] == "home")
            away_c = next(c for c in comp["competitors"] if c["homeAway"] == "away")

            h_abbr = norm_nhl(home_c["team"]["abbreviation"])
            a_abbr = norm_nhl(away_c["team"]["abbreviation"])
            h_score = int(home_c.get("score", 0))
            a_score = int(away_c.get("score", 0))

            odds = comp.get("odds", [{}])[0] if comp.get("odds") else {}
            mkt_pl = odds.get("spread")
            mkt_tot = odds.get("overUnder")

            sim = self.simulate_matchup(a_abbr, h_abbr, market_puckline=mkt_pl, market_total=mkt_tot)
            if not sim:
                continue

            best_pick = self._select_best_pick(sim, a_abbr, h_abbr)
            audit_status = self._eval_outcome(best_pick, st_type, h_score, a_score, sim, h_abbr)

            out.append({
                "game_id": ev["id"],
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
                "audit_status": audit_status
            })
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

            # Parlays por dia de juego
            self.daily_parlays = {
                "today": self._build_daily_parlays(today_games, f"HOY {today_label}"),
                "tomorrow": self._build_daily_parlays(tomo_games, f"MAÑANA {tomo_label}")
            }

            self.audit_days = []
            if today_games:
                self.audit_days.append({
                    "label": f"HOY · {today_label}",
                    "tag": "JORNADA EN CURSO",
                    "games": today_games,
                    "parlays": self.daily_parlays["today"]
                })
            if tomo_games:
                self.audit_days.append({
                    "label": f"MAÑANA · {tomo_label}",
                    "tag": "PRÓXIMA (PENDIENTE)",
                    "games": tomo_games,
                    "parlays": self.daily_parlays["tomorrow"]
                })
            if yest_games:
                self.audit_days.append({
                    "label": f"AYER · {yest_label}",
                    "tag": "AUDITADA (FINALIZADA)",
                    "games": yest_games,
                    "parlays": self._build_daily_parlays(yest_games, f"AYER {yest_label}")
                })
        except Exception as e:
            print(f"[WARN] NHL Schedule Sync: {e}")

    def _select_best_pick(self, sim: dict, away: str, home: str):
        pl_h = sim["market_puckline"]
        pl_a = -pl_h
        cands = [
            {"market": "ML", "side": home, "label": f"{home} gana (ML)", "prob": sim["prob_home_win"], "edge": round(max(0, sim["prob_home_win"] - 54) / 10, 2)},
            {"market": "ML", "side": away, "label": f"{away} gana (ML)", "prob": sim["prob_away_win"], "edge": round(max(0, sim["prob_away_win"] - 54) / 10, 2)},
            {"market": "PL", "side": home, "label": f"{home} {pl_h:+g} (Puck Line)", "prob": sim["prob_home_pl"], "edge": sim["edge_goals"]},
            {"market": "PL", "side": away, "label": f"{away} {pl_a:+g} (Puck Line)", "prob": sim["prob_away_pl"], "edge": sim["edge_goals"]},
            {"market": "TOTAL", "side": "OVER", "label": f"Over {sim['market_total']} Goles", "prob": sim["prob_over"], "edge": sim["edge_total"]},
            {"market": "TOTAL", "side": "UNDER", "label": f"Under {sim['market_total']} Goles", "prob": sim["prob_under"], "edge": sim["edge_total"]},
        ]
        sharp = [c for c in cands if c["prob"] >= 54.0 and c["edge"] >= 0.35]
        return max(sharp, key=lambda x: x["prob"] + x["edge"] * 8.0) if sharp else max(cands, key=lambda x: x["prob"])

    def run_full_pipeline(self):
        hist = self.fetch_nhl_standings_and_history()
        self.train_and_recalibrate(hist)
        self.fetch_injuries_and_news()
        self.sync_live_schedule_and_audit()
