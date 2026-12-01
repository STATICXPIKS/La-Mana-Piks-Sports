import os
import json
import math
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error

NBA_STATE_FILE = "nba_state.json"

NBA_TEAMS = {
    "ATL": ("Atlanta Hawks", "Eastern", "Southeast"),
    "BOS": ("Boston Celtics", "Eastern", "Atlantic"),
    "BKN": ("Brooklyn Nets", "Eastern", "Atlantic"),
    "CHA": ("Charlotte Hornets", "Eastern", "Southeast"),
    "CHI": ("Chicago Bulls", "Eastern", "Central"),
    "CLE": ("Cleveland Cavaliers", "Eastern", "Central"),
    "DAL": ("Dallas Mavericks", "Western", "Southwest"),
    "DEN": ("Denver Nuggets", "Western", "Northwest"),
    "DET": ("Detroit Pistons", "Eastern", "Central"),
    "GSW": ("Golden State Warriors", "Western", "Pacific"),
    "HOU": ("Houston Rockets", "Western", "Southwest"),
    "IND": ("Indiana Pacers", "Eastern", "Central"),
    "LAC": ("LA Clippers", "Western", "Pacific"),
    "LAL": ("Los Angeles Lakers", "Western", "Pacific"),
    "MEM": ("Memphis Grizzlies", "Western", "Southwest"),
    "MIA": ("Miami Heat", "Eastern", "Southeast"),
    "MIL": ("Milwaukee Bucks", "Eastern", "Central"),
    "MIN": ("Minnesota Timberwolves", "Western", "Northwest"),
    "NOP": ("New Orleans Pelicans", "Western", "Southwest"),
    "NYK": ("New York Knicks", "Eastern", "Atlantic"),
    "OKC": ("Oklahoma City Thunder", "Western", "Northwest"),
    "ORL": ("Orlando Magic", "Eastern", "Southeast"),
    "PHI": ("Philadelphia 76ers", "Eastern", "Atlantic"),
    "PHX": ("Phoenix Suns", "Western", "Pacific"),
    "POR": ("Portland Trail Blazers", "Western", "Northwest"),
    "SAC": ("Sacramento Kings", "Western", "Pacific"),
    "SAS": ("San Antonio Spurs", "Western", "Southwest"),
    "TOR": ("Toronto Raptors", "Eastern", "Atlantic"),
    "UTA": ("Utah Jazz", "Western", "Northwest"),
    "WAS": ("Washington Wizards", "Eastern", "Southeast"),
}

def norm_nba(abbr: str) -> str:
    mapping = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}
    return mapping.get(abbr, abbr)

class DunkEngine:
    def __init__(self):
        self.state = self._load_state()
        self.team_stats = {}
        self.elo_ratings = {t: 1500.0 for t in NBA_TEAMS}
        self.model_spread = None
        self.model_total = None
        self.injuries = {}
        self.news = []
        self.upcoming_games = []
        self.daily_parlays = {}
        self.audit_days = []
        self.yesterday_teams = set()

    def _load_state(self):
        if os.path.exists(NBA_STATE_FILE):
            with open(NBA_STATE_FILE, "r") as f:
                return json.load(f)
        return {
            "version": "DUNK-IA v1.0",
            "weight_efficiency": 0.62,
            "weight_ml": 0.38,
            "home_court_adv": 2.4,
            "std_spread": 11.8,
            "std_total": 14.5,
            "spread_mae": 8.9,
            "total_mae": 11.2,
            "last_calibrated": datetime.now(timezone.utc).isoformat(),
            "calibration_log": []
        }

    def _save_state(self):
        with open(NBA_STATE_FILE, "w") as f:
            json.dump(self.state, f, indent=2)

    # 1. ESTADÍSTICAS REALES DE EFICIENCIA POR POSESIÓN Y HISTÓRICO 2025-26 + 2026-27
    def fetch_nba_data_and_elo(self):
        print("[DUNK-IA] Sincronizando estadísticas NBA 2025-26 y 2026-27 (Pace, ORtg, DRtg, Elo)...")
        hist_games = []

        # Descargar juegos reales de temporadas 2025-26 y 2026-27 desde ESPN Scoreboard por bloques de fecha
        for season_year, start_dt, end_dt in [
            (2026, datetime(2025, 10, 21), datetime(2026, 4, 15)),
            (2027, datetime(2026, 10, 20), datetime.now() - timedelta(days=1))
        ]:
            curr = start_dt
            while curr <= end_dt:
                # Consultamos cada 2 dias en 2025-26 para velocidad y diario en 2026-27
                step = 2 if season_year == 2026 else 1
                d_str = curr.strftime("%Y%m%d")
                try:
                    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d_str}"
                    evs = requests.get(url, timeout=6).json().get("events", [])
                    for ev in evs:
                        comp = ev["competitions"][0]
                        if comp["status"]["type"]["state"] != "post":
                            continue
                        home_c = next(c for c in comp["competitors"] if c["homeAway"] == "home")
                        away_c = next(c for c in comp["competitors"] if c["homeAway"] == "away")
                        h = norm_nba(home_c["team"]["abbreviation"])
                        a = norm_nba(away_c["team"]["abbreviation"])
                        if h in NBA_TEAMS and a in NBA_TEAMS:
                            hist_games.append({
                                "game_id": ev["id"],
                                "season": season_year,
                                "date": ev["date"][:10],
                                "home_team": h,
                                "away_team": a,
                                "home_score": int(home_c.get("score", 0)),
                                "away_score": int(away_c.get("score", 0))
                            })
                except Exception:
                    pass
                curr += timedelta(days=step)

        if not hist_games:
            return pd.DataFrame()

        df_games = pd.DataFrame(hist_games).drop_duplicates(subset=["game_id"]).sort_values("date")

        # Elo Dinámico NBA (arrastre del 75% entre temporada 2025-26 y 2026-27)
        elo = {t: 1500.0 for t in NBA_TEAMS}
        curr_s = 2026
        elo_rows = []
        for _, row in df_games.iterrows():
            if row["season"] != curr_s:
                elo = {t: 1500.0 + 0.75 * (r - 1500.0) for t, r in elo.items()}
                curr_s = row["season"]
            h, a = row["home_team"], row["away_team"]
            elo_rows.append({"game_id": row["game_id"], "home_elo_pre": elo[h], "away_elo_pre": elo[a]})

            hca_elo = self.state["home_court_adv"] * 28.0
            exp_h = 1.0 / (1.0 + 10.0 ** ((elo[a] - (elo[h] + hca_elo)) / 400.0))
            act_h = 1.0 if row["home_score"] > row["away_score"] else 0.0
            margin = abs(row["home_score"] - row["away_score"])
            mov = ((margin + 3.0) ** 0.8) / (7.5 + 0.006 * abs(elo[h] - elo[a]))
            delta = 20.0 * mov * (act_h - exp_h)
            elo[h] += delta
            elo[a] -= delta

        self.elo_ratings = elo

        # Calcular métricas reales por equipo desde la temporada actual 2026-27 (y fallback 2025-26)
        df_curr = df_games[df_games["season"] == 2027]
        if len(df_curr) < 30:
            df_curr = df_games

        # Obtener estadísticas de boxscore reales de ESPN para calcular Pace exacto (FGA + 0.44*FTA - ORB + TOV)
        pace_map = {}
        try:
            st_url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams"
            teams_list = requests.get(st_url, timeout=8).json().get("sports", [{}])[0].get("leagues", [{}])[0].get("teams", [])
            for item in teams_list:
                t_info = item.get("team", {})
                abbr = norm_nba(t_info.get("abbreviation", ""))
                tid = t_info.get("id")
                if abbr not in NBA_TEAMS or not tid:
                    continue
                stat_res = requests.get(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{tid}/statistics", timeout=5).json()
                cats = stat_res.get("results", {}).get("stats", {}).get("categories", [])
                vals = {}
                for c in cats:
                    for s in c.get("stats", []):
                        vals[s.get("name")] = float(s.get("perGameValue", s.get("value", 0)) or 0)
                fga = vals.get("fieldGoalsAttempted", 88.5)
                fta = vals.get("freeThrowsAttempted", 22.0)
                orb = vals.get("offensiveRebounds", 10.5)
                tov = vals.get("turnovers", 13.8)
                poss = fga + 0.44 * fta - orb + tov
                if 88.0 <= poss <= 112.0:
                    pace_map[abbr] = round(poss, 1)
        except Exception as e:
            print(f"[WARN] NBA Boxscore Pace: {e}")

        for team in NBA_TEAMS:
            tg = df_curr[(df_curr["home_team"] == team) | (df_curr["away_team"] == team)].sort_values("date")
            if tg.empty:
                continue
            wins, losses, pf, pa = 0, 0, 0, 0
            recent_margins = []
            for _, r in tg.iterrows():
                is_h = r["home_team"] == team
                s_for = int(r["home_score"] if is_h else r["away_score"])
                s_agt = int(r["away_score"] if is_h else r["home_score"])
                pf += s_for
                pa += s_agt
                recent_margins.append(s_for - s_agt)
                if s_for > s_agt:
                    wins += 1
                else:
                    losses += 1

            gp = max(wins + losses, 1)
            pf_pg = pf / gp
            pa_pg = pa / gp
            # Si ESPN no devolvio boxscore completo, derivamos Pace desde el ritmo combinado de anotacion real
            pace = pace_map.get(team, round(98.5 + ((pf_pg + pa_pg) - 226.0) * 0.22, 1))
            ortg = (pf_pg / pace) * 100.0
            drtg = (pa_pg / pace) * 100.0
            net_rtg = ortg - drtg
            l10_net = float(np.mean(recent_margins[-10:])) if recent_margins else 0.0
            pyth = (pf ** 13.91) / ((pf ** 13.91) + (pa ** 13.91)) if (pf + pa) > 0 else 0.500

            self.team_stats[team] = {
                "abbr": team,
                "name": NBA_TEAMS[team][0],
                "conf": NBA_TEAMS[team][1],
                "div": NBA_TEAMS[team][2],
                "gp": gp,
                "record": f"{wins}-{losses}",
                "wins": wins,
                "losses": losses,
                "pf_pg": round(pf_pg, 1),
                "pa_pg": round(pa_pg, 1),
                "pace": round(pace, 1),
                "ortg": round(ortg, 1),
                "drtg": round(drtg, 1),
                "net_rtg": round(net_rtg, 1),
                "l10_margin": round(l10_net, 1),
                "elo": round(self.elo_ratings[team], 1),
                "pyth_pct": round(pyth * 100, 1)
            }

        return df_games.merge(pd.DataFrame(elo_rows), on="game_id", how="left")

    # 2. ENTRENAMIENTO LIGHTGBM + AUTO-CALIBRACIÓN POISSON/EFICIENCIA VS ML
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
                "net_rtg_diff": hs["net_rtg"] - as_["net_rtg"],
                "ortg_vs_drtg": (hs["ortg"] - as_["drtg"]) - (as_["ortg"] - hs["drtg"]),
                "combined_pace": (hs["pace"] + as_["pace"]) / 2.0,
                "combined_ortg": hs["ortg"] + as_["ortg"],
                "combined_drtg": hs["drtg"] + as_["drtg"],
                "actual_margin": g["home_score"] - g["away_score"],
                "actual_total": g["home_score"] + g["away_score"]
            })

        df_ml = pd.DataFrame(rows)
        features = ["elo_diff", "net_rtg_diff", "ortg_vs_drtg", "combined_pace", "combined_ortg", "combined_drtg"]
        X = df_ml[features]

        self.model_spread = lgb.LGBMRegressor(n_estimators=120, learning_rate=0.04, max_depth=4, num_leaves=12, random_state=42, verbose=-1)
        self.model_total = lgb.LGBMRegressor(n_estimators=120, learning_rate=0.04, max_depth=4, num_leaves=12, random_state=42, verbose=-1)
        self.model_spread.fit(X, df_ml["actual_margin"])
        self.model_total.fit(X, df_ml["actual_total"])

        val = df_ml.tail(80).copy()
        if len(val) >= 25:
            ml_margin = self.model_spread.predict(val[features])
            eff_margin = (val["elo_diff"] / 28.0) + self.state["home_court_adv"] + (val["net_rtg_diff"] * 0.50)

            best_w = self.state["weight_efficiency"]
            best_mae = 999.0
            for w in np.linspace(0.30, 0.85, 12):
                mae = mean_absolute_error(val["actual_margin"], w * eff_margin + (1 - w) * ml_margin)
                if mae < best_mae:
                    best_mae = mae
                    best_w = round(float(w), 2)

            res_spread = val["actual_margin"] - (best_w * eff_margin + (1 - best_w) * ml_margin)
            ml_total = self.model_total.predict(val[features])
            res_total = val["actual_total"] - ml_total

            v_num = float(self.state["version"].split("v")[-1]) + 0.1
            self.state["version"] = f"DUNK-IA v{v_num:.1f}"
            self.state["weight_efficiency"] = best_w
            self.state["weight_ml"] = round(1.0 - best_w, 2)
            self.state["spread_mae"] = round(float(best_mae), 2)
            self.state["total_mae"] = round(float(mean_absolute_error(val["actual_total"], ml_total)), 2)
            self.state["std_spread"] = round(float(np.clip(np.std(res_spread), 10.2, 13.5)), 2)
            self.state["std_total"] = round(float(np.clip(np.std(res_total), 12.5, 16.5)), 2)
            self.state["last_calibrated"] = datetime.now(timezone.utc).isoformat()
            self.state["calibration_log"].append({
                "timestamp": self.state["last_calibrated"],
                "version": self.state["version"],
                "w_struct": self.state["weight_efficiency"],
                "w_ml": self.state["weight_ml"],
                "spread_mae": self.state["spread_mae"]
            })
            self.state["calibration_log"] = self.state["calibration_log"][-15:]
            self._save_state()

    # 3. BAJAS Y NOTICIAS EN ESPAÑOL
    def fetch_injuries_and_news(self):
        try:
            r = requests.get("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries", timeout=8)
            inj_map = {t: [] for t in NBA_TEAMS}
            for block in r.json().get("injuries", []):
                abbr = norm_nba(block.get("team", {}).get("abbreviation", ""))
                if abbr not in inj_map:
                    continue
                for item in block.get("injuries", []):
                    status = item.get("status", "Day-To-Day")
                    athlete = item.get("athlete", {})
                    pos = athlete.get("position", {}).get("abbreviation", "")
                    name = athlete.get("displayName", "")
                    if status in ["Out", "Doubtful", "Questionable"]:
                        mult = 1.0 if status == "Out" else (0.7 if status == "Doubtful" else 0.25)
                        inj_map[abbr].append({"player": name, "pos": pos, "status": status, "impact_pts": round(1.8 * mult, 2)})
            self.injuries = inj_map
        except Exception as e:
            print(f"[WARN] NBA Injuries: {e}")

        try:
            r_news = requests.get("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/news?lang=es", timeout=8)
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
            print(f"[WARN] NBA News: {e}")

    # 4. SIMULACIÓN POSESIÓN POR POSESIÓN + MONTE CARLO (10,000 ITERACIONES)
    def simulate_matchup(self, away_team: str, home_team: str, market_spread: float = None, market_total: float = None, custom_adj_home: float = 0.0, custom_adj_away: float = 0.0, is_nba_cup: bool = False):
        hs = self.team_stats.get(home_team)
        as_ = self.team_stats.get(away_team)
        if not hs or not as_:
            return None

        league_avg_ortg = float(np.mean([x["ortg"] for x in self.team_stats.values()]))
        h_inj_list = self.injuries.get(home_team, [])
        a_inj_list = self.injuries.get(away_team, [])
        h_inj_pts = sum(x["impact_pts"] for x in h_inj_list)
        a_inj_pts = sum(x["impact_pts"] for x in a_inj_list)

        # Penalización real de Back-to-Back (jugar dos noches seguidas)
        h_b2b = -2.1 if home_team in self.yesterday_teams else 0.0
        a_b2b = -2.4 if away_team in self.yesterday_teams else 0.0

        # Factor de intensidad Emirates NBA Cup (diferencial de puntos en juego)
        cup_total_boost = 2.2 if is_nba_cup else 0.0

        # Modelo Rating de Eficiencia Posesión por Posesión
        expected_pace = (hs["pace"] + as_["pace"]) / 2.0
        h_exp_ortg = (hs["ortg"] * as_["drtg"]) / max(league_avg_ortg, 100.0)
        a_exp_ortg = (as_["ortg"] * hs["drtg"]) / max(league_avg_ortg, 100.0)

        h_pts_eff = (h_exp_ortg * expected_pace / 100.0) + (self.state["home_court_adv"] / 2.0) - h_inj_pts + h_b2b + custom_adj_home + (cup_total_boost / 2.0)
        a_pts_eff = (a_exp_ortg * expected_pace / 100.0) - (self.state["home_court_adv"] / 2.0) - a_inj_pts + a_b2b + custom_adj_away + (cup_total_boost / 2.0)

        eff_margin = h_pts_eff - a_pts_eff
        eff_total = h_pts_eff + a_pts_eff

        if self.model_spread is not None and self.model_total is not None:
            X_p = pd.DataFrame([{
                "elo_diff": hs["elo"] - as_["elo"],
                "net_rtg_diff": hs["net_rtg"] - as_["net_rtg"],
                "ortg_vs_drtg": (hs["ortg"] - as_["drtg"]) - (as_["ortg"] - hs["drtg"]),
                "combined_pace": expected_pace,
                "combined_ortg": hs["ortg"] + as_["ortg"],
                "combined_drtg": hs["drtg"] + as_["drtg"]
            }])
            ml_margin = float(self.model_spread.predict(X_p)[0]) - h_inj_pts + a_inj_pts + h_b2b - a_b2b + custom_adj_home - custom_adj_away
            ml_total = float(self.model_total.predict(X_p)[0]) + cup_total_boost - (h_inj_pts + a_inj_pts) * 0.45
        else:
            ml_margin = eff_margin
            ml_total = eff_total

        w_e = self.state["weight_efficiency"]
        w_m = self.state["weight_ml"]
        proj_margin = (w_e * eff_margin) + (w_m * ml_margin)
        proj_total = (w_e * eff_total) + (w_m * ml_total)

        proj_home_pts = round((proj_total + proj_margin) / 2.0, 1)
        proj_away_pts = round((proj_total - proj_margin) / 2.0, 1)

        # Simulación Normal Monte Carlo (10,000 iteraciones)
        rng = np.random.default_rng()
        sim_margins = rng.normal(loc=proj_margin, scale=self.state["std_spread"], size=10000)
        sim_totals = rng.normal(loc=proj_total, scale=self.state["std_total"], size=10000)

        prob_home_win = float(np.mean(sim_margins > 0))
        prob_away_win = float(np.mean(sim_margins < 0))

        est_spread = -round(((hs["elo"] - as_["elo"]) / 28.0 + self.state["home_court_adv"]) * 2) / 2.0
        line_spread = float(market_spread) if market_spread is not None else est_spread
        line_total = float(market_total) if market_total is not None else round(proj_total * 2) / 2.0

        prob_home_cover = float(np.mean((sim_margins + line_spread) > 0))
        prob_away_cover = float(np.mean((sim_margins + line_spread) < 0))
        prob_over = float(np.mean(sim_totals > line_total))
        prob_under = float(np.mean(sim_totals < line_total))

        # Marcadores Exactos Top 8
        sim_h = np.round((sim_totals + sim_margins) / 2.0).astype(int)
        sim_a = np.round((sim_totals - sim_margins) / 2.0).astype(int)
        pairs = [f"{h}-{a}" for h, a in zip(sim_h, sim_a)]
        vc = pd.Series(pairs).value_counts().head(8)
        top_scores = [{"score": k, "pct": round((v / 10000) * 100, 2)} for k, v in vc.items()]

        return {
            "away_team": away_team,
            "home_team": home_team,
            "proj_home_score": proj_home_pts,
            "proj_away_score": proj_away_pts,
            "fair_spread_home": round(-proj_margin, 1),
            "proj_total": round(proj_total, 1),
            "expected_pace": round(expected_pace, 1),
            "market_spread": line_spread,
            "market_total": line_total,
            "prob_home_win": round(prob_home_win * 100, 2),
            "prob_away_win": round(prob_away_win * 100, 2),
            "prob_home_cover": round(prob_home_cover * 100, 2),
            "prob_away_cover": round(prob_away_cover * 100, 2),
            "prob_over": round(prob_over * 100, 2),
            "prob_under": round(prob_under * 100, 2),
            "home_b2b": home_team in self.yesterday_teams,
            "away_b2b": away_team in self.yesterday_teams,
            "is_nba_cup": is_nba_cup,
            "home_injury_pts": round(h_inj_pts, 1),
            "away_injury_pts": round(a_inj_pts, 1),
            "home_injuries_top": [f"{x['player']} ({x['status']})" for x in h_inj_list[:3]],
            "away_injuries_top": [f"{x['player']} ({x['status']})" for x in a_inj_list[:3]],
            "top_scores": top_scores,
            "edge_spread": round(abs(-proj_margin - line_spread), 1),
            "edge_total": round(abs(proj_total - line_total), 1)
        }

    # 5. PARLAYS DIARIOS Y AUDITORÍA AUTOMÁTICA
    def _build_daily_parlays(self, games_list: list, date_label: str):
        if not games_list:
            return {"confiable": None, "arriesgado": None}
        safe_pool, sharp_pool = [], []
        for g in games_list:
            s = g["simulation"]
            h, a = g["home_team"], g["away_team"]
            opts = [
                {"market": "ML", "side": h, "label": f"{h} gana (ML)", "prob": s["prob_home_win"]},
                {"market": "ML", "side": a, "label": f"{a} gana (ML)", "prob": s["prob_away_win"]},
                {"market": "SPREAD", "side": h, "label": f"{h} {s['market_spread']:+g} (Spread)", "prob": s["prob_home_cover"]},
                {"market": "SPREAD", "side": a, "label": f"{a} {-s['market_spread']:+g} (Spread)", "prob": s["prob_away_cover"]},
                {"market": "TOTAL", "side": "OVER", "label": f"Over {s['market_total']} Pts", "prob": s["prob_over"]},
                {"market": "TOTAL", "side": "UNDER", "label": f"Under {s['market_total']} Pts", "prob": s["prob_under"]},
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
            "confiable": self._summarize_parlay(f"PARLAY DUNK-IA CONFIABLE ({date_label})", top3),
            "arriesgado": self._summarize_parlay(f"PARLAY DUNK-IA ARRIESGADO ({date_label})", top7)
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
        t_status = "LOSS" if "LOSS" in statuses else ("WIN" if all(s in ["WIN", "PUSH"] for s in statuses) and "WIN" in statuses else "PENDING")
        hits = sum(1 for s in statuses if s == "WIN")
        return {"name": name, "count": len(legs), "combined_prob": comb_pct, "fair_decimal": fair_dec, "fair_american": fair_amer, "status": t_status, "hits": f"{hits}/{len(legs)}", "legs": legs}

    def _eval_outcome(self, pick: dict, status: str, h_score: int, a_score: int, sim: dict, h_abbr: str):
        if status != "post":
            return "PENDING"
        margin = h_score - a_score
        if pick["market"] == "SPREAD":
            line = sim["market_spread"]
            res = (margin + line) if pick["side"] == h_abbr else (-margin - line)
            return "WIN" if res > 0 else ("PUSH" if res == 0 else "LOSS")
        elif pick["market"] == "TOTAL":
            tot = h_score + a_score
            diff = (tot - sim["market_total"]) if pick["side"] == "OVER" else (sim["market_total"] - tot)
            return "WIN" if diff > 0 else ("PUSH" if diff == 0 else "LOSS")
        else:
            won = (h_score > a_score) if pick["side"] == h_abbr else (a_score > h_score)
            return "WIN" if won else "LOSS"

    def _fetch_espn_nba_date(self, date_yyyymmdd: str):
        url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={date_yyyymmdd}"
        r = requests.get(url, timeout=8)
        events = r.json().get("events", [])
        out = []
        for ev in events:
            comp = ev["competitions"][0]
            notes = " ".join([n.get("headline", "") for n in comp.get("notes", [])])
            is_cup = "CUP" in notes.upper() or "EMIRATES" in notes.upper()
            st_type = comp["status"]["type"]["state"]
            home_c = next(c for c in comp["competitors"] if c["homeAway"] == "home")
            away_c = next(c for c in comp["competitors"] if c["homeAway"] == "away")

            h_abbr = norm_nba(home_c["team"]["abbreviation"])
            a_abbr = norm_nba(away_c["team"]["abbreviation"])
            h_score = int(home_c.get("score", 0))
            a_score = int(away_c.get("score", 0))

            odds = comp.get("odds", [{}])[0] if comp.get("odds") else {}
            mkt_sp = odds.get("spread")
            mkt_tot = odds.get("overUnder")

            sim = self.simulate_matchup(a_abbr, h_abbr, market_spread=mkt_sp, market_total=mkt_tot, is_nba_cup=is_cup)
            if not sim:
                continue
            best_pick = self._select_best_pick(sim, a_abbr, h_abbr)
            audit_status = self._eval_outcome(best_pick, st_type, h_score, a_score, sim, h_abbr)

            out.append({
                "game_id": ev["id"],
                "date_str": date_yyyymmdd,
                "kickoff": ev["date"],
                "competition": "EMIRATES NBA CUP" if is_cup else "NBA REGULAR",
                "status": st_type,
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

            yest_games = self._fetch_espn_nba_date(yest)
            self.yesterday_teams = {g["home_team"] for g in yest_games} | {g["away_team"] for g in yest_games}

            today_games = self._fetch_espn_nba_date(today)
            tomo_games = self._fetch_espn_nba_date(tomo)

            self.upcoming_games = today_games + tomo_games
            today_lbl = now_mx.strftime("%d %b").upper()
            tomo_lbl = (now_mx + timedelta(days=1)).strftime("%d %b").upper()
            yest_lbl = (now_mx - timedelta(days=1)).strftime("%d %b").upper()

            self.daily_parlays = {
                "today": self._build_daily_parlays(today_games, f"HOY {today_lbl}"),
                "tomorrow": self._build_daily_parlays(tomo_games, f"MAÑANA {tomo_lbl}")
            }

            self.audit_days = []
            if today_games:
                self.audit_days.append({"label": f"HOY · {today_lbl}", "tag": "JORNADA EN CURSO", "games": today_games, "parlays": self.daily_parlays["today"]})
            if tomo_games:
                self.audit_days.append({"label": f"MAÑANA · {tomo_lbl}", "tag": "PRÓXIMA (PENDIENTE)", "games": tomo_games, "parlays": self.daily_parlays["tomorrow"]})
            if yest_games:
                self.audit_days.append({"label": f"AYER · {yest_lbl}", "tag": "AUDITADA (FINALIZADA)", "games": yest_games, "parlays": self._build_daily_parlays(yest_games, f"AYER {yest_lbl}")})
        except Exception as e:
            print(f"[WARN] NBA Schedule Sync: {e}")

    def _select_best_pick(self, sim: dict, away: str, home: str):
        sp_h = sim["market_spread"]
        sp_a = -sp_h
        cands = [
            {"market": "SPREAD", "side": home, "label": f"{home} {sp_h:+g} (Spread)", "prob": sim["prob_home_cover"], "edge": sim["edge_spread"]},
            {"market": "SPREAD", "side": away, "label": f"{away} {sp_a:+g} (Spread)", "prob": sim["prob_away_cover"], "edge": sim["edge_spread"]},
            {"market": "TOTAL", "side": "OVER", "label": f"Over {sim['market_total']} Pts", "prob": sim["prob_over"], "edge": sim["edge_total"]},
            {"market": "TOTAL", "side": "UNDER", "label": f"Under {sim['market_total']} Pts", "prob": sim["prob_under"], "edge": sim["edge_total"]},
            {"market": "ML", "side": home, "label": f"{home} gana (ML)", "prob": sim["prob_home_win"], "edge": round(max(0, sim["prob_home_win"] - 56) / 8.0, 1)},
            {"market": "ML", "side": away, "label": f"{away} gana (ML)", "prob": sim["prob_away_win"], "edge": round(max(0, sim["prob_away_win"] - 56) / 8.0, 1)},
        ]
        sharp = [c for c in cands if c["market"] in ["SPREAD", "TOTAL"] and c["prob"] >= 54.0 and c["edge"] >= 1.5]
        return max(sharp, key=lambda x: x["prob"] + x["edge"] * 2.0) if sharp else max(cands, key=lambda x: x["prob"])

    def run_full_pipeline(self):
        hist = self.fetch_nba_data_and_elo()
        self.train_and_recalibrate(hist)
        self.fetch_injuries_and_news()
        self.sync_live_schedule_and_audit()
