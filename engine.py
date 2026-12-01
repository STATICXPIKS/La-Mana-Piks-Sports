import os
import json
import math
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timezone
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error

STATE_FILE = "model_state.json"

STADIUMS = {
    "ARI": {"lat": 33.5276, "lon": -112.2626, "roof": "retractable"},
    "ATL": {"lat": 33.7553, "lon": -84.4006, "roof": "retractable"},
    "BAL": {"lat": 39.2780, "lon": -76.6227, "roof": "outdoors"},
    "BUF": {"lat": 42.7738, "lon": -78.7870, "roof": "outdoors"},
    "CAR": {"lat": 35.2258, "lon": -80.8528, "roof": "outdoors"},
    "CHI": {"lat": 41.8623, "lon": -87.6167, "roof": "outdoors"},
    "CIN": {"lat": 39.0955, "lon": -84.5161, "roof": "outdoors"},
    "CLE": {"lat": 41.5061, "lon": -81.6995, "roof": "outdoors"},
    "DAL": {"lat": 32.7473, "lon": -97.0945, "roof": "retractable"},
    "DEN": {"lat": 39.7439, "lon": -105.0201, "roof": "outdoors"},
    "DET": {"lat": 42.3400, "lon": -83.0456, "roof": "dome"},
    "GB":  {"lat": 44.5013, "lon": -88.0622, "roof": "outdoors"},
    "HOU": {"lat": 29.6847, "lon": -95.4107, "roof": "retractable"},
    "IND": {"lat": 39.7601, "lon": -86.1639, "roof": "retractable"},
    "JAX": {"lat": 30.3239, "lon": -81.6373, "roof": "outdoors"},
    "KC":  {"lat": 39.0489, "lon": -94.4839, "roof": "outdoors"},
    "LV":  {"lat": 36.0909, "lon": -115.1833, "roof": "dome"},
    "LAC": {"lat": 33.9535, "lon": -118.3390, "roof": "dome"},
    "LAR": {"lat": 33.9535, "lon": -118.3390, "roof": "dome"},
    "MIA": {"lat": 25.9580, "lon": -80.2389, "roof": "outdoors"},
    "MIN": {"lat": 44.9735, "lon": -93.2575, "roof": "dome"},
    "NE":  {"lat": 42.0909, "lon": -71.2643, "roof": "outdoors"},
    "NO":  {"lat": 29.9511, "lon": -90.0812, "roof": "dome"},
    "NYG": {"lat": 40.8128, "lon": -74.0742, "roof": "outdoors"},
    "NYJ": {"lat": 40.8128, "lon": -74.0742, "roof": "outdoors"},
    "PHI": {"lat": 39.9008, "lon": -75.1675, "roof": "outdoors"},
    "PIT": {"lat": 40.4468, "lon": -80.0158, "roof": "outdoors"},
    "SF":  {"lat": 37.4033, "lon": -121.9694, "roof": "outdoors"},
    "SEA": {"lat": 47.5952, "lon": -122.3316, "roof": "outdoors"},
    "TB":  {"lat": 27.9759, "lon": -82.5033, "roof": "outdoors"},
    "TEN": {"lat": 36.1665, "lon": -86.7713, "roof": "outdoors"},
    "WAS": {"lat": 38.9076, "lon": -76.8645, "roof": "outdoors"},
}

TEAM_META = {
    "ARI": ("Arizona Cardinals", "NFC", "West"),
    "ATL": ("Atlanta Falcons", "NFC", "South"),
    "BAL": ("Baltimore Ravens", "AFC", "North"),
    "BUF": ("Buffalo Bills", "AFC", "East"),
    "CAR": ("Carolina Panthers", "NFC", "South"),
    "CHI": ("Chicago Bears", "NFC", "North"),
    "CIN": ("Cincinnati Bengals", "AFC", "North"),
    "CLE": ("Cleveland Browns", "AFC", "North"),
    "DAL": ("Dallas Cowboys", "NFC", "East"),
    "DEN": ("Denver Broncos", "AFC", "West"),
    "DET": ("Detroit Lions", "NFC", "North"),
    "GB":  ("Green Bay Packers", "NFC", "North"),
    "HOU": ("Houston Texans", "AFC", "South"),
    "IND": ("Indianapolis Colts", "AFC", "South"),
    "JAX": ("Jacksonville Jaguars", "AFC", "South"),
    "KC":  ("Kansas City Chiefs", "AFC", "West"),
    "LV":  ("Las Vegas Raiders", "AFC", "West"),
    "LAC": ("Los Angeles Chargers", "AFC", "West"),
    "LAR": ("Los Angeles Rams", "NFC", "West"),
    "MIA": ("Miami Dolphins", "AFC", "East"),
    "MIN": ("Minnesota Vikings", "NFC", "North"),
    "NE":  ("New England Patriots", "AFC", "East"),
    "NO":  ("New Orleans Saints", "NFC", "South"),
    "NYG": ("New York Giants", "NFC", "East"),
    "NYJ": ("New York Jets", "AFC", "East"),
    "PHI": ("Philadelphia Eagles", "NFC", "East"),
    "PIT": ("Pittsburgh Steelers", "AFC", "North"),
    "SF":  ("San Francisco 49ers", "NFC", "West"),
    "SEA": ("Seattle Seahawks", "NFC", "West"),
    "TB":  ("Tampa Bay Buccaneers", "NFC", "South"),
    "TEN": ("Tennessee Titans", "AFC", "South"),
    "WAS": ("Washington Commanders", "NFC", "East"),
}

def normalize_abbr(abbr: str) -> str:
    mapping = {"WSH": "WAS", "LA": "LAR", "JAC": "JAX"}
    return mapping.get(abbr, abbr)

class BlitzEngine:
    def __init__(self):
        self.state = self._load_state()
        self.team_stats = {}
        self.elo_ratings = {t: 1500.0 for t in TEAM_META}
        self.model_spread = None
        self.model_total = None
        self.injuries = {}
        self.news = []
        self.upcoming_predictions = []
        self.upcoming_parlays = {}
        self.audit_weeks = []

    def _load_state(self):
        if os.path.exists(STATE_FILE):
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        return {
            "version": "BLITZ-IA v1.0",
            "weight_structural": 0.60,
            "weight_ml": 0.40,
            "home_field_adv": 2.0,
            "std_spread": 13.5,
            "std_total": 13.8,
            "spread_mae": 9.8,
            "total_mae": 10.2,
            "last_calibrated": datetime.now(timezone.utc).isoformat(),
            "calibration_log": []
        }

    def _save_state(self):
        with open(STATE_FILE, "w") as f:
            json.dump(self.state, f, indent=2)

    def fetch_nflverse_data(self):
        dfs = []
        for season in [2025, 2026]:
            url = f"https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.parquet"
            try:
                cols = [
                    "game_id", "season", "week", "posteam", "defteam", "home_team", "away_team",
                    "play_type", "epa", "pass", "rush", "qb_epa", "passer_player_name",
                    "home_score", "away_score"
                ]
                df = pd.read_parquet(url, columns=cols)
                for col in ["posteam", "defteam", "home_team", "away_team"]:
                    df[col] = df[col].map(lambda x: normalize_abbr(x) if pd.notna(x) else x)
                dfs.append(df)
            except Exception as e:
                print(f"[WARN] Season {season}: {e}")
        return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    def compute_metrics_and_elo(self, pbp: pd.DataFrame):
        if pbp.empty:
            return pd.DataFrame()

        games = (
            pbp.groupby(["game_id", "season", "week", "home_team", "away_team"], as_index=False)
            .agg(home_score=("home_score", "max"), away_score=("away_score", "max"))
            .dropna(subset=["home_score", "away_score"])
            .sort_values(["season", "week"])
        )

        elo = {t: 1500.0 for t in TEAM_META}
        current_season = 2025
        elo_records = []

        for _, row in games.iterrows():
            if row["season"] != current_season:
                elo = {t: 1500.0 + 0.75 * (r - 1500.0) for t, r in elo.items()}
                current_season = row["season"]

            h, a = row["home_team"], row["away_team"]
            if h not in elo or a not in elo:
                continue

            h_elo_pre, a_elo_pre = elo[h], elo[a]
            elo_records.append({"game_id": row["game_id"], "home_elo_pre": h_elo_pre, "away_elo_pre": a_elo_pre})

            hfa_elo = self.state["home_field_adv"] * 25.0
            exp_h = 1.0 / (1.0 + 10.0 ** ((a_elo_pre - (h_elo_pre + hfa_elo)) / 400.0))
            actual_h = 1.0 if row["home_score"] > row["away_score"] else (0.5 if row["home_score"] == row["away_score"] else 0.0)
            margin = abs(row["home_score"] - row["away_score"])
            mov_mult = math.log(max(margin, 1) + 1) * (2.2 / ((abs(h_elo_pre - a_elo_pre) * 0.001) + 2.2))
            delta = 20.0 * mov_mult * (actual_h - exp_h)

            elo[h] += delta
            elo[a] -= delta

        self.elo_ratings = elo
        games = games.merge(pd.DataFrame(elo_records), on="game_id", how="left")

        plays = pbp[pbp["play_type"].isin(["pass", "run"])].copy()
        max_week_2026 = plays[plays["season"] == 2026]["week"].max() if (plays["season"] == 2026).any() else 1
        plays["recency_weight"] = np.where(
            plays["season"] == 2026,
            np.exp(-0.08 * (max_week_2026 - plays["week"])),
            0.25
        )

        for team in TEAM_META:
            off = plays[plays["posteam"] == team]
            dfn = plays[plays["defteam"] == team]
            if off.empty or dfn.empty:
                continue

            off_epa = np.average(off["epa"].fillna(0), weights=off["recency_weight"])
            def_epa = np.average(dfn["epa"].fillna(0), weights=dfn["recency_weight"])

            pass_off = off[off["pass"] == 1]
            rush_off = off[off["rush"] == 1]
            pass_epa = np.average(pass_off["epa"].fillna(0), weights=pass_off["recency_weight"]) if not pass_off.empty else 0.0
            rush_epa = np.average(rush_off["epa"].fillna(0), weights=rush_off["recency_weight"]) if not rush_off.empty else 0.0

            recent_pass = pass_off[pass_off["season"] == 2026].tail(160)
            if not recent_pass.empty:
                qb_name = recent_pass["passer_player_name"].mode()[0] if not recent_pass["passer_player_name"].mode().empty else "Titular"
                qb_epa = recent_pass["qb_epa"].fillna(0).mean()
            else:
                qb_name = "Titular"
                qb_epa = pass_epa

            plays_per_game = len(off) / max(off["game_id"].nunique(), 1)
            pass_rate = off["pass"].mean()

            t_games = games[(games["home_team"] == team) | (games["away_team"] == team)]
            t_2026 = t_games[t_games["season"] == 2026]
            wins, losses, ties, pf, pa = 0, 0, 0, 0, 0
            for _, g in t_2026.iterrows():
                is_h = g["home_team"] == team
                s_for = g["home_score"] if is_h else g["away_score"]
                s_agt = g["away_score"] if is_h else g["home_score"]
                pf += int(s_for)
                pa += int(s_agt)
                if s_for > s_agt:
                    wins += 1
                elif s_for < s_agt:
                    losses += 1
                else:
                    ties += 1

            pyth = (pf ** 2.37) / ((pf ** 2.37) + (pa ** 2.37)) if (pf + pa) > 0 else 0.500

            self.team_stats[team] = {
                "abbr": team,
                "name": TEAM_META[team][0],
                "conf": TEAM_META[team][1],
                "div": TEAM_META[team][2],
                "record": f"{wins}-{losses}" + (f"-{ties}" if ties > 0 else ""),
                "wins": wins,
                "losses": losses,
                "pf": pf,
                "pa": pa,
                "pf_pg": round(pf / max(wins + losses + ties, 1), 1),
                "pa_pg": round(pa / max(wins + losses + ties, 1), 1),
                "elo": round(self.elo_ratings[team], 1),
                "off_epa": round(float(off_epa), 4),
                "def_epa": round(float(def_epa), 4),
                "pass_epa": round(float(pass_epa), 4),
                "rush_epa": round(float(rush_epa), 4),
                "qb_name": qb_name,
                "qb_epa": round(float(qb_epa), 4),
                "plays_pg": round(float(plays_per_game), 1),
                "pass_rate": round(float(pass_rate * 100), 1),
                "pyth_pct": round(float(pyth * 100), 1)
            }

        return games

    def train_and_recalibrate(self, games: pd.DataFrame):
        if games.empty or len(games) < 30:
            return

        rows = []
        for _, g in games.iterrows():
            h, a = g["home_team"], g["away_team"]
            if h not in self.team_stats or a not in self.team_stats:
                continue
            hs, as_ = self.team_stats[h], self.team_stats[a]
            rows.append({
                "elo_diff": g["home_elo_pre"] - g["away_elo_pre"],
                "off_epa_diff": hs["off_epa"] - as_["off_epa"],
                "def_epa_diff": as_["def_epa"] - hs["def_epa"],
                "qb_epa_diff": hs["qb_epa"] - as_["qb_epa"],
                "combined_off_epa": hs["off_epa"] + as_["off_epa"],
                "combined_def_epa": hs["def_epa"] + as_["def_epa"],
                "combined_pace": hs["plays_pg"] + as_["plays_pg"],
                "actual_margin": g["home_score"] - g["away_score"],
                "actual_total": g["home_score"] + g["away_score"]
            })

        df_ml = pd.DataFrame(rows)
        features = [
            "elo_diff", "off_epa_diff", "def_epa_diff", "qb_epa_diff",
            "combined_off_epa", "combined_def_epa", "combined_pace"
        ]

        X = df_ml[features]
        self.model_spread = lgb.LGBMRegressor(n_estimators=120, learning_rate=0.04, max_depth=4, num_leaves=12, random_state=42, verbose=-1)
        self.model_total = lgb.LGBMRegressor(n_estimators=120, learning_rate=0.04, max_depth=4, num_leaves=12, random_state=42, verbose=-1)

        self.model_spread.fit(X, df_ml["actual_margin"])
        self.model_total.fit(X, df_ml["actual_total"])

        val = df_ml.tail(32).copy()
        if len(val) >= 16:
            ml_pred_margin = self.model_spread.predict(val[features])
            struct_pred_margin = (val["elo_diff"] / 25.0) + self.state["home_field_adv"] + (val["off_epa_diff"] + val["def_epa_diff"]) * 32.0

            best_w_struct = self.state["weight_structural"]
            best_mae = 999.0
            for w in np.linspace(0.25, 0.80, 12):
                blend = w * struct_pred_margin + (1.0 - w) * ml_pred_margin
                mae = mean_absolute_error(val["actual_margin"], blend)
                if mae < best_mae:
                    best_mae = mae
                    best_w_struct = round(float(w), 2)

            residuals_spread = val["actual_margin"] - (best_w_struct * struct_pred_margin + (1 - best_w_struct) * ml_pred_margin)
            ml_pred_total = self.model_total.predict(val[features])
            residuals_total = val["actual_total"] - ml_pred_total

            v_num = float(self.state["version"].split("v")[-1]) + 0.1
            self.state["version"] = f"BLITZ-IA v{v_num:.1f}"
            self.state["weight_structural"] = best_w_struct
            self.state["weight_ml"] = round(1.0 - best_w_struct, 2)
            self.state["spread_mae"] = round(float(best_mae), 2)
            self.state["total_mae"] = round(float(mean_absolute_error(val["actual_total"], ml_pred_total)), 2)
            self.state["std_spread"] = round(float(np.clip(np.std(residuals_spread), 11.5, 15.0)), 2)
            self.state["std_total"] = round(float(np.clip(np.std(residuals_total), 11.5, 15.5)), 2)
            self.state["last_calibrated"] = datetime.now(timezone.utc).isoformat()
            self.state["calibration_log"].append({
                "timestamp": self.state["last_calibrated"],
                "version": self.state["version"],
                "w_struct": self.state["weight_structural"],
                "w_ml": self.state["weight_ml"],
                "spread_mae": self.state["spread_mae"]
            })
            self.state["calibration_log"] = self.state["calibration_log"][-15:]
            self._save_state()

    def fetch_injuries_and_news(self):
        try:
            r = requests.get("https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries", timeout=8)
            data = r.json()
            inj_map = {t: [] for t in TEAM_META}
            for team_block in data.get("injuries", []):
                abbr = normalize_abbr(team_block.get("team", {}).get("abbreviation", ""))
                if abbr not in inj_map:
                    continue
                for item in team_block.get("injuries", []):
                    status = item.get("status", "Questionable")
                    athlete = item.get("athlete", {})
                    pos = athlete.get("position", {}).get("abbreviation", "")
                    name = athlete.get("displayName", "")
                    if status in ["Out", "Doubtful", "Injured Reserve", "Questionable"]:
                        pos_weight = {"QB": 4.5, "LT": 0.9, "EDGE": 0.8, "DE": 0.8, "CB": 0.7, "WR": 0.7, "RB": 0.5}.get(pos, 0.3)
                        mult = 1.0 if status in ["Out", "Injured Reserve"] else (0.75 if status == "Doubtful" else 0.25)
                        inj_map[abbr].append({
                            "player": name,
                            "pos": pos,
                            "status": status,
                            "impact_pts": round(pos_weight * mult, 2)
                        })
            self.injuries = inj_map
        except Exception as e:
            print(f"[WARN] ESPN Injuries: {e}")

        try:
            r_news = requests.get("https://site.api.espn.com/apis/site/v2/sports/football/nfl/news?lang=es", timeout=8)
            articles = r_news.json().get("articles", [])[:12]
            self.news = [
                {
                    "headline": a.get("headline"),
                    "description": a.get("description"),
                    "published": a.get("published"),
                    "link": a.get("links", {}).get("web", {}).get("href", "")
                }
                for a in articles
            ]
        except Exception as e:
            print(f"[WARN] ESPN News: {e}")

    def get_stadium_weather(self, home_team: str):
        info = STADIUMS.get(home_team, {"lat": 39.0, "lon": -94.0, "roof": "outdoors"})
        if info["roof"] == "dome":
            return {"temp_c": 21.0, "wind_kmh": 0.0, "roof": "Domo Cerrado", "total_adj": 0.0}
        try:
            url = f"https://api.open-meteo.com/v1/forecast?latitude={info['lat']}&longitude={info['lon']}&current=temperature_2m,wind_speed_10m"
            res = requests.get(url, timeout=5).json().get("current", {})
            temp = float(res.get("temperature_2m", 18.0))
            wind = float(res.get("wind_speed_10m", 8.0))
            total_adj = -2.8 if wind > 32 else (-1.5 if wind > 24 else 0.0)
            if temp < 0:
                total_adj -= 1.2
            return {"temp_c": temp, "wind_kmh": wind, "roof": "Estadio Abierto", "total_adj": total_adj}
        except Exception:
            return {"temp_c": 18.0, "wind_kmh": 10.0, "roof": "Estadio Abierto", "total_adj": 0.0}

    def simulate_matchup(self, away_team: str, home_team: str, market_spread: float = None, market_total: float = None, custom_qb_adj_home: float = 0.0, custom_qb_adj_away: float = 0.0):
        hs = self.team_stats.get(home_team)
        as_ = self.team_stats.get(away_team)
        if not hs or not as_:
            return None

        h_inj_list = self.injuries.get(home_team, [])
        a_inj_list = self.injuries.get(away_team, [])
        h_inj_pts = sum(x["impact_pts"] for x in h_inj_list)
        a_inj_pts = sum(x["impact_pts"] for x in a_inj_list)
        weather = self.get_stadium_weather(home_team)

        avg_plays = (hs["plays_pg"] + as_["plays_pg"]) / 2.0
        league_avg_pts = 22.4

        h_off_matchup = (hs["off_epa"] + as_["def_epa"]) * (avg_plays / 2.0)
        a_off_matchup = (as_["off_epa"] + hs["def_epa"]) * (avg_plays / 2.0)

        elo_margin = (hs["elo"] - as_["elo"]) / 25.0
        struct_margin = (
            0.55 * (h_off_matchup - a_off_matchup)
            + 0.45 * elo_margin
            + self.state["home_field_adv"]
            - h_inj_pts + a_inj_pts
            + custom_qb_adj_home - custom_qb_adj_away
        )
        struct_total = (league_avg_pts * 2.0) + h_off_matchup + a_off_matchup + weather["total_adj"] - (h_inj_pts + a_inj_pts) * 0.4

        if self.model_spread is not None and self.model_total is not None:
            X_pred = pd.DataFrame([{
                "elo_diff": hs["elo"] - as_["elo"],
                "off_epa_diff": hs["off_epa"] - as_["off_epa"],
                "def_epa_diff": as_["def_epa"] - hs["def_epa"],
                "qb_epa_diff": hs["qb_epa"] - as_["qb_epa"],
                "combined_off_epa": hs["off_epa"] + as_["off_epa"],
                "combined_def_epa": hs["def_epa"] + as_["def_epa"],
                "combined_pace": hs["plays_pg"] + as_["plays_pg"]
            }])
            ml_margin = float(self.model_spread.predict(X_pred)[0]) - h_inj_pts + a_inj_pts + custom_qb_adj_home - custom_qb_adj_away
            ml_total = float(self.model_total.predict(X_pred)[0]) + weather["total_adj"]
        else:
            ml_margin = struct_margin
            ml_total = struct_total

        w_s = self.state["weight_structural"]
        w_m = self.state["weight_ml"]
        proj_margin = (w_s * struct_margin) + (w_m * ml_margin)
        proj_total = (w_s * struct_total) + (w_m * ml_total)

        proj_home_pts = max(6.0, (proj_total + proj_margin) / 2.0)
        proj_away_pts = max(6.0, (proj_total - proj_margin) / 2.0)

        rng = np.random.default_rng()
        sim_margins = rng.normal(loc=proj_margin, scale=self.state["std_spread"], size=25000)
        sim_totals = rng.normal(loc=proj_total, scale=self.state["std_total"], size=25000)

        prob_home_win = float(np.mean(sim_margins > 0))
        prob_away_win = float(np.mean(sim_margins < 0))

        est_market_spread = -round((elo_margin + self.state["home_field_adv"]) * 2) / 2.0
        est_market_total = 45.5

        line_spread = float(market_spread) if market_spread is not None else est_market_spread
        line_total = float(market_total) if market_total is not None else est_market_total

        prob_home_cover = float(np.mean((sim_margins + line_spread) > 0))
        prob_away_cover = float(np.mean((sim_margins + line_spread) < 0))
        prob_over = float(np.mean(sim_totals > line_total))
        prob_under = float(np.mean(sim_totals < line_total))

        prob_home_teaser = float(np.mean((sim_margins + line_spread + 6.5) > 0))
        prob_away_teaser = float(np.mean((-sim_margins - line_spread + 6.5) > 0))

        sim_h_scores = np.maximum(0, np.round((sim_totals + sim_margins) / 2.0)).astype(int)
        sim_a_scores = np.maximum(0, np.round((sim_totals - sim_margins) / 2.0)).astype(int)
        score_pairs = [f"{a}-{h}" for a, h in zip(sim_a_scores, sim_h_scores)]
        val_counts = pd.Series(score_pairs).value_counts().head(8)
        top_scores = [{"score": k, "pct": round((v / 25000) * 100, 2)} for k, v in val_counts.items()]

        rounded_margins = np.round(np.abs(sim_margins))
        key_num_3 = float(np.mean(rounded_margins == 3) * 100)
        key_num_7 = float(np.mean(rounded_margins == 7) * 100)

        return {
            "away_team": away_team,
            "home_team": home_team,
            "proj_home_score": round(proj_home_pts, 1),
            "proj_away_score": round(proj_away_pts, 1),
            "fair_spread_home": round(-proj_margin, 1),
            "proj_total": round(proj_total, 1),
            "market_spread": line_spread,
            "market_total": line_total,
            "prob_home_win": round(prob_home_win * 100, 2),
            "prob_away_win": round(prob_away_win * 100, 2),
            "prob_home_cover": round(prob_home_cover * 100, 2),
            "prob_away_cover": round(prob_away_cover * 100, 2),
            "prob_over": round(prob_over * 100, 2),
            "prob_under": round(prob_under * 100, 2),
            "prob_home_teaser": round(prob_home_teaser * 100, 2),
            "prob_away_teaser": round(prob_away_teaser * 100, 2),
            "weather": weather,
            "home_injury_pts": round(h_inj_pts, 2),
            "away_injury_pts": round(a_inj_pts, 2),
            "home_injuries_top": [f"{x['player']} ({x['pos']} · {x['status']})" for x in h_inj_list[:3]],
            "away_injuries_top": [f"{x['player']} ({x['pos']} · {x['status']})" for x in a_inj_list[:3]],
            "key_numbers": {"margin_3_pct": round(key_num_3, 1), "margin_7_pct": round(key_num_7, 1)},
            "top_scores": top_scores,
            "edge_spread": round(abs(-proj_margin - line_spread), 1),
            "edge_total": round(abs(proj_total - line_total), 1)
        }

    def _evaluate_pick_outcome(self, pick: dict, g_status: str, h_score: int, a_score: int, sim: dict, h_abbr: str):
        if g_status != "post":
            return "PENDING"
        actual_margin = h_score - a_score
        if pick["market"] == "SPREAD":
            line = sim["market_spread"]
            picked_home = pick["side"] == h_abbr
            res = (actual_margin + line) if picked_home else (-actual_margin - line)
            return "WIN" if res > 0 else ("PUSH" if res == 0 else "LOSS")
        elif pick["market"] == "TOTAL":
            tot = h_score + a_score
            picked_over = pick["side"] == "OVER"
            diff = (tot - sim["market_total"]) if picked_over else (sim["market_total"] - tot)
            return "WIN" if diff > 0 else ("PUSH" if diff == 0 else "LOSS")
        else:
            picked_home = pick["side"] == h_abbr
            won = (h_score > a_score) if picked_home else (a_score > h_score)
            return "WIN" if won else "LOSS"

    def _build_week_parlays(self, games_list: list):
        if not games_list:
            return {"confiable": None, "arriesgado": None}

        # Para cada juego sacamos su opcion mas segura (maxima probabilidad) y su mejor pick de valor
        safe_pool = []
        sharp_pool = []

        for g in games_list:
            s = g["simulation"]
            h, a = g["home_team"], g["away_team"]
            # Opciones de altisima seguridad para el Parlay Confiable (ML fuerte o Spread/Total dominante)
            all_opts = [
                {"market": "ML", "side": h, "label": f"{h} gana (ML)", "prob": s["prob_home_win"], "edge": 1.0},
                {"market": "ML", "side": a, "label": f"{a} gana (ML)", "prob": s["prob_away_win"], "edge": 1.0},
                {"market": "SPREAD", "side": h, "label": f"{h} {s['market_spread']:+g} (Spread)", "prob": s["prob_home_cover"], "edge": s["edge_spread"]},
                {"market": "SPREAD", "side": a, "label": f"{a} {-s['market_spread']:+g} (Spread)", "prob": s["prob_away_cover"], "edge": s["edge_spread"]},
                {"market": "TOTAL", "side": "OVER", "label": f"Over {s['market_total']} Pts", "prob": s["prob_over"], "edge": s["edge_total"]},
                {"market": "TOTAL", "side": "UNDER", "label": f"Under {s['market_total']} Pts", "prob": s["prob_under"], "edge": s["edge_total"]},
            ]
            best_safe = max(all_opts, key=lambda x: x["prob"])
            leg_safe = {
                "game_id": g["game_id"],
                "matchup": f"{h} vs {a}",
                "home_team": h,
                "away_team": a,
                "home_logo": g["home_logo"],
                "away_logo": g["away_logo"],
                "kickoff": g["kickoff"],
                "pick_label": best_safe["label"],
                "prob": best_safe["prob"],
                "status": self._evaluate_pick_outcome(best_safe, g["status"], g["home_score"], g["away_score"], s, h),
                "final_score": f"{g['home_score']}-{g['away_score']}" if g["status"] == "post" else ""
            }
            safe_pool.append(leg_safe)

            # Para el Arriesgado (7 juegos) usamos el best_pick multi-mercado de cada duelo
            bp = g["best_pick"]
            leg_sharp = {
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
            }
            sharp_pool.append(leg_sharp)

        # 1. PARLAY CONFIABLE (TOP 3 JUEGOS MAS SEGUROS)
        top3 = sorted(safe_pool, key=lambda x: x["prob"], reverse=True)[:3]
        conf_obj = self._summarize_parlay("PARLAY BLITZ-IA CONFIABLE", top3)

        # 2. PARLAY ARRIESGADO (TOP 7 JUEGOS ALTAMENTE SEGUROS MULTI-MERCADO)
        top7 = sorted(sharp_pool, key=lambda x: x["prob"], reverse=True)[:min(7, len(sharp_pool))]
        arr_obj = self._summarize_parlay("PARLAY BLITZ-IA ARRIESGADO", top7)

        return {"confiable": conf_obj, "arriesgado": arr_obj}

    def _summarize_parlay(self, name: str, legs: list):
        if not legs:
            return None
        comb_prob = 1.0
        for l in legs:
            comb_prob *= (l["prob"] / 100.0)
        comb_pct = round(comb_prob * 100, 1)
        fair_dec = round(1.0 / max(comb_prob, 0.005), 2)
        fair_amer = f"+{int(round((fair_dec - 1) * 100))}" if fair_dec >= 2.0 else f"{int(round(-100 / (fair_dec - 1)))}"

        statuses = [l["status"] for l in legs]
        if "LOSS" in statuses:
            ticket_status = "LOSS"
        elif all(s in ["WIN", "PUSH"] for s in statuses) and "WIN" in statuses:
            ticket_status = "WIN"
        else:
            ticket_status = "PENDING"

        wins_count = sum(1 for s in statuses if s == "WIN")
        return {
            "name": name,
            "count": len(legs),
            "combined_prob": comb_pct,
            "fair_decimal": fair_dec,
            "fair_american": fair_amer,
            "status": ticket_status,
            "hits": f"{wins_count}/{len(legs)}",
            "legs": legs
        }

    def _fetch_espn_week(self, week_num: int):
        url = f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?seasontype=2&week={week_num}"
        r = requests.get(url, timeout=8)
        data = r.json()
        events = data.get("events", [])
        games_out = []

        for ev in events:
            comp = ev["competitions"][0]
            status_type = comp["status"]["type"]["state"]
            status_detail = comp["status"]["type"]["shortDetail"]
            competitors = comp["competitors"]
            home_c = next(c for c in competitors if c["homeAway"] == "home")
            away_c = next(c for c in competitors if c["homeAway"] == "away")

            h_abbr = normalize_abbr(home_c["team"]["abbreviation"])
            a_abbr = normalize_abbr(away_c["team"]["abbreviation"])
            h_score = int(home_c.get("score", 0))
            a_score = int(away_c.get("score", 0))

            odds = comp.get("odds", [{}])[0] if comp.get("odds") else {}
            mkt_spread = odds.get("spread")
            mkt_total = odds.get("overUnder")

            sim = self.simulate_matchup(a_abbr, h_abbr, market_spread=mkt_spread, market_total=mkt_total)
            if not sim:
                continue

            best_pick = self._select_best_pick(sim, a_abbr, h_abbr)
            audit_status = self._evaluate_pick_outcome(best_pick, status_type, h_score, a_score, sim, h_abbr)

            games_out.append({
                "game_id": ev["id"],
                "week": week_num,
                "kickoff": ev["date"],
                "status": status_type,
                "status_detail": status_detail,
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
        return games_out

    def sync_live_schedule_and_audit(self):
        try:
            r = requests.get("https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard", timeout=8)
            current_week = r.json().get("week", {}).get("number", 12)
            curr_games = self._fetch_espn_week(current_week)

            all_finished = len(curr_games) > 0 and all(g["status"] == "post" for g in curr_games)
            if all_finished and current_week < 18:
                next_games = self._fetch_espn_week(current_week + 1)
                self.upcoming_predictions = next_games
                self.upcoming_parlays = self._build_week_parlays(next_games)
                self.audit_weeks = [
                    {
                        "week": current_week + 1,
                        "label": "PRÓXIMA (PENDIENTE)",
                        "games": next_games,
                        "parlays": self.upcoming_parlays
                    },
                    {
                        "week": current_week,
                        "label": "AUDITADA (FINALIZADA)",
                        "games": curr_games,
                        "parlays": self._build_week_parlays(curr_games)
                    },
                ]
            else:
                self.upcoming_predictions = curr_games
                self.upcoming_parlays = self._build_week_parlays(curr_games)
                prev_games = self._fetch_espn_week(current_week - 1) if current_week > 1 else []
                self.audit_weeks = [{
                    "week": current_week,
                    "label": "JORNADA EN CURSO",
                    "games": curr_games,
                    "parlays": self.upcoming_parlays
                }]
                if prev_games:
                    self.audit_weeks.append({
                        "week": current_week - 1,
                        "label": "AUDITADA (FINALIZADA)",
                        "games": prev_games,
                        "parlays": self._build_week_parlays(prev_games)
                    })
        except Exception as e:
            print(f"[WARN] ESPN Schedule Sync: {e}")

    def _select_best_pick(self, sim: dict, away: str, home: str):
        spread_h = sim["market_spread"]
        spread_a = -spread_h
        candidates = [
            {"market": "SPREAD", "side": home, "label": f"{home} {spread_h:+g} (Spread)", "prob": sim["prob_home_cover"], "edge": sim["edge_spread"]},
            {"market": "SPREAD", "side": away, "label": f"{away} {spread_a:+g} (Spread)", "prob": sim["prob_away_cover"], "edge": sim["edge_spread"]},
            {"market": "TOTAL", "side": "OVER", "label": f"Over {sim['market_total']} Pts", "prob": sim["prob_over"], "edge": sim["edge_total"]},
            {"market": "TOTAL", "side": "UNDER", "label": f"Under {sim['market_total']} Pts", "prob": sim["prob_under"], "edge": sim["edge_total"]},
            {"market": "ML", "side": home, "label": f"{home} gana (ML)", "prob": sim["prob_home_win"], "edge": round(max(0, sim["prob_home_win"] - 55) / 8.0, 1)},
            {"market": "ML", "side": away, "label": f"{away} gana (ML)", "prob": sim["prob_away_win"], "edge": round(max(0, sim["prob_away_win"] - 55) / 8.0, 1)},
        ]
        sharp_picks = [c for c in candidates if c["market"] in ["SPREAD", "TOTAL"] and c["prob"] >= 54.5 and c["edge"] >= 1.5]
        if sharp_picks:
            return max(sharp_picks, key=lambda x: x["prob"] + x["edge"] * 2.2)
        return max(candidates, key=lambda x: x["prob"])

    def run_full_pipeline(self):
        pbp = self.fetch_nflverse_data()
        games = self.compute_metrics_and_elo(pbp)
        self.train_and_recalibrate(games)
        self.fetch_injuries_and_news()
        self.sync_live_schedule_and_audit()
