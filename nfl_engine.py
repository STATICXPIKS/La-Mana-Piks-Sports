import os
import json
import math
import hashlib
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error
from odds_provider import OddsProvider
from season_vault import SeasonVault
from playoff_context import compute_playoff_motivation

NFL_STATE_FILE = "nfl_state.json"

NFL_TEAMS = {
    "ARI": ("Arizona Cardinals", "NFC", "West", "Dome", 21, 0),
    "ATL": ("Atlanta Falcons", "NFC", "South", "Dome", 21, 0),
    "BAL": ("Baltimore Ravens", "AFC", "North", "Outdoor", 7, 14),
    "BUF": ("Buffalo Bills", "AFC", "East", "Outdoor", 2, 22),
    "CAR": ("Carolina Panthers", "NFC", "South", "Outdoor", 14, 10),
    "CHI": ("Chicago Bears", "NFC", "North", "Outdoor", 1, 24),
    "CIN": ("Cincinnati Bengals", "AFC", "North", "Outdoor", 6, 13),
    "CLE": ("Cleveland Browns", "AFC", "North", "Outdoor", 3, 21),
    "DAL": ("Dallas Cowboys", "NFC", "East", "Retractable", 21, 0),
    "DEN": ("Denver Broncos", "AFC", "West", "Outdoor", 4, 15),
    "DET": ("Detroit Lions", "NFC", "North", "Dome", 21, 0),
    "GB": ("Green Bay Packers", "NFC", "North", "Outdoor", -1, 18),
    "HOU": ("Houston Texans", "AFC", "South", "Retractable", 21, 0),
    "IND": ("Indianapolis Colts", "AFC", "South", "Retractable", 21, 0),
    "JAX": ("Jacksonville Jaguars", "AFC", "South", "Outdoor", 19, 12),
    "KC": ("Kansas City Chiefs", "AFC", "West", "Outdoor", 5, 17),
    "LV": ("Las Vegas Raiders", "AFC", "West", "Dome", 21, 0),
    "LAC": ("Los Angeles Chargers", "AFC", "West", "Dome", 21, 0),
    "LAR": ("Los Angeles Rams", "NFC", "West", "Dome", 21, 0),
    "MIA": ("Miami Dolphins", "AFC", "East", "Outdoor", 25, 13),
    "MIN": ("Minnesota Vikings", "NFC", "North", "Dome", 21, 0),
    "NE": ("New England Patriots", "AFC", "East", "Outdoor", 3, 19),
    "NO": ("New Orleans Saints", "NFC", "South", "Dome", 21, 0),
    "NYG": ("New York Giants", "NFC", "East", "Outdoor", 5, 18),
    "NYJ": ("New York Jets", "AFC", "East", "Outdoor", 5, 18),
    "PHI": ("Philadelphia Eagles", "NFC", "East", "Outdoor", 6, 16),
    "PIT": ("Pittsburgh Steelers", "AFC", "North", "Outdoor", 4, 15),
    "SF": ("San Francisco 49ers", "NFC", "West", "Outdoor", 15, 16),
    "SEA": ("Seattle Seahawks", "NFC", "West", "Outdoor", 9, 14),
    "TB": ("Tampa Bay Buccaneers", "NFC", "South", "Outdoor", 23, 11),
    "TEN": ("Tennessee Titans", "AFC", "South", "Outdoor", 11, 11),
    "WAS": ("Washington Commanders", "NFC", "East", "Outdoor", 8, 14),
}


def norm_abbr(abbr: str) -> str:
    mapping = {"WSH": "WAS", "JAC": "JAX", "LA": "LAR"}
    return mapping.get(str(abbr).upper(), str(abbr).upper())


def _to_hook_half(val: float, push_up: bool = True) -> float:
    """Convierte un número entero (ej. +3, +7, +14) en medio punto (.5) para evitar PUSH."""
    if abs(val - round(val)) < 1e-6:
        return round(val + (0.5 if push_up else -0.5), 1)
    return round(val, 1)


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def build_lock_seal(game_id: str, pick_label: str, prob: float) -> dict:
    tz_mx = timezone(timedelta(hours=-6))
    now_mx = datetime.now(tz_mx)
    time_str = now_mx.strftime("%d %b · %I:%M %p CDMX").upper()
    raw = f"{game_id}|{pick_label}|{prob}|{now_mx.strftime('%Y-%m-%d')}"
    short_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:6].upper()
    return {
        "locked_at": time_str,
        "locked_iso": now_mx.isoformat(),
        "lock_hash": short_hash,
    }


class BlitzEngine:
    def __init__(self):
        self.state = self._load_json(NFL_STATE_FILE, {
            "version": "BLITZ-IA v2.5",
            "weight_structural": 0.72,
            "weight_ml": 0.28,
            "hfa_points": 1.85,
            "std_spread": 13.4,
            "std_total": 13.8,
            "spread_mae": 9.8,
            "total_mae": 10.2,
            "last_calibrated": datetime.now(timezone.utc).isoformat(),
            "calibration_log": [],
        })
        if float(self.state.get("weight_ml", 0.28)) > 0.30:
            self.state["weight_ml"] = 0.30
            self.state["weight_structural"] = 0.70

        self.http = requests.Session()
        self.http.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept": "application/json",
        })
        self.vault = SeasonVault()
        self.odds_provider = OddsProvider()
        self.team_stats = {}
        self.player_impact_map = {t: {} for t in NFL_TEAMS}
        self.elo_ratings = {t: 1500.0 for t in NFL_TEAMS}
        self.model_spread = None
        self.model_total = None
        self.injuries = {}
        self.news = []
        self.upcoming_predictions = []
        self.upcoming_parlays = {}
        self.audit_weeks = []
        self.league_avg_ppg = 22.5

    def _load_json(self, path, default):
        merged = dict(default)
        if os.path.exists(path):
            try:
                with open(path, "r") as f:
                    loaded = json.load(f)
                    if isinstance(loaded, dict):
                        merged.update(loaded)
            except Exception:
                pass
        return merged

    def _save_state(self):
        with open(NFL_STATE_FILE, "w") as f:
            json.dump(self.state, f, indent=2)

    def fetch_historical_and_elo(self):
        print("[BLITZ-IA] Descargando histórico real NFL 2025 y 2026...")
        url_games = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
        df_games = pd.read_csv(url_games)
        df_games = df_games[df_games["season"].isin([2025, 2026])].copy()
        df_games["home_team"] = df_games["home_team"].apply(norm_abbr)
        df_games["away_team"] = df_games["away_team"].apply(norm_abbr)
        completed = df_games.dropna(subset=["home_score", "away_score"]).sort_values(["season", "week", "gameday"])

        if not completed.empty:
            self.league_avg_ppg = float((completed["home_score"].mean() + completed["away_score"].mean()) / 2.0)
            non_neutral = completed[completed.get("location", "Home") != "Neutral"]
            if len(non_neutral) >= 20:
                real_hfa = float((non_neutral["home_score"] - non_neutral["away_score"]).mean())
                self.state["hfa_points"] = round(float(np.clip(real_hfa, 1.0, 2.8)), 2)

        hfa_pts = float(self.state.get("hfa_points", 1.85))
        elo = {t: 1500.0 for t in NFL_TEAMS}
        current_season = 2025
        elo_history = []
        for _, row in completed.iterrows():
            if row["season"] != current_season:
                elo = {t: 1500.0 + 0.75 * (r - 1500.0) for t, r in elo.items()}
                current_season = row["season"]
            h, a = row["home_team"], row["away_team"]
            if h not in elo or a not in elo:
                continue
            elo_history.append({"game_id": row["game_id"], "home_elo_pre": elo[h], "away_elo_pre": elo[a]})
            hfa_elo = 0.0 if row.get("location") == "Neutral" else (hfa_pts * 25.0)
            exp_h = 1.0 / (1.0 + 10.0 ** ((elo[a] - (elo[h] + hfa_elo)) / 400.0))
            margin = row["home_score"] - row["away_score"]
            actual_h = 1.0 if margin > 0 else (0.5 if margin == 0 else 0.0)
            mov = math.log(abs(margin) + 1) * (2.2 / ((abs(elo[h] - elo[a]) * 0.001) + 2.2))
            delta = 20.0 * mov * (actual_h - exp_h)
            elo[h] += delta
            elo[a] -= delta

        self.elo_ratings = elo
        df_elo = pd.DataFrame(elo_history)
        completed = completed.merge(df_elo, on="game_id", how="left")
        return completed

    def compute_team_efficiency(self, completed_games: pd.DataFrame):
        latest_season = int(completed_games["season"].max())
        season_games = completed_games[completed_games["season"] == latest_season].copy()
        if len(season_games) < 32:
            season_games = completed_games[completed_games["season"] == latest_season - 1].copy()

        qb_map = {}
        splits_map = {}
        impact_map = {t: {} for t in NFL_TEAMS}
        try:
            url_qbs = f"https://github.com/nflverse/nflverse-data/releases/download/player_stats/player_stats_{latest_season}.csv.gz"
            df_ps = pd.read_csv(url_qbs, compression="gzip", low_memory=False)
            df_ps["recent_team"] = df_ps["recent_team"].apply(norm_abbr)

            df_qb = df_ps[(df_ps["position"] == "QB") & (df_ps["attempts"] >= 10)].copy()
            for team, grp in df_qb.groupby("recent_team"):
                top_qb = grp.sort_values("week", ascending=False).iloc[0]
                epa_per_play = grp["passing_epa"].sum() / max(grp["attempts"].sum(), 1)
                qb_map[team] = {"qb_name": top_qb["player_display_name"], "qb_epa": round(float(epa_per_play), 3)}

            for team, grp in df_ps.groupby("recent_team"):
                pass_att = float(grp["attempts"].sum()) if "attempts" in grp.columns else 0.0
                rush_att = float(grp["carries"].sum()) if "carries" in grp.columns else 0.0
                pass_epa = float(grp["passing_epa"].sum()) / max(pass_att, 1.0) if "passing_epa" in grp.columns else 0.0
                rush_epa = float(grp["rushing_epa"].sum()) / max(rush_att, 1.0) if "rushing_epa" in grp.columns else 0.0
                tot_plays = max(pass_att + rush_att, 1.0)
                pass_rate = round((pass_att / tot_plays) * 100.0, 1)
                splits_map[team] = {
                    "pass_epa": round(float(np.clip(pass_epa, -0.35, 0.45)), 3),
                    "rush_epa": round(float(np.clip(rush_epa, -0.35, 0.35)), 3),
                    "pass_rate": pass_rate,
                }

                if team in impact_map:
                    team_rec_yds = max(float(grp["receiving_yards"].sum()) if "receiving_yards" in grp.columns else 0.0, 1.0)
                    for pname, pgrp in grp.groupby("player_display_name"):
                        pos = str(pgrp["position"].iloc[0]) if "position" in pgrp.columns else ""
                        if pos == "QB":
                            p_att = float(pgrp["attempts"].sum()) if "attempts" in pgrp.columns else 0.0
                            if p_att >= 10:
                                p_epa = float(pgrp["passing_epa"].sum()) / max(p_att, 1.0) if "passing_epa" in pgrp.columns else 0.0
                                val = np.clip((p_epa + 0.12) * 14.0, 1.2, 4.2)
                                impact_map[team][str(pname).strip().lower()] = round(float(val), 2)
                        elif pos in ("WR", "TE", "RB"):
                            rec_share = (float(pgrp["receiving_yards"].sum()) / team_rec_yds) if "receiving_yards" in grp.columns else 0.0
                            rush_share = (float(pgrp["carries"].sum()) / max(rush_att, 1.0)) if "carries" in grp.columns else 0.0
                            tot_share = (rec_share * 0.75) + (rush_share * 0.65)
                            val = np.clip(tot_share * 4.5, 0.15, 1.85)
                            impact_map[team][str(pname).strip().lower()] = round(float(val), 2)
        except Exception as e:
            print(f"[WARN] QB/Splits/Player stats fallback: {e}")

        self.player_impact_map = impact_map

        for team in NFL_TEAMS:
            tg = season_games[(season_games["home_team"] == team) | (season_games["away_team"] == team)].sort_values(["week", "gameday"])
            if tg.empty:
                continue
            pf, pa, wins, losses, ties = 0, 0, 0, 0, 0
            margins, recent_pf, recent_pa, last5 = [], [], [], []
            last_gameday = ""
            for _, r in tg.iterrows():
                is_home = r["home_team"] == team
                opp = r["away_team"] if is_home else r["home_team"]
                s_for = int(r["home_score"] if is_home else r["away_score"])
                s_agt = int(r["away_score"] if is_home else r["home_score"])
                pf += s_for
                pa += s_agt
                margins.append(s_for - s_agt)
                recent_pf.append(s_for)
                recent_pa.append(s_agt)
                last_gameday = str(r.get("gameday", ""))[:10]
                if s_for > s_agt:
                    wins += 1
                    res_code = "W"
                elif s_for < s_agt:
                    losses += 1
                    res_code = "L"
                else:
                    ties += 1
                    res_code = "D"
                last5.append({"opp": opp, "score": f"{s_for}-{s_agt}", "res": res_code})

            gp = max(wins + losses + ties, 1)
            pf_season = pf / gp
            pa_season = pa / gp
            pf_l5 = float(np.mean(recent_pf[-5:])) if recent_pf else pf_season
            pa_l5 = float(np.mean(recent_pa[-5:])) if recent_pa else pa_season

            pf_pg = 0.55 * pf_season + 0.45 * pf_l5
            pa_pg = 0.55 * pa_season + 0.45 * pa_l5

            off_epa = round((pf_pg - self.league_avg_ppg) / 52.0, 3)
            def_epa = round((pa_pg - self.league_avg_ppg) / 52.0, 3)
            l4_margin = float(np.mean(margins[-4:])) if margins else 0.0
            pyth = (pf ** 2.37) / ((pf ** 2.37) + (pa ** 2.37)) if (pf + pa) > 0 else 0.500
            qb_info = qb_map.get(team, {"qb_name": "QB Titular", "qb_epa": off_epa})
            sp_info = splits_map.get(team, {"pass_epa": off_epa, "rush_epa": round(off_epa * 0.65, 3), "pass_rate": 57.5})

            def_pass_epa = round(def_epa * 1.12, 3)
            def_rush_epa = round(def_epa * 0.88, 3)

            self.team_stats[team] = {
                "abbr": team,
                "name": NFL_TEAMS[team][0],
                "conf": NFL_TEAMS[team][1],
                "div": NFL_TEAMS[team][2],
                "gp": gp,
                "record": f"{wins}-{losses}" + (f"-{ties}" if ties else ""),
                "wins": wins,
                "losses": losses,
                "pf_pg": round(pf_pg, 1),
                "pa_pg": round(pa_pg, 1),
                "off_epa": off_epa,
                "def_epa": def_epa,
                "off_pass_epa": sp_info["pass_epa"],
                "off_rush_epa": sp_info["rush_epa"],
                "def_pass_epa": def_pass_epa,
                "def_rush_epa": def_rush_epa,
                "pass_rate": sp_info["pass_rate"],
                "l4_margin": round(l4_margin, 1),
                "elo": round(self.elo_ratings.get(team, 1500.0), 1),
                "pyth_pct": round(pyth * 100, 1),
                "qb_name": qb_info["qb_name"],
                "qb_epa": qb_info["qb_epa"],
                "last_gameday": last_gameday,
                "last5": last5[-5:],
            }

    def train_and_recalibrate(self, completed_games: pd.DataFrame):
        if completed_games.empty or len(completed_games) < 30:
            return
        rows = []
        for _, g in completed_games.iterrows():
            h, a = g["home_team"], g["away_team"]
            if h not in self.team_stats or a not in self.team_stats:
                continue
            hs, as_ = self.team_stats[h], self.team_stats[a]
            rows.append({
                "elo_diff": g.get("home_elo_pre", 1500) - g.get("away_elo_pre", 1500),
                "off_epa_diff": hs["off_epa"] - as_["off_epa"],
                "def_epa_diff": as_["def_epa"] - hs["def_epa"],
                "qb_epa_diff": hs["qb_epa"] - as_["qb_epa"],
                "combined_pf": hs["pf_pg"] + as_["pf_pg"],
                "combined_pa": hs["pa_pg"] + as_["pa_pg"],
                "is_dome": 1 if NFL_TEAMS[h][3] in ["Dome", "Retractable"] else 0,
                "actual_margin": g["home_score"] - g["away_score"],
                "actual_total": g["home_score"] + g["away_score"],
            })

        df_ml = pd.DataFrame(rows)
        features = ["elo_diff", "off_epa_diff", "def_epa_diff", "qb_epa_diff", "combined_pf", "combined_pa", "is_dome"]
        X = df_ml[features]
        self.model_spread = lgb.LGBMRegressor(n_estimators=120, learning_rate=0.035, max_depth=3, num_leaves=8, min_child_samples=15, random_state=42, verbose=-1)
        self.model_total = lgb.LGBMRegressor(n_estimators=120, learning_rate=0.035, max_depth=3, num_leaves=8, min_child_samples=15, random_state=42, verbose=-1)
        self.model_spread.fit(X, df_ml["actual_margin"])
        self.model_total.fit(X, df_ml["actual_total"])

        val_df = df_ml.tail(64).copy()
        if len(val_df) >= 20:
            hfa_pts = float(self.state.get("hfa_points", 1.85))
            ml_pred_spread = self.model_spread.predict(val_df[features])
            struct_pred_spread = (val_df["elo_diff"] / 25.0) + hfa_pts + (val_df["off_epa_diff"] + val_df["def_epa_diff"]) * 12.0

            best_w = 0.72
            best_mae = 999.0
            for w in np.linspace(0.70, 0.85, 7):
                blend = w * struct_pred_spread + (1 - w) * ml_pred_spread
                mae = mean_absolute_error(val_df["actual_margin"], blend)
                if mae < best_mae:
                    best_mae = mae
                    best_w = round(float(w), 2)

            residuals_spread = val_df["actual_margin"] - (best_w * struct_pred_spread + (1 - best_w) * ml_pred_spread)
            ml_pred_total = self.model_total.predict(val_df[features])
            struct_pred_total = (val_df["combined_pf"] + val_df["combined_pa"]) / 2.0
            residuals_total = val_df["actual_total"] - (best_w * struct_pred_total + (1 - best_w) * ml_pred_total)

            v_num = float(self.state.get("version", "BLITZ-IA v2.5").split("v")[-1]) + 0.1
            self.state["version"] = f"BLITZ-IA v{v_num:.1f}"
            self.state["weight_structural"] = best_w
            self.state["weight_ml"] = round(1.0 - best_w, 2)
            self.state["spread_mae"] = round(float(best_mae), 2)
            self.state["total_mae"] = round(float(mean_absolute_error(val_df["actual_total"], ml_pred_total)), 2)
            self.state["std_spread"] = round(float(np.clip(np.std(residuals_spread), 12.2, 15.0)), 2)
            self.state["std_total"] = round(float(np.clip(np.std(residuals_total), 12.8, 15.8)), 2)
            self.state["last_calibrated"] = datetime.now(timezone.utc).isoformat()
            self.state.setdefault("calibration_log", []).append({
                "timestamp": self.state["last_calibrated"],
                "version": self.state["version"],
                "w_struct": self.state["weight_structural"],
                "w_ml": self.state["weight_ml"],
                "spread_mae": self.state["spread_mae"],
            })
            self.state["calibration_log"] = self.state["calibration_log"][-15:]
            self._save_state()

    def _is_chronic_injury(self, item: dict, threshold_days: int = 14) -> bool:
        date_str = item.get("date")
        if not date_str:
            return False
        try:
            inj_dt = datetime.fromisoformat(str(date_str).replace("Z", "+00:00"))
            days_out = (datetime.now(timezone.utc) - inj_dt).days
            return days_out > threshold_days
        except Exception:
            return False

    def _parse_injury_item(self, item: dict, pos_war: dict, starter_qb: str = "", team_abbr: str = "") -> dict | None:
        status = str(item.get("status", "Questionable"))
        status_low = status.lower()
        if any(k in status_low for k in ["injured reserve", "ir", "pup"]):
            return None
        if not any(k in status_low for k in ["out", "doubtful", "questionable", "suspension"]):
            return None

        athlete = item.get("athlete", {})
        pos = athlete.get("position", {}).get("abbreviation", "UNK") if isinstance(athlete.get("position"), dict) else "UNK"
        name = athlete.get("displayName") or athlete.get("fullName") or "Jugador"

        ath_id = str(athlete.get("id", "") or "")
        if not ath_id and isinstance(athlete.get("links"), list):
            for lnk in athlete["links"]:
                href = str(lnk.get("href", ""))
                if "/id/" in href:
                    ath_id = href.split("/id/")[1].split("/")[0]
                    break
        hs_obj = athlete.get("headshot", {})
        headshot = hs_obj.get("href", "") if isinstance(hs_obj, dict) else (
            f"https://a.espncdn.com/i/headshots/nfl/players/full/{ath_id}.png" if ath_id else ""
        )

        team_imp = self.player_impact_map.get(team_abbr, {})
        name_low = name.strip().lower()
        real_base = team_imp.get(name_low)
        if real_base is None and name_low:
            last_name = name_low.split()[-1]
            matches = [v for k, v in team_imp.items() if last_name and k.endswith(last_name)]
            if matches:
                real_base = matches[0]

        if real_base is not None:
            base = real_base
        elif pos == "QB":
            last_name = name.split()[-1].lower() if name else ""
            is_starter = bool(starter_qb and last_name and last_name in starter_qb.lower())
            base = 3.2 if is_starter else 0.20
        else:
            base = pos_war.get(pos, 0.25)

        if any(k in status_low for k in ["out", "suspension"]):
            mult = 1.0
        elif "doubtful" in status_low:
            mult = 0.60
        else:
            mult = 0.20

        impact = round(base * mult, 2)
        chronic = self._is_chronic_injury(item, threshold_days=14)
        if chronic:
            impact = round(impact * 0.20, 2)

        return {
            "player": name,
            "player_id": ath_id,
            "headshot": headshot,
            "pos": pos,
            "status": status,
            "chronic": chronic,
            "impact_pts": impact,
        }

    def fetch_injuries_and_news(self):
        pos_war = {
            "QB": 3.2, "WR": 0.75, "LT": 0.9, "OT": 0.85, "RT": 0.8, "G": 0.55, "C": 0.6,
            "EDGE": 1.0, "DE": 0.9, "DT": 0.7, "CB": 0.9, "S": 0.7, "LB": 0.7, "RB": 0.5, "TE": 0.5
        }
        inj_map = {t: [] for t in NFL_TEAMS}
        name_to_abbr = {v[0].lower(): k for k, v in NFL_TEAMS.items()}

        try:
            r = self.http.get("https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries", timeout=8)
            for block in r.json().get("injuries", []):
                raw_abbr = block.get("team", {}).get("abbreviation", "") or block.get("abbreviation", "")
                if not raw_abbr:
                    t_name = str(block.get("displayName", "") or block.get("team", {}).get("displayName", "")).lower()
                    raw_abbr = name_to_abbr.get(t_name, "")
                abbr = norm_abbr(raw_abbr)
                starter_qb = self.team_stats.get(abbr, {}).get("qb_name", "")

                for item in block.get("injuries", []):
                    athlete = item.get("athlete", {})
                    item_abbr = abbr
                    if not item_abbr:
                        a_team = athlete.get("team", {})
                        item_abbr = norm_abbr(a_team.get("abbreviation", ""))
                    if item_abbr not in inj_map:
                        continue
                    s_qb = self.team_stats.get(item_abbr, {}).get("qb_name", starter_qb)
                    parsed = self._parse_injury_item(item, pos_war, s_qb, team_abbr=item_abbr)
                    if parsed:
                        inj_map[item_abbr].append(parsed)
        except Exception as e:
            print(f"[WARN] ESPN NFL Injuries Global: {e}")

        espn_slug = {"WAS": "wsh", "LAR": "lar"}
        for abbr in NFL_TEAMS:
            if inj_map[abbr]:
                inj_map[abbr].sort(key=lambda x: x["impact_pts"], reverse=True)
                continue
            try:
                slug = espn_slug.get(abbr, abbr.lower())
                s_qb = self.team_stats.get(abbr, {}).get("qb_name", "")
                r_tm = self.http.get(f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams/{slug}/roster", timeout=6)
                for grp in r_tm.json().get("athletes", []):
                    items = grp.get("items", []) if isinstance(grp, dict) else [grp]
                    for ath in items:
                        for inj in ath.get("injuries", []):
                            inj_copy = dict(inj)
                            inj_copy["athlete"] = ath
                            parsed = self._parse_injury_item(inj_copy, pos_war, s_qb, team_abbr=abbr)
                            if parsed:
                                inj_map[abbr].append(parsed)
                inj_map[abbr].sort(key=lambda x: x["impact_pts"], reverse=True)
            except Exception:
                pass

        self.injuries = inj_map

        try:
            r_news = self.http.get("https://site.api.espn.com/apis/site/v2/sports/football/nfl/news?lang=es", timeout=8)
            articles = r_news.json().get("articles", [])[:12]
            self.news = [
                {
                    "headline": a.get("headline"),
                    "description": a.get("description"),
                    "published": a.get("published"),
                    "link": a.get("links", {}).get("web", {}).get("href", ""),
                }
                for a in articles
            ]
        except Exception as e:
            print(f"[WARN] ESPN News: {e}")

    def _compute_rest_profile(self, team_abbr: str, kickoff_iso: str = None) -> dict:
        ts = self.team_stats.get(team_abbr, {})
        last_gd = ts.get("last_gameday", "")
        if not last_gd:
            return {"rest_days": 7, "pts_adj": 0.0, "label": "Descanso estándar (7d)"}
        try:
            last_dt = datetime.strptime(last_gd[:10], "%Y-%m-%d").date()
            ref_dt = (
                datetime.fromisoformat(kickoff_iso.replace("Z", "+00:00")).date()
                if kickoff_iso
                else datetime.now(timezone(timedelta(hours=-6))).date()
            )
            days = (ref_dt - last_dt).days
            if days < 3 or days > 21:
                return {"rest_days": 7, "pts_adj": 0.0, "label": "Descanso estándar (7d)"}
            if days >= 10:
                return {"rest_days": days, "pts_adj": 1.35, "label": f"Descanso Extra ({days}d · Bye/TNF)"}
            if days <= 5:
                return {"rest_days": days, "pts_adj": -1.05, "label": f"Semana Corta ({days}d)"}
            return {"rest_days": days, "pts_adj": 0.0, "label": f"Descanso normal ({days}d)"}
        except Exception:
            return {"rest_days": 7, "pts_adj": 0.0, "label": "Descanso estándar (7d)"}

    def simulate_matchup(
        self,
        away_team: str,
        home_team: str,
        market_spread: float = None,
        market_total: float = None,
        custom_qb_adj_home: float = 0.0,
        custom_qb_adj_away: float = 0.0,
        seed_id: str = None,
        live_weather: dict = None,
        kickoff_iso: str = None,
    ):
        hs = self.team_stats.get(home_team)
        as_ = self.team_stats.get(away_team)
        if not hs or not as_:
            return None

        stadium_info = NFL_TEAMS[home_team]
        roof = stadium_info[3]
        temp_c = stadium_info[4]
        wind_kmh = stadium_info[5]
        condition_txt = "Despejado"
        weather_total_adj = 0.0

        if roof in ["Dome", "Retractable"]:
            condition_txt = "Domo Cerrado"
            wind_kmh = 0
        elif isinstance(live_weather, dict) and live_weather:
            try:
                temp_f = live_weather.get("temperature")
                if temp_f is not None:
                    temp_c = round((float(temp_f) - 32.0) * 5.0 / 9.0)
                disp = str(live_weather.get("displayValue", "")).lower()
                condition_txt = str(live_weather.get("displayValue", "Exterior"))

                if any(w in disp for w in ["snow", "blizzard", "nieve", "sleet"]):
                    weather_total_adj -= 3.8
                elif any(w in disp for w in ["heavy rain", "thunderstorm", "tormenta"]):
                    weather_total_adj -= 3.4
                elif any(w in disp for w in ["rain", "showers", "lluvia", "drizzle"]):
                    weather_total_adj -= 2.5

                if "wind" in disp or wind_kmh >= 26:
                    weather_total_adj -= 1.6
            except Exception:
                weather_total_adj = -1.2 if wind_kmh >= 24 else 0.0
        else:
            weather_total_adj = -1.2 if (roof == "Outdoor" and wind_kmh >= 24) else 0.0

        h_inj_list = self.injuries.get(home_team, [])
        a_inj_list = self.injuries.get(away_team, [])
        h_inj_pts = min(4.2, sum(x["impact_pts"] for x in h_inj_list[:5]) * 0.55)
        a_inj_pts = min(4.2, sum(x["impact_pts"] for x in a_inj_list[:5]) * 0.55)

        h_rest = self._compute_rest_profile(home_team, kickoff_iso)
        a_rest = self._compute_rest_profile(away_team, kickoff_iso)

        # Motivación / implicación de Playoffs (Eliminado / Comodín / Clasificado · Rotación)
        h_mot = compute_playoff_motivation(self.team_stats, "nfl", home_team)
        a_mot = compute_playoff_motivation(self.team_stats, "nfl", away_team)
        mot_diff = float(h_mot["pts_adj"]) - float(a_mot["pts_adj"])

        h_pass_share = float(hs.get("pass_rate", 57.5)) / 100.0
        a_pass_share = float(as_.get("pass_rate", 57.5)) / 100.0

        h_pass_edge = (hs.get("off_pass_epa", hs["off_epa"]) - as_.get("def_pass_epa", as_["def_epa"])) * h_pass_share
        h_rush_edge = (hs.get("off_rush_epa", hs["off_epa"]) - as_.get("def_rush_epa", as_["def_epa"])) * (1.0 - h_pass_share)

        a_pass_edge = (as_.get("off_pass_epa", as_["off_epa"]) - hs.get("def_pass_epa", hs["def_epa"])) * a_pass_share
        a_rush_edge = (as_.get("off_rush_epa", as_["off_epa"]) - hs.get("def_rush_epa", hs["def_epa"])) * (1.0 - a_pass_share)

        splits_margin = ((h_pass_edge + h_rush_edge) - (a_pass_edge + a_rush_edge)) * 22.0
        pass_clock_adj = float(np.clip((h_pass_edge + a_pass_edge) * 14.0, -2.4, 2.4))

        hfa_pts = float(self.state.get("hfa_points", 1.85))
        epa_margin = ((hs["off_epa"] - as_["def_epa"]) - (as_["off_epa"] - hs["def_epa"])) * 24.0
        elo_margin = (hs["elo"] - as_["elo"]) / 25.0
        qb_margin = (hs["qb_epa"] - as_["qb_epa"]) * 12.0
        form_margin = (hs["l4_margin"] - as_["l4_margin"]) * 0.15

        struct_margin = (
            (0.42 * elo_margin)
            + (0.22 * epa_margin)
            + (0.16 * splits_margin)
            + (0.12 * qb_margin)
            + (0.08 * form_margin)
            + hfa_pts
            + h_rest["pts_adj"]
            - a_rest["pts_adj"]
            + mot_diff
            - h_inj_pts
            + a_inj_pts
            + custom_qb_adj_home
            - custom_qb_adj_away
        )
        struct_total = (
            ((hs["pf_pg"] + as_["pa_pg"]) / 2.0)
            + ((as_["pf_pg"] + hs["pa_pg"]) / 2.0)
            + weather_total_adj
            + pass_clock_adj
            + (h_rest["pts_adj"] + a_rest["pts_adj"]) * 0.4
            - (h_inj_pts + a_inj_pts) * 0.25
            + custom_qb_adj_home
            + custom_qb_adj_away
        )

        if self.model_spread is not None and self.model_total is not None:
            X_pred = pd.DataFrame([{
                "elo_diff": hs["elo"] - as_["elo"],
                "off_epa_diff": hs["off_epa"] - as_["off_epa"],
                "def_epa_diff": as_["def_epa"] - hs["def_epa"],
                "qb_epa_diff": hs["qb_epa"] - as_["qb_epa"],
                "combined_pf": hs["pf_pg"] + as_["pf_pg"],
                "combined_pa": hs["pa_pg"] + as_["pa_pg"],
                "is_dome": 1 if roof in ["Dome", "Retractable"] else 0,
            }])
            ml_margin = (
                float(self.model_spread.predict(X_pred)[0])
                + (splits_margin * 0.25)
                + h_rest["pts_adj"]
                - a_rest["pts_adj"]
                + mot_diff
                - h_inj_pts
                + a_inj_pts
                + custom_qb_adj_home
                - custom_qb_adj_away
            )
            ml_total = (
                float(self.model_total.predict(X_pred)[0])
                + weather_total_adj
                + (pass_clock_adj * 0.5)
                - (h_inj_pts + a_inj_pts) * 0.25
                + custom_qb_adj_home
                + custom_qb_adj_away
            )
        else:
            ml_margin = struct_margin
            ml_total = struct_total

        w_s = max(0.70, float(self.state.get("weight_structural", 0.72)))
        w_m = round(1.0 - w_s, 2)
        raw_margin = (w_s * struct_margin) + (w_m * ml_margin)
        raw_total = (w_s * struct_total) + (w_m * ml_total)

        if market_spread is not None:
            proj_margin = (0.65 * raw_margin) + (0.35 * (-float(market_spread)))
        else:
            proj_margin = raw_margin

        if market_total is not None:
            proj_total = (0.45 * raw_total) + (0.55 * float(market_total))
        else:
            proj_total = raw_total

        proj_home_pts = round((proj_total + proj_margin) / 2.0, 1)
        proj_away_pts = round((proj_total - proj_margin) / 2.0, 1)

        rng = np.random.default_rng(abs(hash(seed_id)) % (2**32) if seed_id else None)
        sim_margins = rng.normal(loc=proj_margin, scale=float(self.state.get("std_spread", 13.4)), size=25000)
        sim_totals = rng.normal(loc=proj_total, scale=float(self.state.get("std_total", 13.8)), size=25000)

        adjusted_margins = []
        for m in sim_margins:
            rm = round(m)
            if abs(rm) in [2, 4] and rng.random() < 0.16:
                rm = 3 if rm > 0 else -3
            elif abs(rm) in [6, 8] and rng.random() < 0.14:
                rm = 7 if rm > 0 else -7
            adjusted_margins.append(rm)
        adjusted_margins = np.array(adjusted_margins)

        prob_home_win = float(np.mean(adjusted_margins > 0))
        prob_away_win = float(np.mean(adjusted_margins < 0))

        est_spread = -round((elo_margin + hfa_pts) * 2) / 2.0
        est_total = round(((hs["pf_pg"] + hs["pa_pg"] + as_["pf_pg"] + as_["pa_pg"]) / 2.0 + weather_total_adj) * 2) / 2.0

        line_spread = float(market_spread) if market_spread is not None else est_spread
        line_total = float(market_total) if market_total is not None else est_total

        prob_home_cover = float(np.mean((adjusted_margins + line_spread) > 0))
        prob_away_cover = float(np.mean((adjusted_margins + line_spread) < 0))
        prob_home_teaser = float(np.mean((adjusted_margins + line_spread + 6.5) > 0))
        prob_away_teaser = float(np.mean((-adjusted_margins - line_spread + 6.5) > 0))
        prob_over = float(np.mean(sim_totals > line_total))
        prob_under = float(np.mean(sim_totals < line_total))

        sim_h_scores = np.maximum(0, np.round((sim_totals + adjusted_margins) / 2.0)).astype(int)
        sim_a_scores = np.maximum(0, np.round((sim_totals - adjusted_margins) / 2.0)).astype(int)
        score_pairs = [f"{h}-{a}" for h, a in zip(sim_h_scores, sim_a_scores)]
        vc = pd.Series(score_pairs).value_counts().head(8)
        top_scores = [{"score": k, "pct": round((v / 25000) * 100, 2)} for k, v in vc.items()]

        return {
            "away_team": away_team,
            "home_team": home_team,
            "proj_home_score": proj_home_pts,
            "proj_away_score": proj_away_pts,
            "fair_spread_home": round(-proj_margin, 1),
            "proj_total": round(proj_total, 1),
            "market_spread": line_spread,
            "market_total": line_total,
            "prob_home_win": round(prob_home_win * 100, 2),
            "prob_away_win": round(prob_away_win * 100, 2),
            "prob_home_cover": round(prob_home_cover * 100, 2),
            "prob_away_cover": round(prob_away_cover * 100, 2),
            "prob_home_teaser": round(prob_home_teaser * 100, 2),
            "prob_away_teaser": round(prob_away_teaser * 100, 2),
            "prob_over": round(prob_over * 100, 2),
            "prob_under": round(prob_under * 100, 2),
            "home_rest": h_rest,
            "away_rest": a_rest,
            "home_motivation": h_mot,
            "away_motivation": a_mot,
            "splits": {
                "home_pass_epa": hs.get("off_pass_epa", hs["off_epa"]),
                "home_rush_epa": hs.get("off_rush_epa", hs["off_epa"]),
                "home_pass_rate": hs.get("pass_rate", 57.5),
                "away_pass_epa": as_.get("off_pass_epa", as_["off_epa"]),
                "away_rush_epa": as_.get("off_rush_epa", as_["off_epa"]),
                "away_pass_rate": as_.get("pass_rate", 57.5),
            },
            "home_injury_pts": round(h_inj_pts, 1),
            "away_injury_pts": round(a_inj_pts, 1),
            "home_injuries_top": [
                f"{x['player']} ({x['pos']} · {x['status']}{' · Crónica' if x.get('chronic') else ''})"
                for x in h_inj_list[:5]
            ],
            "away_injuries_top": [
                f"{x['player']} ({x['pos']} · {x['status']}{' · Crónica' if x.get('chronic') else ''})"
                for x in a_inj_list[:5]
            ],
            "home_last5": hs.get("last5", []),
            "away_last5": as_.get("last5", []),
            "weather": {"roof": roof, "temp_c": temp_c, "wind_kmh": wind_kmh, "condition": condition_txt},
            "key_numbers": {
                "margin_3_pct": round(float(np.mean(np.abs(adjusted_margins) == 3)) * 100, 1),
                "margin_7_pct": round(float(np.mean(np.abs(adjusted_margins) == 7)) * 100, 1),
            },
            "top_scores": top_scores,
            "edge_spread": round(abs(-proj_margin - line_spread), 1),
            "edge_total": round(abs(proj_total - line_total), 1),
            "_sim_margins_mean": float(proj_margin),
            "_sim_margins_std": float(self.state.get("std_spread", 13.4)),
            "_sim_totals_mean": float(proj_total),
            "_sim_totals_std": float(self.state.get("std_total", 13.8)),
        }

    def _select_best_pick(self, sim: dict, away: str, home: str):
        sp_h = float(sim["market_spread"])
        sp_a = -sp_h
        tot_line = float(sim["market_total"])

        m_mu = float(sim.get("_sim_margins_mean", (sim["proj_home_score"] - sim["proj_away_score"])))
        m_sd = float(sim.get("_sim_margins_std", 13.4))
        t_mu = float(sim.get("_sim_totals_mean", sim["proj_total"]))
        t_sd = float(sim.get("_sim_totals_std", 13.8))
        is_dome = sim.get("weather", {}).get("roof") in ["Dome", "Retractable"]

        def p_home_sp(line_val: float) -> float:
            return round((1.0 - _normal_cdf((-line_val - m_mu) / m_sd)) * 100.0, 2)

        def p_away_sp(line_val: float) -> float:
            return round(_normal_cdf((line_val - m_mu) / m_sd) * 100.0, 2)

        def p_over_tot(line_val: float) -> float:
            return round((1.0 - _normal_cdf((line_val - t_mu) / t_sd)) * 100.0, 2)

        def p_under_tot(line_val: float) -> float:
            return round(_normal_cdf((line_val - t_mu) / t_sd) * 100.0, 2)

        def calc_ev(prob_pct, dec_odds, fallback_imp=52.38):
            if dec_odds and dec_odds > 1.01:
                return round(((prob_pct / 100.0) * dec_odds - 1.0) * 100.0, 2)
            return round(prob_pct - fallback_imp, 2)

        def alt_odds(base_odds: float, cushion_pts: float) -> float:
            base = base_odds or 1.91
            return round(max(1.47, base - (cushion_pts * 0.11)), 2)

        sp_h_odds = sim.get("spread_home_odds") or 1.91
        sp_a_odds = sim.get("spread_away_odds") or 1.91
        ov_odds = sim.get("over_odds") or 1.91
        un_odds = sim.get("under_odds") or 1.91
        ml_h_odds = sim.get("ml_home_odds")
        ml_a_odds = sim.get("ml_away_odds")
        ml_imp_h = min(88.0, max(12.0, 50.0 - sp_h * 3.1))

        # 1) MONEYLINE: cuota >= 1.50 y probabilidad >= 52% para evitar sorpresas arriesgadas
        ml_cands = []
        if ml_h_odds and float(ml_h_odds) >= 1.50 and sim["prob_home_win"] >= 52.0:
            ml_cands.append({
                "market": "ML", "side": home, "label": f"{home} gana (ML)",
                "prob": sim["prob_home_win"], "odds": float(ml_h_odds),
                "edge": calc_ev(sim["prob_home_win"], float(ml_h_odds), ml_imp_h),
            })
        if ml_a_odds and float(ml_a_odds) >= 1.50 and sim["prob_away_win"] >= 52.0:
            ml_cands.append({
                "market": "ML", "side": away, "label": f"{away} gana (ML)",
                "prob": sim["prob_away_win"], "odds": float(ml_a_odds),
                "edge": calc_ev(sim["prob_away_win"], float(ml_a_odds), 100.0 - ml_imp_h),
            })

        # 2) SPREADS: evaluar AMBOS LADOS (favorito y underdog) con colchón de hasta +3.0 pts
        sp_cands = []
        base_h_hook = _to_hook_half(sp_h, push_up=True)
        base_a_hook = _to_hook_half(sp_a, push_up=True)

        for delta in [0.0, 1.0, 2.0, 3.0]:
            # Lado LOCAL (ej. DET -7 -> -4.5 o NYG +7 -> +9.5)
            lh = round(base_h_hook + delta, 1)
            is_base_h = delta == 0.0 and abs(lh - sp_h) < 1e-6
            oh = sp_h_odds if is_base_h else alt_odds(sp_h_odds, abs(lh - sp_h))
            ph = p_home_sp(lh)
            if oh >= 1.50:
                sp_cands.append({
                    "market": "SPREAD", "side": home, "line": lh,
                    "label": f"{home} {lh:+g} (Spread{'' if is_base_h else ' Alt'})",
                    "prob": ph, "odds": oh, "edge": calc_ev(ph, oh),
                })

            # Lado VISITA (ej. BUF -13.5 -> -10.5 o MIA +13.5 -> +16.5)
            la = round(base_a_hook + delta, 1)
            is_base_a = delta == 0.0 and abs(la - sp_a) < 1e-6
            oa = sp_a_odds if is_base_a else alt_odds(sp_a_odds, abs(la - sp_a))
            pa = p_away_sp(la)
            if oa >= 1.50:
                sp_cands.append({
                    "market": "SPREAD", "side": away, "line": la,
                    "label": f"{away} {la:+g} (Spread{'' if is_base_a else ' Alt'})",
                    "prob": pa, "odds": oa, "edge": calc_ev(pa, oa),
                })

        # 3) TOTALES: evaluar Over y Under (incluyendo Alt) con filtro equilibrado
        tot_cands = []
        base_ov = _to_hook_half(tot_line, push_up=False)
        base_un = _to_hook_half(tot_line, push_up=True)
        min_tot_prob = 60.0 if tot_line <= 42.5 else 58.0

        for delta in [0.0, 2.0]:
            l_ov = round(base_ov - delta, 1)
            is_base_ov = delta == 0.0 and abs(l_ov - tot_line) < 1e-6
            o_ov = ov_odds if is_base_ov else alt_odds(ov_odds, abs(tot_line - l_ov))
            pov = p_over_tot(l_ov)
            if o_ov >= 1.50 and pov >= min_tot_prob:
                tot_cands.append({
                    "market": "TOTAL", "side": "OVER", "line": l_ov,
                    "label": f"Over {l_ov} Pts{'' if is_base_ov else ' Alt'}",
                    "prob": pov, "odds": o_ov, "edge": calc_ev(pov, o_ov),
                })

            l_un = round(base_un + delta, 1)
            is_base_un = delta == 0.0 and abs(l_un - tot_line) < 1e-6
            o_un = un_odds if is_base_un else alt_odds(un_odds, abs(l_un - tot_line))
            pun = p_under_tot(l_un)
            if o_un >= 1.50 and pun >= min_tot_prob:
                tot_cands.append({
                    "market": "TOTAL", "side": "UNDER", "line": l_un,
                    "label": f"Under {l_un} Pts{'' if is_base_un else ' Alt'}",
                    "prob": pun, "odds": o_un, "edge": calc_ev(pun, o_un),
                })

        # ---- EVALUACIÓN EQUILIBRADA (NFL: Prob >= 58%, EV 2.5%–18%, cuota >= 1.50) ----
        # Detectar si la línea original del casino es un número entero cerrado (ej. -3, +7, 40, 42)
        sp_is_integer = abs(sp_h - round(sp_h)) < 1e-6
        tot_is_integer = abs(tot_line - round(tot_line)) < 1e-6

        def balanced_score(c: dict) -> float:
            # Penalización de -2.0 solo en Totales al aire libre (0.0 en domo/techo retráctil)
            total_pen = (0.0 if is_dome else 2.0) if c["market"] == "TOTAL" else 0.0

            # Bono de +1.5 al Alt SOLO si la línea original del mercado es un entero cerrado (riesgo de push / número clave)
            is_alt = "Alt" in c.get("label", "")
            alt_bonus = 0.0
            if is_alt and c["market"] == "SPREAD" and sp_is_integer:
                alt_bonus = 1.5
            elif is_alt and c["market"] == "TOTAL" and tot_is_integer:
                alt_bonus = 1.5

            return (c["prob"] * 0.65) + (c["edge"] * 1.8) + alt_bonus - total_pen

        all_cands = ml_cands + sp_cands + tot_cands

        # 1) Nivel Ideal: Prob >= 58.0%, EV entre +2.5% y +18.0% (evita EV irreales), cuota >= 1.50
        ideal_cands = [
            c for c in all_cands
            if c["prob"] >= 58.0
            and 2.5 <= c["edge"] <= 18.0
            and float(c.get("odds", 0.0)) >= 1.50
        ]
        if ideal_cands:
            return max(ideal_cands, key=balanced_score)

        # 2) Respaldo de seguridad si ningún mercado llega a +2.5% EV exacto
        safe_fallback = [
            c for c in all_cands
            if c["prob"] >= 55.0
            and float(c.get("odds", 0.0)) >= 1.50
        ]
        if safe_fallback:
            return max(safe_fallback, key=balanced_score)

        # 3) Último recurso (mayor probabilidad con cuota jugable)
        if all_cands:
            return max(all_cands, key=lambda c: c["prob"])

        return {
            "market": "SPREAD", "side": home, "line": base_h_hook,
            "label": f"{home} {base_h_hook:+g} (Spread)",
            "prob": p_home_sp(base_h_hook), "odds": sp_h_odds,
            "edge": calc_ev(p_home_sp(base_h_hook), sp_h_odds),
        }

    def _eval_pick_outcome(self, pick: dict, status: str, h_score: int, a_score: int, sim: dict, h_abbr: str):
        if status != "post":
            return "PENDING"
        margin = h_score - a_score
        if pick["market"] == "SPREAD":
            line = float(pick.get("line", sim["market_spread"]))
            res = (margin + line) if pick["side"] == h_abbr else (-margin + line)
            return "WIN" if res > 0 else ("PUSH" if res == 0 else "LOSS")
        elif pick["market"] == "TOTAL":
            tot = h_score + a_score
            line = float(pick.get("line", sim["market_total"]))
            diff = (tot - line) if pick["side"] == "OVER" else (line - tot)
            return "WIN" if diff > 0 else ("PUSH" if diff == 0 else "LOSS")
        else:
            if h_score == a_score:
                return "PUSH"
            won = (h_score > a_score) if pick["side"] == h_abbr else (a_score > h_score)
            return "WIN" if won else "LOSS"

    def _is_weekend_game(self, kickoff_iso: str) -> bool:
        try:
            tz_mx = timezone(timedelta(hours=-6))
            ko_mx = datetime.fromisoformat(kickoff_iso.replace("Z", "+00:00")).astimezone(tz_mx)
            return ko_mx.weekday() in (5, 6)
        except Exception:
            return True

    def _score_parlay_leg(self, game: dict) -> float:
        bp = game["best_pick"]
        sim = game.get("simulation", {})
        prob = float(bp.get("prob", 50.0))
        edge = float(bp.get("edge", 0.0))

        score = (prob * 0.75) + (max(edge, 0.0) * 1.5)

        h_inj = float(sim.get("home_injury_pts", 0.0))
        a_inj = float(sim.get("away_injury_pts", 0.0))
        side = bp.get("side", "")
        if (side == game.get("home_team") and h_inj >= 2.5) or (
            side == game.get("away_team") and a_inj >= 2.5
        ):
            score -= 2.0

        return round(score, 2)

    def _build_week_parlays(self, games_list: list, week_num: int):
        if not games_list:
            return {"confiable": None, "arriesgado": None}

        weekend_games = [g for g in games_list if self._is_weekend_game(g.get("kickoff", ""))]
        pool_games = weekend_games if weekend_games else games_list
        eligible = [g for g in pool_games if float(g["best_pick"].get("prob", 0.0)) >= 58.0]
        if len(eligible) < 2:
            return {"confiable": None, "arriesgado": None}

        scored = sorted(eligible, key=self._score_parlay_leg, reverse=True)
        target_safe = 3 if len(scored) >= 3 else 2
        safe_games = scored[:target_safe]

        risky_games = []
        if len(scored) >= 4:
            max_risky = 5 if len(scored) == 5 else 7
            risky_games = scored[: min(max_risky, len(scored))]

        def to_legs(g_list):
            return [
                {
                    "game_id": g["game_id"],
                    "matchup": f"{g['home_team']} vs {g['away_team']}",
                    "home_team": g["home_team"],
                    "away_team": g["away_team"],
                    "home_logo": g["home_logo"],
                    "away_logo": g["away_logo"],
                    "kickoff": g["kickoff"],
                    "pick_label": g["best_pick"]["label"],
                    "prob": g["best_pick"]["prob"],
                    "status": g["audit_status"],
                    "final_score": f"{g['home_score']}-{g['away_score']}" if g["status"] == "post" else "",
                }
                for g in g_list
            ]

        return {
            "confiable": self._summarize_parlay(f"PARLAY BLITZ-IA CONFIABLE (S{week_num})", to_legs(safe_games)) if len(safe_games) >= 2 else None,
            "arriesgado": self._summarize_parlay(f"PARLAY BLITZ-IA ARRIESGADO (S{week_num})", to_legs(risky_games)) if risky_games else None,
        }

    def _summarize_parlay(self, name: str, legs: list):
        if not legs:
            return None
        comb_prob = 1.0
        for l in legs:
            comb_prob *= l["prob"] / 100.0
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
        hits = sum(1 for s in statuses if s == "WIN")
        return {
            "name": name,
            "count": len(legs),
            "combined_prob": comb_pct,
            "fair_decimal": fair_dec,
            "fair_american": fair_amer,
            "status": ticket_status,
            "hits": f"{hits}/{len(legs)}",
            "legs": legs,
        }

    def _should_lock_nfl_game(self, ko_mx: datetime, now_mx: datetime, sat_first_ko: datetime = None) -> bool:
        """
        Regla estricta CDMX:
        - Domingo (wd == 6): se sella el SÁBADO a las 8:00 PM (20:00) CDMX.
        - Lunes, Jueves, Viernes y Sábado: se sellan 4 horas antes de su kickoff.
        """
        wd = ko_mx.weekday()
        if wd == 6:
            sat_date = (ko_mx - timedelta(days=1)).date()
            lock_dt = datetime(sat_date.year, sat_date.month, sat_date.day, 20, 0, tzinfo=ko_mx.tzinfo)
            return now_mx >= lock_dt
        return now_mx >= (ko_mx - timedelta(hours=4))

    def _fetch_espn_week(self, week_num: int):
        url = f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?seasontype=2&week={week_num}"
        r = self.http.get(url, timeout=10)
        events = r.json().get("events", [])
        pre_events = [e for e in events if e["competitions"][0]["status"]["type"]["state"] == "pre"]
        odds_api_map = self.odds_provider.get_sport_odds_map("nfl", has_upcoming_games=len(pre_events) > 0)

        tz_mx = timezone(timedelta(hours=-6))
        now_mx = datetime.now(tz_mx)

        out = []
        vault_dirty = False
        for ev in events:
            gid = str(ev["id"])
            comp = ev["competitions"][0]
            status_type = comp["status"]["type"]["state"]
            status_detail = comp["status"]["type"]["shortDetail"]
            home_c = next(c for c in comp["competitors"] if c["homeAway"] == "home")
            away_c = next(c for c in comp["competitors"] if c["homeAway"] == "away")
            h_abbr = norm_abbr(home_c["team"]["abbreviation"])
            a_abbr = norm_abbr(away_c["team"]["abbreviation"])
            h_score = int(home_c.get("score", 0) or 0)
            a_score = int(away_c.get("score", 0) or 0)

            try:
                ko_mx = datetime.fromisoformat(ev["date"].replace("Z", "+00:00")).astimezone(tz_mx)
            except Exception:
                ko_mx = now_mx
            should_lock_game = self._should_lock_nfl_game(ko_mx, now_mx)

            locked = self.vault.get_game("nfl", gid, f"{h_abbr}_{a_abbr}")

            if status_type in ["in", "post"]:
                if locked:
                    sim = locked["simulation"]
                    best_pick = locked["best_pick"]
                    if not sim.get("lock_hash"):
                        seal = build_lock_seal(gid, best_pick["label"], best_pick["prob"])
                        sim.update({"is_locked": True, **seal})
                    if "weather" not in sim:
                        st_inf = NFL_TEAMS.get(h_abbr, ("", "", "", "Outdoor", 15, 10))
                        sim["weather"] = {"roof": st_inf[3], "temp_c": st_inf[4], "wind_kmh": st_inf[5], "condition": "Registrado"}
                else:
                    live_w = ev.get("weather") or comp.get("weather")
                    sim = self.simulate_matchup(a_abbr, h_abbr, seed_id=gid, live_weather=live_w, kickoff_iso=ev["date"])
                    if not sim:
                        continue
                    best_pick = self._select_best_pick(sim, a_abbr, h_abbr)
                    seal = build_lock_seal(gid, best_pick["label"], best_pick["prob"])
                    sim.update({"odds_source": "Modelo NFL (Reconstruido)", "is_locked": True, **seal})
                    self.vault.save_game("nfl", gid, {"simulation": sim, "best_pick": best_pick}, flush=False)
                    vault_dirty = True
            else:
                if locked and should_lock_game and "Reconstruido" not in locked.get("simulation", {}).get("odds_source", ""):
                    sim = locked["simulation"]
                    best_pick = locked["best_pick"]
                    if not sim.get("lock_hash"):
                        seal = build_lock_seal(gid, best_pick["label"], best_pick["prob"])
                        sim.update({"is_locked": True, **seal})
                else:
                    espn_fb = OddsProvider.extract_espn_fallback(comp, "nfl")
                    api_q = odds_api_map.get(f"{a_abbr}_{h_abbr}", {})

                    mkt_spread = api_q.get("spread_line") if api_q.get("spread_line") is not None else espn_fb["spread_line"]
                    mkt_total = api_q.get("total_line") if api_q.get("total_line") is not None else espn_fb["total_line"]
                    live_w = ev.get("weather") or comp.get("weather")

                    sim = self.simulate_matchup(
                        a_abbr,
                        h_abbr,
                        market_spread=mkt_spread,
                        market_total=mkt_total,
                        seed_id=gid,
                        live_weather=live_w,
                        kickoff_iso=ev["date"],
                    )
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
                        "is_locked": should_lock_game,
                    })
                    best_pick = self._select_best_pick(sim, a_abbr, h_abbr)

                    if should_lock_game:
                        seal = build_lock_seal(gid, best_pick["label"], best_pick["prob"])
                        sim.update(seal)
                        self.vault.save_game("nfl", gid, {"simulation": sim, "best_pick": best_pick}, flush=False)
                        vault_dirty = True

            sim["home_last5"] = self.team_stats.get(h_abbr, {}).get("last5", sim.get("home_last5", []))
            sim["away_last5"] = self.team_stats.get(a_abbr, {}).get("last5", sim.get("away_last5", []))

            sim_clean = {k: v for k, v in sim.items() if not k.startswith("_")}
            audit_status = self._eval_pick_outcome(best_pick, status_type, h_score, a_score, sim, h_abbr)
            out.append({
                "game_id": gid,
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
                "simulation": sim_clean,
                "best_pick": best_pick,
                "audit_status": audit_status,
            })

        if vault_dirty:
            self.vault.flush()
        out.sort(key=lambda g: g.get("kickoff", ""))
        return out

    def sync_live_schedule_and_audit(self):
        try:
            self.vault.reload()
            r_curr = self.http.get("https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard", timeout=8)
            curr_week = int(r_curr.json().get("week", {}).get("number", 14))
            curr_games = self._fetch_espn_week(curr_week)

            if curr_games and all(g["status"] == "post" for g in curr_games) and curr_week < 18:
                self.vault.save_period_snapshot("nfl", str(curr_week), {
                    "week": curr_week,
                    "label": "AUDITADA (FINALIZADA)",
                    "games": curr_games,
                    "parlays": self._build_week_parlays(curr_games, curr_week),
                })
                curr_week += 1
                curr_games = self._fetch_espn_week(curr_week)

            self.upcoming_predictions = [g for g in curr_games if g["status"] != "post"] or curr_games
            self.upcoming_parlays = self._build_week_parlays(self.upcoming_predictions, curr_week)

            if curr_games and all(g["status"] == "post" for g in curr_games):
                self.vault.save_period_snapshot("nfl", str(curr_week), {
                    "week": curr_week,
                    "label": "AUDITADA (FINALIZADA)",
                    "games": curr_games,
                    "parlays": self._build_week_parlays(curr_games, curr_week),
                })

            if curr_week - 1 >= 1:
                prev_games = self._fetch_espn_week(curr_week - 1)
                if prev_games:
                    self.vault.save_period_snapshot("nfl", str(curr_week - 1), {
                        "week": curr_week - 1,
                        "label": "AUDITADA (FINALIZADA)",
                        "games": prev_games,
                        "parlays": self._build_week_parlays(prev_games, curr_week - 1),
                    })

            saved_weeks = self.vault.get_all_periods("nfl")
            past_weeks = []
            for w_key in sorted(saved_weeks.keys(), key=lambda x: int(x), reverse=True):
                if int(w_key) >= curr_week:
                    continue
                blk = saved_weeks[w_key]
                past_weeks.append({
                    "week": blk["week"],
                    "label": "AUDITADA (FINALIZADA)",
                    "games": blk["games"],
                    "parlays": blk["parlays"],
                })

            active_weeks = [{
                "week": curr_week,
                "label": "EN CURSO",
                "games": curr_games,
                "parlays": self._build_week_parlays(curr_games, curr_week),
            }]

            self.audit_weeks = past_weeks + active_weeks
        except Exception as e:
            print(f"[WARN] ESPN Schedule Sync: {e}")

    def run_full_pipeline(self):
        completed = self.fetch_historical_and_elo()
        self.compute_team_efficiency(completed)
        self.train_and_recalibrate(completed)
        self.fetch_injuries_and_news()
        self.sync_live_schedule_and_audit()
