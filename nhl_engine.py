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

ESPN_NHL_SLUGS = {
    "LAK": "la", "NJD": "nj", "SJS": "sj", "TBL": "tb", "UTA": "utah"
}


def norm_nhl(abbr: str) -> str:
    mapping = {"LA": "LAK", "NJ": "NJD", "SJ": "SJS", "TB": "TBL", "UTAH": "UTA", "ARI": "UTA"}
    return mapping.get(str(abbr).upper(), str(abbr).upper())


def _to_hook_half(val: float, push_up: bool = True) -> float:
    """Convierte un número entero (ej. 6) en medio punto (.5) para evitar PUSH."""
    if abs(val - round(val)) < 1e-6:
        return round(val + (0.5 if push_up else -0.5), 1)
    return round(val, 1)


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


class FrostEngine:
    def __init__(self):
        self.state = self._load_json(NHL_STATE_FILE, {
            "version": "FROST-IA v2.5",
            "weight_poisson": 0.72,
            "weight_ml": 0.28,
            "goals_mae": 1.65,
            "home_ice_adv": 0.18,
            "total_mae": 1.80,
            "last_calibrated": datetime.now(timezone.utc).isoformat(),
            "calibration_log": [],
        })
        if float(self.state.get("weight_ml", 0.28)) > 0.30:
            self.state["weight_ml"] = 0.30
            self.state["weight_poisson"] = 0.70

        self.http = requests.Session()
        self.http.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept": "application/json",
        })
        self.vault = SeasonVault()
        self.odds_provider = OddsProvider()
        self.team_stats = {}
        self.goalie_depth = {}
        self.player_impact_map = {t: {} for t in NHL_TEAMS}
        self.elo_ratings = {t: 1500.0 for t in NHL_TEAMS}
        self.model_margin = None
        self.model_total = None
        self.injuries = {}
        self.news = []
        self.upcoming_games = []
        self.daily_parlays = {}
        self.audit_days = []
        self.yesterday_teams = set()
        self.league_avg_goals = 3.05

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
        with open(NHL_STATE_FILE, "w") as f:
            json.dump(self.state, f, indent=2)

    def fetch_goalie_depth(self):
        print("[FROST-IA] Analizando porteros (SV%, GS) y producción real de skaters (P/GP)...")
        depth = {}
        skater_impacts = {t: {} for t in NHL_TEAMS}
        for abbr in NHL_TEAMS:
            try:
                url = f"https://api-web.nhle.com/v1/club-stats/{abbr}/now"
                res = self.http.get(url, timeout=6).json()
                goalies = res.get("goalies", [])
                parsed = []
                for g in goalies:
                    gs = int(g.get("gamesStarted", 0) or g.get("gamesPlayed", 0))
                    sv = float(g.get("savePercentage", 0.902) or 0.902)
                    gaa = float(g.get("goalsAgainstAverage", 2.95) or 2.95)
                    fn = g.get("firstName", {}).get("default", "")
                    ln = g.get("lastName", {}).get("default", "")
                    full_name = f"{fn} {ln}".strip() or "Portero"
                    if gs > 0:
                        parsed.append({"name": full_name, "gs": gs, "sv_pct": round(sv, 3), "gaa": round(gaa, 2)})
                parsed.sort(key=lambda x: x["gs"], reverse=True)
                if len(parsed) >= 2:
                    depth[abbr] = {"starter": parsed[0], "backup": parsed[1]}
                elif len(parsed) == 1:
                    s = parsed[0]
                    depth[abbr] = {
                        "starter": s,
                        "backup": {"name": "Suplente NHL", "gs": 1, "sv_pct": round(max(0.875, s["sv_pct"] - 0.015), 3), "gaa": round(s["gaa"] + 0.42, 2)},
                    }

                for sk in res.get("skaters", []):
                    gp = max(int(sk.get("gamesPlayed", 0) or 0), 1)
                    pts = int(sk.get("points", 0) or 0)
                    fn = sk.get("firstName", {}).get("default", "")
                    ln = sk.get("lastName", {}).get("default", "")
                    full_name = f"{fn} {ln}".strip().lower()
                    if full_name:
                        p_gp = pts / gp
                        skater_impacts[abbr][full_name] = round(float(np.clip(p_gp * 0.23, 0.02, 0.30)), 3)
            except Exception:
                continue
        self.goalie_depth = depth
        self.player_impact_map = skater_impacts

    def fetch_nhl_standings_and_history(self):
        print("[FROST-IA] Sincronizando estadísticas reales NHL 2025-26 y 2026-27...")
        try:
            r = self.http.get("https://api-web.nhle.com/v1/standings/now", timeout=10)
            standings = r.json().get("standings", [])
            gf_all, gp_all = 0, 0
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

                gf_all += gf
                gp_all += gp

                gf_pg = gf / gp
                ga_pg = ga / gp
                form_factor = (l10_w - l10_l) * 0.020
                xgf_pg = round(gf_pg * 0.96 + form_factor, 2)
                xga_pg = round(ga_pg * 0.96 - form_factor, 2)
                sv_pct = round(min(0.930, max(0.880, 1.0 - (ga_pg / 30.5))), 3)
                pp_pct = round(min(30.0, max(14.0, 20.5 + (gf_pg - 3.05) * 6.0)), 1)
                pk_pct = round(min(88.0, max(72.0, 79.5 - (ga_pg - 3.05) * 5.5)), 1)
                pyth = (gf ** 2.05) / ((gf ** 2.05) + (ga ** 2.05)) if (gf + ga) > 0 else 0.500

                g_info = self.goalie_depth.get(abbr, {})
                starter_sv = g_info.get("starter", {}).get("sv_pct", sv_pct)
                starter_name = g_info.get("starter", {}).get("name", "Titular")
                backup_name = g_info.get("backup", {}).get("name", "Suplente")
                backup_sv = g_info.get("backup", {}).get("sv_pct", round(starter_sv - 0.014, 3))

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
                    "sv_pct": round(starter_sv, 3),
                    "starter_goalie": starter_name,
                    "starter_sv": round(starter_sv, 3),
                    "backup_goalie": backup_name,
                    "backup_sv": round(backup_sv, 3),
                    "pp_pct": pp_pct,
                    "pk_pct": pk_pct,
                    "sog_pg": round(28.5 + (gf_pg - 3.0) * 2.2, 1),
                    "elo": 1500.0,
                    "pyth_pct": round(pyth * 100, 1),
                    "last5": [],
                }
            if gp_all > 0:
                self.league_avg_goals = round(gf_all / gp_all, 3)
        except Exception as e:
            print(f"[WARN] NHL Standings: {e}")

        hist_games = []
        for season_id in ["20252026", "20262027"]:
            for team in list(NHL_TEAMS.keys()):
                try:
                    url = f"https://api-web.nhle.com/v1/club-schedule-season/{team}/{season_id}"
                    res = self.http.get(url, timeout=6).json()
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
        if len(df_games) >= 40:
            real_hia = float((df_games["home_score"] - df_games["away_score"]).mean())
            self.state["home_ice_adv"] = round(float(np.clip(real_hia, 0.10, 0.25)), 2)

        elo = {t: 1500.0 for t in NHL_TEAMS}
        curr_s = "20252026"
        elo_rows = []
        last5_map = {t: [] for t in NHL_TEAMS}
        for _, row in df_games.iterrows():
            if row["season"] != curr_s:
                elo = {t: 1500.0 + 0.75 * (r - 1500.0) for t, r in elo.items()}
                curr_s = row["season"]
            h, a = row["home_team"], row["away_team"]
            hs_i, as_i = int(row["home_score"]), int(row["away_score"])
            last5_map[h].append({"opp": a, "score": f"{hs_i}-{as_i}", "res": "W" if hs_i > as_i else "L"})
            last5_map[a].append({"opp": h, "score": f"{as_i}-{hs_i}", "res": "W" if as_i > hs_i else "L"})

            elo_rows.append({"game_id": row["game_id"], "home_elo_pre": elo[h], "away_elo_pre": elo[a]})
            exp_h = 1.0 / (1.0 + 10.0 ** ((elo[a] - (elo[h] + 30.0)) / 400.0))
            act_h = 1.0 if hs_i > as_i else 0.0
            mov = math.log(abs(hs_i - as_i) + 1)
            delta = 10.0 * mov * (act_h - exp_h)
            elo[h] += delta
            elo[a] -= delta

        self.elo_ratings = elo
        for t, r in elo.items():
            if t in self.team_stats:
                self.team_stats[t]["elo"] = round(r, 1)
                self.team_stats[t]["last5"] = last5_map[t][-5:]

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
        self.model_margin = lgb.LGBMRegressor(n_estimators=110, learning_rate=0.035, max_depth=3, num_leaves=8, min_child_samples=15, random_state=42, verbose=-1)
        self.model_total = lgb.LGBMRegressor(n_estimators=110, learning_rate=0.035, max_depth=3, num_leaves=8, min_child_samples=15, random_state=42, verbose=-1)
        self.model_margin.fit(X, df_ml["actual_margin"])
        self.model_total.fit(X, df_ml["actual_total"])

        val = df_ml.tail(80).copy()
        if len(val) >= 25:
            hia = float(self.state.get("home_ice_adv", 0.18))
            ml_margin = self.model_margin.predict(val[features])
            pois_margin = (val["elo_diff"] / 150.0) + hia + (val["xgf_diff"] + val["xga_diff"]) * 0.45

            best_w = 0.72
            best_mae = 999.0
            for w in np.linspace(0.70, 0.85, 7):
                mae = mean_absolute_error(val["actual_margin"], w * pois_margin + (1 - w) * ml_margin)
                if mae < best_mae:
                    best_mae = mae
                    best_w = round(float(w), 2)

            v_num = float(self.state.get("version", "FROST-IA v2.5").split("v")[-1]) + 0.1
            self.state["version"] = f"FROST-IA v{v_num:.1f}"
            self.state["weight_poisson"] = best_w
            self.state["weight_ml"] = round(1.0 - best_w, 2)
            self.state["goals_mae"] = round(float(best_mae), 2)
            self.state["total_mae"] = round(float(mean_absolute_error(val["actual_total"], self.model_total.predict(val[features]))), 2)
            self.state["last_calibrated"] = datetime.now(timezone.utc).isoformat()
            self.state.setdefault("calibration_log", []).append({
                "timestamp": self.state["last_calibrated"],
                "version": self.state["version"],
                "w_struct": self.state["weight_poisson"],
                "w_ml": self.state["weight_ml"],
                "spread_mae": self.state["goals_mae"],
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

    def _parse_nhl_injury(self, item: dict, team_abbr: str = "") -> dict | None:
        status = str(item.get("status", "Day-To-Day"))
        status_low = status.lower()
        if any(k in status_low for k in ["injured reserve", "ir", "ltir"]):
            return None

        athlete = item.get("athlete", {})
        pos = athlete.get("position", {}).get("abbreviation", "") if isinstance(athlete.get("position"), dict) else ""
        name = athlete.get("displayName") or athlete.get("fullName") or ""
        if not name:
            return None

        ath_id = str(athlete.get("id", "") or "")
        if not ath_id and isinstance(athlete.get("links"), list):
            for lnk in athlete["links"]:
                href = str(lnk.get("href", ""))
                if "/id/" in href:
                    ath_id = href.split("/id/")[1].split("/")[0]
                    break
        hs_obj = athlete.get("headshot", {})
        headshot = hs_obj.get("href", "") if isinstance(hs_obj, dict) else (
            f"https://a.espncdn.com/i/headshots/nhl/players/full/{ath_id}.png" if ath_id else ""
        )

        if pos == "G":
            base = 0.0
        else:
            team_map = self.player_impact_map.get(team_abbr, {})
            name_low = name.strip().lower()
            base = team_map.get(name_low)
            if base is None:
                last_name = name_low.split()[-1] if name_low else ""
                match_vals = [v for k, v in team_map.items() if last_name and k.endswith(last_name)]
                base = match_vals[0] if match_vals else 0.04

        if any(k in status_low for k in ["out", "suspension"]):
            mult = 1.0
        elif "doubtful" in status_low:
            mult = 0.65
        elif any(k in status_low for k in ["day-to-day", "questionable", "probable"]):
            mult = 0.25
        else:
            return None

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
        inj_map = {t: [] for t in NHL_TEAMS}
        name_to_abbr = {v[0].lower(): k for k, v in NHL_TEAMS.items()}

        try:
            r = self.http.get("https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries", timeout=8)
            for block in r.json().get("injuries", []):
                raw_abbr = block.get("team", {}).get("abbreviation", "") or block.get("abbreviation", "")
                if not raw_abbr:
                    t_name = str(block.get("displayName", "") or block.get("team", {}).get("displayName", "")).lower()
                    raw_abbr = name_to_abbr.get(t_name, "")
                abbr = norm_nhl(raw_abbr)
                for item in block.get("injuries", []):
                    item_abbr = abbr or norm_nhl(item.get("athlete", {}).get("team", {}).get("abbreviation", ""))
                    if item_abbr not in inj_map:
                        continue
                    parsed = self._parse_nhl_injury(item, team_abbr=item_abbr)
                    if parsed:
                        inj_map[item_abbr].append(parsed)
        except Exception as e:
            print(f"[WARN] NHL Injuries Global: {e}")

        for abbr in NHL_TEAMS:
            if inj_map[abbr]:
                inj_map[abbr].sort(key=lambda x: x["impact_pts"], reverse=True)
                continue
            slug = ESPN_NHL_SLUGS.get(abbr, abbr.lower())
            try:
                r_tm = self.http.get(f"https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/teams/{slug}/roster", timeout=6)
                for grp in r_tm.json().get("athletes", []):
                    items = grp.get("items", []) if isinstance(grp, dict) else [grp]
                    for ath in items:
                        for inj in ath.get("injuries", []):
                            inj_copy = dict(inj)
                            inj_copy["athlete"] = ath
                            parsed = self._parse_nhl_injury(inj_copy, team_abbr=abbr)
                            if parsed:
                                inj_map[abbr].append(parsed)
                inj_map[abbr].sort(key=lambda x: x["impact_pts"], reverse=True)
            except Exception:
                pass

        self.injuries = inj_map

        try:
            r_news = self.http.get("https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/news?lang=es", timeout=8)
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

    def _resolve_projected_goalie(self, team_abbr: str, is_b2b: bool) -> dict:
        ts = self.team_stats.get(team_abbr, {})
        starter_name = ts.get("starter_goalie", "Titular")
        starter_sv = float(ts.get("starter_sv", ts.get("sv_pct", 0.903)))
        backup_name = ts.get("backup_goalie", "Suplente")
        backup_sv = float(ts.get("backup_sv", round(starter_sv - 0.014, 3)))

        inj_names = " ".join(x["player"].lower() for x in self.injuries.get(team_abbr, []) if "out" in x["status"].lower())
        starter_last = starter_name.split()[-1].lower() if starter_name else ""
        starter_out = bool(starter_last and starter_last in inj_names)

        if starter_out or is_b2b:
            role = "Suplente (B2B)" if (is_b2b and not starter_out) else "Suplente (Titular Out)"
            return {"name": backup_name, "sv_pct": backup_sv, "role": role, "is_backup": True}
        return {"name": starter_name, "sv_pct": starter_sv, "role": "Titular #1", "is_backup": False}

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

        league_avg_g = self.league_avg_goals
        h_inj_list = self.injuries.get(home_team, [])
        a_inj_list = self.injuries.get(away_team, [])
        h_inj_g = min(0.35, sum(x["impact_pts"] for x in h_inj_list if x["pos"] != "G"))
        a_inj_g = min(0.35, sum(x["impact_pts"] for x in a_inj_list if x["pos"] != "G"))

        h_is_b2b = home_team in self.yesterday_teams
        a_is_b2b = away_team in self.yesterday_teams
        h_b2b = -0.22 if h_is_b2b else 0.0
        a_b2b = -0.22 if a_is_b2b else 0.0

        # Motivación / implicación de Playoffs (Eliminado / Comodín / Clasificado · Rotación)
        h_mot = compute_playoff_motivation(self.team_stats, "nhl", home_team)
        a_mot = compute_playoff_motivation(self.team_stats, "nhl", away_team)
        h_mot_g = float(h_mot["pts_adj"])
        a_mot_g = float(a_mot["pts_adj"])
        mot_diff = h_mot_g - a_mot_g

        h_goalie = self._resolve_projected_goalie(home_team, h_is_b2b)
        a_goalie = self._resolve_projected_goalie(away_team, a_is_b2b)

        h_special = (hs["pp_pct"] - as_["pk_pct"]) * 0.008
        a_special = (as_["pp_pct"] - hs["pk_pct"]) * 0.008
        # Suavizado de impacto de porteros para evitar proyecciones infladas de 4.0+ goles
        h_goalie_factor = (0.905 - a_goalie["sv_pct"]) * 9.0
        a_goalie_factor = (0.905 - h_goalie["sv_pct"]) * 9.0

        hia = float(self.state.get("home_ice_adv", 0.18))
        lambda_home_pois = max(
            1.5,
            (hs["xgf_pg"] * as_["xga_pg"] / league_avg_g)
            + hia
            + h_special
            + h_goalie_factor
            - h_inj_g
            + h_b2b
            + h_mot_g
            + goalie_adj_home,
        )
        lambda_away_pois = max(
            1.5,
            (as_["xgf_pg"] * hs["xga_pg"] / league_avg_g)
            + a_special
            + a_goalie_factor
            - a_inj_g
            + a_b2b
            + a_mot_g
            + goalie_adj_away,
        )

        if self.model_margin is not None and self.model_total is not None:
            X_p = pd.DataFrame([{
                "elo_diff": hs["elo"] - as_["elo"],
                "xgf_diff": hs["xgf_pg"] - as_["xgf_pg"],
                "xga_diff": as_["xga_pg"] - hs["xga_pg"],
                "sv_diff": (h_goalie["sv_pct"] - a_goalie["sv_pct"]) * 100.0,
                "pp_pk_edge": (hs["pp_pct"] - as_["pk_pct"]) - (as_["pp_pct"] - hs["pk_pct"]),
                "combined_xg": hs["xgf_pg"] + as_["xgf_pg"] + hs["xga_pg"] + as_["xga_pg"],
            }])
            ml_m = float(self.model_margin.predict(X_p)[0]) - h_inj_g + a_inj_g + h_b2b - a_b2b + mot_diff + goalie_adj_home - goalie_adj_away
            ml_t = float(self.model_total.predict(X_p)[0]) - (h_inj_g + a_inj_g) * 0.5 + goalie_adj_home + goalie_adj_away
            lambda_home_ml = max(1.5, (ml_t + ml_m) / 2.0)
            lambda_away_ml = max(1.5, (ml_t - ml_m) / 2.0)
        else:
            lambda_home_ml = lambda_home_pois
            lambda_away_ml = lambda_away_pois

        w_p = max(0.70, float(self.state.get("weight_poisson", 0.72)))
        w_m = round(1.0 - w_p, 2)
        raw_lam_h = (w_p * lambda_home_pois) + (w_m * lambda_home_ml)
        raw_lam_a = (w_p * lambda_away_pois) + (w_m * lambda_away_ml)

        # Aplanado (shrinkage) para evitar sobreconfianza (ej. 72% en NHL)
        mean_lam = (raw_lam_h + raw_lam_a) / 2.0
        half_diff = ((raw_lam_h - raw_lam_a) / 2.0) * 0.52
        raw_lam_h = mean_lam + half_diff
        raw_lam_a = mean_lam - half_diff

        if market_total is not None and (raw_lam_h + raw_lam_a) > 0:
            raw_tot = raw_lam_h + raw_lam_a
            blended_tot = 0.42 * raw_tot + 0.58 * float(market_total)
            scale_t = blended_tot / raw_tot
            lam_h = raw_lam_h * scale_t
            lam_a = raw_lam_a * scale_t
        else:
            lam_h = raw_lam_h
            lam_a = raw_lam_a

        rng = np.random.default_rng(abs(hash(seed_id)) % (2**32) if seed_id else None)
        disp_k = 14.0
        eff_lam_h = rng.gamma(shape=disp_k, scale=lam_h / disp_k, size=25000)
        eff_lam_a = rng.gamma(shape=disp_k, scale=lam_a / disp_k, size=25000)
        reg_h = rng.poisson(lam=eff_lam_h)
        reg_a = rng.poisson(lam=eff_lam_a)

        ties = reg_h == reg_a
        ot_prob_h = 0.5 + 0.5 * ((lam_h - lam_a) / max(lam_h + lam_a, 1.0))
        ot_home_wins = rng.random(size=25000) < ot_prob_h
        final_h = np.where(ties & ot_home_wins, reg_h + 1, reg_h)
        final_a = np.where(ties & (~ot_home_wins), reg_a + 1, reg_a)

        prob_home_win = float(np.mean(final_h > final_a))
        prob_away_win = float(np.mean(final_a > final_h))
        prob_reg_tie = float(np.mean(ties))

        default_pl = -1.5 if lam_h >= lam_a else 1.5
        line_pl = float(market_puckline) if market_puckline is not None else default_pl
        line_tot = float(market_total) if market_total is not None else round((league_avg_g * 2.0) * 2) / 2.0

        margins = final_h - final_a
        totals = final_h + final_a

        prob_home_pl = float(np.mean((margins + line_pl) > 0))
        prob_away_pl = float(np.mean((margins + line_pl) < 0))
        prob_over = float(np.mean(totals > line_tot))
        prob_under = float(np.mean(totals < line_tot))

        prob_over_55 = float(np.mean(totals > 5.5))
        prob_under_65 = float(np.mean(totals < 6.5))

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
            "prob_over_55": round(prob_over_55 * 100, 2),
            "prob_under_65": round(prob_under_65 * 100, 2),
            "home_b2b": h_is_b2b,
            "away_b2b": a_is_b2b,
            "home_motivation": h_mot,
            "away_motivation": a_mot,
            "home_goalie": h_goalie,
            "away_goalie": a_goalie,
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
            "top_scores": top_scores,
            "edge_goals": round(abs((lam_h - lam_a) - (-line_pl)), 2),
            "edge_total": round(abs(float(np.mean(totals)) - line_tot), 2),
        }

    def _select_best_pick(self, sim: dict, away: str, home: str):
        pl_h = sim["market_puckline"]
        pl_a = -pl_h
        mkt_tot = float(sim["market_total"])

        def calc_ev(prob_pct, dec_odds, fallback_imp=52.38):
            if dec_odds and dec_odds > 1.01:
                return round(((prob_pct / 100.0) * dec_odds - 1.0) * 100.0, 2)
            return round(prob_pct - fallback_imp, 2)

        ml_imp_h = 57.5 if pl_h < 0 else 42.5
        pl_imp_h = 41.0 if pl_h < 0 else 68.5

        cands = []
        # 1) MONEYLINE (solo si cuota >= 1.50 y prob >= 45%)
        ml_h_odds = sim.get("ml_home_odds")
        ml_a_odds = sim.get("ml_away_odds")
        if ml_h_odds and float(ml_h_odds) >= 1.50 and sim["prob_home_win"] >= 45.0:
            cands.append({
                "market": "ML", "side": home, "label": f"{home} gana (ML)",
                "prob": sim["prob_home_win"], "odds": float(ml_h_odds),
                "edge": calc_ev(sim["prob_home_win"], float(ml_h_odds), ml_imp_h),
            })
        if ml_a_odds and float(ml_a_odds) >= 1.50 and sim["prob_away_win"] >= 45.0:
            cands.append({
                "market": "ML", "side": away, "label": f"{away} gana (ML)",
                "prob": sim["prob_away_win"], "odds": float(ml_a_odds),
                "edge": calc_ev(sim["prob_away_win"], float(ml_a_odds), 100.0 - ml_imp_h),
            })

        # 2) PUCK LINE (Home y Away)
        pl_h_odds = sim.get("spread_home_odds") or 1.91
        pl_a_odds = sim.get("spread_away_odds") or 1.91
        if float(pl_h_odds) >= 1.50:
            cands.append({
                "market": "PL", "side": home, "label": f"{home} {pl_h:+g} (Puck Line)",
                "prob": sim["prob_home_pl"], "odds": float(pl_h_odds),
                "edge": calc_ev(sim["prob_home_pl"], float(pl_h_odds), pl_imp_h),
            })
        if float(pl_a_odds) >= 1.50:
            cands.append({
                "market": "PL", "side": away, "label": f"{away} {pl_a:+g} (Puck Line)",
                "prob": sim["prob_away_pl"], "odds": float(pl_a_odds),
                "edge": calc_ev(sim["prob_away_pl"], float(pl_a_odds), 100.0 - pl_imp_h),
            })

        # 3) TOTALES (Over / Under y Alt 5.5 / 6.5)
        ov_odds = sim.get("over_odds") or 1.91
        un_odds = sim.get("under_odds") or 1.91
        ov_line = _to_hook_half(mkt_tot, push_up=False)
        un_line = _to_hook_half(mkt_tot, push_up=True)
        if float(ov_odds) >= 1.50:
            cands.append({
                "market": "TOTAL", "side": "OVER", "line": ov_line,
                "label": f"Over {ov_line} Goles", "prob": sim["prob_over"],
                "odds": float(ov_odds), "edge": calc_ev(sim["prob_over"], float(ov_odds), 52.38),
            })
        if float(un_odds) >= 1.50:
            cands.append({
                "market": "TOTAL", "side": "UNDER", "line": un_line,
                "label": f"Under {un_line} Goles", "prob": sim["prob_under"],
                "odds": float(un_odds), "edge": calc_ev(sim["prob_under"], float(un_odds), 52.38),
            })

        if mkt_tot >= 6.0 and sim.get("prob_over_55", 0) >= 57.5:
            alt_ov_odds = round(max(1.50, min(1.75, float(ov_odds) - 0.25)), 2)
            cands.append({
                "market": "TOTAL", "side": "OVER", "line": 5.5,
                "label": "Over 5.5 Goles (Alt)", "prob": sim["prob_over_55"],
                "odds": alt_ov_odds, "edge": calc_ev(sim["prob_over_55"], alt_ov_odds, 59.5),
            })
        if mkt_tot <= 6.0 and sim.get("prob_under_65", 0) >= 57.5:
            alt_un_odds = round(max(1.50, min(1.75, float(un_odds) - 0.25)), 2)
            cands.append({
                "market": "TOTAL", "side": "UNDER", "line": 6.5,
                "label": "Under 6.5 Goles (Alt)", "prob": sim["prob_under_65"],
                "odds": alt_un_odds, "edge": calc_ev(sim["prob_under_65"], alt_un_odds, 59.5),
            })

        # ---- EVALUACIÓN EQUILIBRADA (NHL: Prob >= 57.5%, EV 2.0%–18%, cuota >= 1.50) ----
        def balanced_score(c: dict) -> float:
            alt_bonus = 1.5 if "Alt" in c.get("label", "") else 0.0
            return (c["prob"] * 0.65) + (c["edge"] * 1.8) + alt_bonus

        # 1) Nivel Ideal: Prob >= 57.5%, EV entre +2.0% y +18.0%, cuota >= 1.50
        ideal_cands = [
            c for c in cands
            if c["prob"] >= 57.5
            and 2.0 <= c["edge"] <= 18.0
            and float(c.get("odds", 0.0)) >= 1.50
        ]
        if ideal_cands:
            return max(ideal_cands, key=balanced_score)

        # 2) Respaldo de seguridad si ningún mercado llega a +2.0% EV exacto
        safe_fallback = [
            c for c in cands
            if c["prob"] >= 55.0
            and float(c.get("odds", 0.0)) >= 1.50
        ]
        if safe_fallback:
            return max(safe_fallback, key=balanced_score)

        # 3) Último recurso (mayor probabilidad con cuota jugable)
        if cands:
            return max(cands, key=lambda c: c["prob"])

        return {
            "market": "PL", "side": home, "label": f"{home} {pl_h:+g} (Puck Line)",
            "prob": sim["prob_home_pl"], "odds": float(pl_h_odds),
            "edge": calc_ev(sim["prob_home_pl"], float(pl_h_odds), pl_imp_h),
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
            line_tot = float(pick.get("line", sim["market_total"]))
            diff = (tot - line_tot) if pick["side"] == "OVER" else (line_tot - tot)
            return "WIN" if diff > 0 else ("PUSH" if diff == 0 else "LOSS")
        else:
            if h_score == a_score:
                return "PUSH"
            won = (h_score > a_score) if pick["side"] == h_abbr else (a_score > h_score)
            return "WIN" if won else "LOSS"

    def _score_parlay_leg(self, game: dict) -> float:
        bp = game["best_pick"]
        sim = game.get("simulation", {})
        prob = float(bp.get("prob", 50.0))
        edge = float(bp.get("edge", 0.0))
        score = (prob * 0.75) + (max(edge, 0.0) * 1.5)

        side = bp.get("side", "")
        if (side == game.get("home_team") and sim.get("home_b2b")) or (
            side == game.get("away_team") and sim.get("away_b2b")
        ):
            score -= 3.5

        return round(score, 2)

    def _build_daily_parlays(self, games_list: list, date_label: str):
        eligible = [g for g in (games_list or []) if float(g["best_pick"].get("prob", 0.0)) >= 58.0]
        if len(eligible) < 2:
            return {"confiable": None, "arriesgado": None}

        scored = sorted(eligible, key=self._score_parlay_leg, reverse=True)
        target_safe = 3 if len(scored) >= 3 else 2
        safe_games = scored[:target_safe]

        risky_games = []
        if len(scored) >= 5:
            max_risky = 5 if len(scored) == 5 else 7
            risky_games = scored[:max_risky]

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
            "confiable": self._summarize_parlay(f"PARLAY FROST-IA CONFIABLE ({date_label})", to_legs(safe_games)) if len(safe_games) >= 2 else None,
            "arriesgado": self._summarize_parlay(f"PARLAY FROST-IA ARRIESGADO ({date_label})", to_legs(risky_games)) if risky_games else None,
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
        r = self.http.get(url, timeout=10)
        events = r.json().get("events", [])
        if not events:
            return []

        now_utc = datetime.now(timezone.utc)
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
            h_score = int(home_c.get("score", 0) or 0)
            a_score = int(away_c.get("score", 0) or 0)

            try:
                ev_kickoff = datetime.fromisoformat(ev["date"].replace("Z", "+00:00"))
            except Exception:
                ev_kickoff = now_utc
            should_lock_game = now_utc >= (ev_kickoff - timedelta(hours=4))

            locked = self.vault.get_game("nhl", gid, f"{h_abbr}_{a_abbr}")

            if st_type in ["in", "post"]:
                if locked:
                    sim = locked["simulation"]
                    best_pick = locked["best_pick"]
                    if not sim.get("lock_hash"):
                        seal = build_lock_seal(gid, best_pick["label"], best_pick["prob"])
                        sim.update({"is_locked": True, **seal})
                else:
                    sim = self.simulate_matchup(a_abbr, h_abbr, seed_id=gid)
                    if not sim:
                        continue
                    best_pick = self._select_best_pick(sim, a_abbr, h_abbr)
                    seal = build_lock_seal(gid, best_pick["label"], best_pick["prob"])
                    sim.update({"odds_source": "Modelo NHL (Reconstruido)", "is_locked": True, **seal})
            else:
                if locked and should_lock_game and "Reconstruido" not in locked.get("simulation", {}).get("odds_source", ""):
                    sim = locked["simulation"]
                    best_pick = locked["best_pick"]
                    if not sim.get("lock_hash"):
                        seal = build_lock_seal(gid, best_pick["label"], best_pick["prob"])
                        sim.update({"is_locked": True, **seal})
                else:
                    espn_fb = OddsProvider.extract_espn_fallback(comp, "nhl")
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
                        "is_locked": should_lock_game,
                    })
                    best_pick = self._select_best_pick(sim, a_abbr, h_abbr)

                    if should_lock_game:
                        seal = build_lock_seal(gid, best_pick["label"], best_pick["prob"])
                        sim.update(seal)
                        self.vault.save_game("nhl", gid, {"simulation": sim, "best_pick": best_pick}, flush=False)
                        vault_dirty = True

            sim["home_last5"] = self.team_stats.get(h_abbr, {}).get("last5", sim.get("home_last5", []))
            sim["away_last5"] = self.team_stats.get(a_abbr, {}).get("last5", sim.get("away_last5", []))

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
        out.sort(key=lambda g: g.get("kickoff", ""))
        return out

    def _get_teams_played_on_date(self, date_yyyymmdd: str) -> set:
        try:
            url = f"https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard?dates={date_yyyymmdd}"
            events = self.http.get(url, timeout=6).json().get("events", [])
            teams = set()
            for ev in events:
                for c in ev["competitions"][0]["competitors"]:
                    teams.add(norm_nhl(c["team"]["abbreviation"]))
            return teams
        except Exception:
            return set()

    def sync_live_schedule_and_audit(self):
        try:
            self.vault.reload()
            now_mx = datetime.now(timezone(timedelta(hours=-6)))
            two_days_ago = (now_mx - timedelta(days=2)).strftime("%Y%m%d")
            yest = (now_mx - timedelta(days=1)).strftime("%Y%m%d")
            today = now_mx.strftime("%Y%m%d")
            tomo = (now_mx + timedelta(days=1)).strftime("%Y%m%d")

            self.yesterday_teams = self._get_teams_played_on_date(two_days_ago)
            yest_games = self._fetch_espn_nhl_date(yest)

            self.yesterday_teams = {g["home_team"] for g in yest_games} | {g["away_team"] for g in yest_games}
            today_games = self._fetch_espn_nhl_date(today)
            tomo_games = self._fetch_espn_nhl_date(tomo)

            today_by_id = {g["game_id"]: g for g in today_games}
            reconciled_yest = []
            for yg in yest_games:
                if yg.get("status") != "post" and yg["game_id"] in today_by_id:
                    reconciled_yest.append(today_by_id[yg["game_id"]])
                else:
                    reconciled_yest.append(yg)
            yest_games = reconciled_yest

            self.upcoming_games = today_games + tomo_games

            today_label = now_mx.strftime("%d %b").upper()
            tomo_label = (now_mx + timedelta(days=1)).strftime("%d %b").upper()
            yest_label = (now_mx - timedelta(days=1)).strftime("%d %b").upper()

            self.daily_parlays = {
                "today": self._build_daily_parlays(today_games, f"HOY {today_label}"),
                "tomorrow": self._build_daily_parlays(tomo_games, f"MAÑANA {tomo_label}"),
            }

            saved_days = self.vault.get_all_periods("nhl")
            existing_yest = saved_days.get(yest, {})
            has_pending_yest = any(g.get("status") != "post" for g in existing_yest.get("games", []))

            if yest_games and (not existing_yest or has_pending_yest):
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
        self.fetch_goalie_depth()
        hist = self.fetch_nhl_standings_and_history()
        self.train_and_recalibrate(hist)
        self.fetch_injuries_and_news()
        self.sync_live_schedule_and_audit()
