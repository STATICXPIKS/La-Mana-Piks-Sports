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

ESPN_NBA_SLUGS = {
    "GSW": "gs", "NOP": "no", "NYK": "ny", "SAS": "sa", "UTA": "utah", "WAS": "wsh"
}

ALTITUDE_TEAMS = {"DEN", "UTA"}


def norm_nba(abbr: str) -> str:
    mapping = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}
    return mapping.get(str(abbr).upper(), str(abbr).upper())


def _to_hook_half(val: float, push_up: bool = True) -> float:
    """Convierte un número entero (ej. +3, +4, +7, +10) en medio punto (.5) para evitar PUSH."""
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


class DunkEngine:
    def __init__(self):
        self.state = self._load_json(NBA_STATE_FILE, {
            "version": "DUNK-IA v2.8",
            "weight_efficiency": 0.72,
            "weight_ml": 0.28,
            "hca_points": 2.4,
            "std_spread": 11.4,
            "std_total": 14.2,
            "spread_mae": 8.9,
            "total_mae": 11.2,
            "last_calibrated": datetime.now(timezone.utc).isoformat(),
            "calibration_log": [],
        })
        if float(self.state.get("weight_ml", 0.28)) > 0.30:
            self.state["weight_ml"] = 0.30
            self.state["weight_efficiency"] = 0.70

        self.http = requests.Session()
        self.http.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept": "application/json",
        })
        self.vault = SeasonVault()
        self.odds_provider = OddsProvider()
        self.team_stats = {}
        self.player_impact_map = {}
        self.elo_ratings = {t: 1500.0 for t in NBA_TEAMS}
        self.model_spread = None
        self.model_total = None
        self.injuries = {}
        self.news = []
        self.upcoming_games = []
        self.daily_parlays = {}
        self.audit_days = []
        self.yesterday_teams = set()
        self.recent_schedule_log = {t: [] for t in NBA_TEAMS}
        self.league_avg_ppg = 113.5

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
        with open(NBA_STATE_FILE, "w") as f:
            json.dump(self.state, f, indent=2)

    def fetch_player_stats_map(self):
        impacts = {}
        try:
            url = (
                "https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/"
                "statistics/byathlete?region=us&lang=en&contentorigin=espn&isqualified=false"
                "&page=1&limit=450&sort=offensive.avgPoints:desc"
            )
            r = self.http.get(url, timeout=10)
            if r.status_code == 200:
                data = r.json()
                for ath_entry in data.get("athletes", []):
                    ath = ath_entry.get("athlete", {})
                    name = str(ath.get("displayName") or ath.get("fullName") or "").strip().lower()
                    if not name:
                        continue
                    ppg = 0.0
                    mpg = 0.0
                    for cat in ath_entry.get("categories", []):
                        c_name = str(cat.get("name", "")).lower()
                        vals = cat.get("values", [])
                        if c_name == "offensive" and vals:
                            try:
                                ppg = float(vals[0])
                            except Exception:
                                pass
                        elif c_name == "general" and vals:
                            try:
                                mpg = float(vals[0])
                            except Exception:
                                pass
                    raw_imp = (ppg * 0.11) + (max(mpg - 8.0, 0.0) * 0.04)
                    impacts[name] = round(float(np.clip(raw_imp, 0.15, 4.50)), 2)
        except Exception as e:
            print(f"[WARN] NBA Player Stats (PPG/MPG): {e}")
        self.player_impact_map = impacts
        if impacts:
            print(f"[DUNK-IA] Métricas individuales reales cargadas para {len(impacts)} jugadores NBA.")

    def fetch_nba_standings_and_history(self):
        print("[DUNK-IA] Sincronizando estadísticas reales NBA 2025-26 y 2026-27...")
        try:
            r = self.http.get("https://site.api.espn.com/apis/v2/sports/basketball/nba/standings", timeout=10)
            for child in r.json().get("children", []):
                for entry in child.get("standings", {}).get("entries", []):
                    abbr = norm_nba(entry.get("team", {}).get("abbreviation", ""))
                    if abbr not in NBA_TEAMS:
                        continue
                    stats_dict = {s["name"]: s.get("value", 0) for s in entry.get("stats", [])}
                    wins = int(stats_dict.get("wins", 0))
                    losses = int(stats_dict.get("losses", 0))
                    gp = max(wins + losses, 1)
                    pf_pg = float(stats_dict.get("avgPointsFor", 113.5))
                    pa_pg = float(stats_dict.get("avgPointsAgainst", 113.5))
                    diff = float(stats_dict.get("differential", pf_pg - pa_pg))

                    pace = round(min(104.5, max(94.5, 98.5 + ((pf_pg + pa_pg - 227.0) * 0.14))), 1)
                    ortg = round((pf_pg / pace) * 100.0, 1)
                    drtg = round((pa_pg / pace) * 100.0, 1)
                    net_rtg = round(ortg - drtg, 1)
                    pyth = (pf_pg ** 13.91) / ((pf_pg ** 13.91) + (pa_pg ** 13.91)) if (pf_pg + pa_pg) > 0 else 0.500

                    self.team_stats[abbr] = {
                        "abbr": abbr,
                        "name": NBA_TEAMS[abbr][0],
                        "conf": NBA_TEAMS[abbr][1],
                        "div": NBA_TEAMS[abbr][2],
                        "gp": gp,
                        "record": f"{wins}-{losses}",
                        "wins": wins,
                        "losses": losses,
                        "pf_pg": round(pf_pg, 1),
                        "pa_pg": round(pa_pg, 1),
                        "diff": round(diff, 1),
                        "pace": pace,
                        "ortg": ortg,
                        "drtg": drtg,
                        "net_rtg": net_rtg,
                        "elo": 1500.0,
                        "pyth_pct": round(pyth * 100, 1),
                        "last5": [],
                    }
        except Exception as e:
            print(f"[WARN] NBA Standings: {e}")

        for abbr, info in NBA_TEAMS.items():
            if abbr not in self.team_stats:
                self.team_stats[abbr] = {
                    "abbr": abbr, "name": info[0], "conf": info[1], "div": info[2],
                    "gp": 10, "record": "5-5", "wins": 5, "losses": 5,
                    "pf_pg": 113.5, "pa_pg": 113.5, "diff": 0.0,
                    "pace": 99.0, "ortg": 114.6, "drtg": 114.6, "net_rtg": 0.0,
                    "elo": 1500.0, "pyth_pct": 50.0, "last5": [],
                }

        hist_games = []
        for abbr in NBA_TEAMS:
            slug = ESPN_NBA_SLUGS.get(abbr, abbr.lower())
            try:
                url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{slug}/schedule"
                res = self.http.get(url, timeout=8).json()
                for ev in res.get("events", []):
                    comp = ev.get("competitions", [{}])[0]
                    if comp.get("status", {}).get("type", {}).get("state") != "post":
                        continue
                    comps = comp.get("competitors", [])
                    if len(comps) < 2:
                        continue
                    home_c = next((c for c in comps if c.get("homeAway") == "home"), None)
                    away_c = next((c for c in comps if c.get("homeAway") == "away"), None)
                    if not home_c or not away_c:
                        continue
                    h = norm_nba(home_c.get("team", {}).get("abbreviation", ""))
                    a = norm_nba(away_c.get("team", {}).get("abbreviation", ""))
                    h_sc_raw = home_c.get("score", {})
                    a_sc_raw = away_c.get("score", {})
                    h_sc = int(h_sc_raw.get("value", 0) if isinstance(h_sc_raw, dict) else (h_sc_raw or 0))
                    a_sc = int(a_sc_raw.get("value", 0) if isinstance(a_sc_raw, dict) else (a_sc_raw or 0))
                    if h in NBA_TEAMS and a in NBA_TEAMS and (h_sc > 0 or a_sc > 0):
                        hist_games.append({
                            "game_id": str(ev["id"]),
                            "date": str(ev.get("date", ""))[:10],
                            "home_team": h,
                            "away_team": a,
                            "home_score": h_sc,
                            "away_score": a_sc,
                            "neutral": 1 if comp.get("neutralSite") else 0,
                        })
            except Exception:
                continue

        print(f"[DUNK-IA] Juegos históricos NBA cargados: {len(hist_games)}")
        if not hist_games:
            return pd.DataFrame()

        df_games = pd.DataFrame(hist_games).drop_duplicates(subset=["game_id"]).sort_values("date")
        if len(df_games) >= 30:
            self.league_avg_ppg = round(float((df_games["home_score"].mean() + df_games["away_score"].mean()) / 2.0), 1)
            non_neutral = df_games[df_games["neutral"] == 0]
            if len(non_neutral) >= 20:
                real_hca = float((non_neutral["home_score"] - non_neutral["away_score"]).mean())
                self.state["hca_points"] = round(float(np.clip(real_hca, 1.5, 3.6)), 2)

        hca_pts = float(self.state.get("hca_points", 2.4))
        elo = {t: 1500.0 for t in NBA_TEAMS}
        elo_rows = []
        last5_map = {t: [] for t in NBA_TEAMS}
        sched_log = {t: [] for t in NBA_TEAMS}

        for _, row in df_games.iterrows():
            h, a = row["home_team"], row["away_team"]
            hs_i, as_i = int(row["home_score"]), int(row["away_score"])
            dt_iso = row["date"]
            last5_map[h].append({"opp": a, "score": f"{hs_i}-{as_i}", "res": "W" if hs_i > as_i else "L"})
            last5_map[a].append({"opp": h, "score": f"{as_i}-{hs_i}", "res": "W" if as_i > hs_i else "L"})
            sched_log[h].append({"date": dt_iso, "away": False})
            sched_log[a].append({"date": dt_iso, "away": True})

            elo_rows.append({"game_id": row["game_id"], "home_elo_pre": elo[h], "away_elo_pre": elo[a]})
            hfa_elo = 0.0 if row["neutral"] == 1 else (hca_pts * 28.0)
            exp_h = 1.0 / (1.0 + 10.0 ** ((elo[a] - (elo[h] + hfa_elo)) / 400.0))
            margin = hs_i - as_i
            act_h = 1.0 if margin > 0 else 0.0
            mov = ((abs(margin) + 3.0) ** 0.8) / (7.5 + 0.006 * abs(elo[h] - elo[a]))
            delta = 20.0 * mov * (act_h - exp_h)
            elo[h] += delta
            elo[a] -= delta

        self.elo_ratings = elo
        self.recent_schedule_log = {t: v[-8:] for t, v in sched_log.items()}
        for t, r in elo.items():
            if t in self.team_stats:
                self.team_stats[t]["elo"] = round(r, 1)
                self.team_stats[t]["last5"] = last5_map[t][-5:]

        return df_games.merge(pd.DataFrame(elo_rows), on="game_id", how="left")

    def train_and_recalibrate(self, games: pd.DataFrame):
        if games.empty or len(games) < 35 or not self.team_stats:
            return
        rows = []
        for _, g in games.iterrows():
            h, a = g["home_team"], g["away_team"]
            if h not in self.team_stats or a not in self.team_stats:
                continue
            hs, as_ = self.team_stats[h], self.team_stats[a]
            rows.append({
                "elo_diff": g["home_elo_pre"] - g["away_elo_pre"],
                "ortg_diff": hs["ortg"] - as_["ortg"],
                "drtg_diff": as_["drtg"] - hs["drtg"],
                "net_rtg_diff": hs["net_rtg"] - as_["net_rtg"],
                "expected_pace": (hs["pace"] + as_["pace"]) / 2.0,
                "combined_rtg": (hs["ortg"] + as_["drtg"] + as_["ortg"] + hs["drtg"]) / 2.0,
                "actual_margin": g["home_score"] - g["away_score"],
                "actual_total": g["home_score"] + g["away_score"],
            })

        df_ml = pd.DataFrame(rows)
        features = ["elo_diff", "ortg_diff", "drtg_diff", "net_rtg_diff", "expected_pace", "combined_rtg"]
        X = df_ml[features]
        self.model_spread = lgb.LGBMRegressor(n_estimators=120, learning_rate=0.035, max_depth=3, num_leaves=8, min_child_samples=15, random_state=42, verbose=-1)
        self.model_total = lgb.LGBMRegressor(n_estimators=120, learning_rate=0.035, max_depth=3, num_leaves=8, min_child_samples=15, random_state=42, verbose=-1)
        self.model_spread.fit(X, df_ml["actual_margin"])
        self.model_total.fit(X, df_ml["actual_total"])

        val = df_ml.tail(80).copy()
        if len(val) >= 25:
            hca_pts = float(self.state.get("hca_points", 2.4))
            ml_sp = self.model_spread.predict(val[features])
            eff_sp = (val["elo_diff"] / 28.0) + hca_pts + (val["net_rtg_diff"] * 0.45)

            best_w = 0.72
            best_mae = 999.0
            for w in np.linspace(0.70, 0.85, 7):
                mae = mean_absolute_error(val["actual_margin"], w * eff_sp + (1 - w) * ml_sp)
                if mae < best_mae:
                    best_mae = mae
                    best_w = round(float(w), 2)

            res_sp = val["actual_margin"] - (best_w * eff_sp + (1 - best_w) * ml_sp)
            ml_tot = self.model_total.predict(val[features])
            eff_tot = (val["combined_rtg"] / 100.0) * val["expected_pace"]
            res_tot = val["actual_total"] - (best_w * eff_tot + (1 - best_w) * ml_tot)

            v_num = float(self.state.get("version", "DUNK-IA v2.8").split("v")[-1]) + 0.1
            self.state["version"] = f"DUNK-IA v{v_num:.1f}"
            self.state["weight_efficiency"] = best_w
            self.state["weight_ml"] = round(1.0 - best_w, 2)
            self.state["spread_mae"] = round(float(best_mae), 2)
            self.state["total_mae"] = round(float(mean_absolute_error(val["actual_total"], ml_tot)), 2)
            self.state["std_spread"] = round(float(np.clip(np.std(res_sp), 10.2, 13.5)), 2)
            self.state["std_total"] = round(float(np.clip(np.std(res_tot), 12.5, 16.0)), 2)
            self.state["last_calibrated"] = datetime.now(timezone.utc).isoformat()
            self.state.setdefault("calibration_log", []).append({
                "timestamp": self.state["last_calibrated"],
                "version": self.state["version"],
                "w_struct": self.state["weight_efficiency"],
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

    def _parse_nba_injury(self, item: dict) -> dict | None:
        status = str(item.get("status", "Day-To-Day"))
        status_low = status.lower()
        if any(k in status_low for k in ["out", "suspension"]):
            mult = 1.0
        elif "doubtful" in status_low:
            mult = 0.60
        elif any(k in status_low for k in ["day-to-day", "questionable", "probable"]):
            mult = 0.22
        else:
            return None

        athlete = item.get("athlete", {})
        pos = athlete.get("position", {}).get("abbreviation", "") if isinstance(athlete.get("position"), dict) else ""
        name = athlete.get("displayName") or athlete.get("fullName") or ""
        if not name:
            return None

        name_low = name.strip().lower()
        real_base = self.player_impact_map.get(name_low)
        if real_base is None and name_low:
            last_name = name_low.split()[-1]
            matches = [v for k, v in self.player_impact_map.items() if last_name and k.endswith(last_name)]
            real_base = matches[0] if matches else 0.25

        impact = round(real_base * mult, 2)
        chronic = self._is_chronic_injury(item, threshold_days=14)
        if chronic:
            impact = round(impact * 0.20, 2)

        ath_id = str(athlete.get("id", "") or "")
        if not ath_id and isinstance(athlete.get("links"), list):
            for lnk in athlete["links"]:
                href = str(lnk.get("href", ""))
                if "/id/" in href:
                    ath_id = href.split("/id/")[1].split("/")[0]
                    break
        hs_obj = athlete.get("headshot", {})
        headshot = hs_obj.get("href", "") if isinstance(hs_obj, dict) else (
            f"https://a.espncdn.com/i/headshots/nba/players/full/{ath_id}.png" if ath_id else ""
        )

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
        inj_map = {t: [] for t in NBA_TEAMS}
        name_to_abbr = {v[0].lower(): k for k, v in NBA_TEAMS.items()}

        try:
            r = self.http.get("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries", timeout=8)
            for block in r.json().get("injuries", []):
                raw_abbr = block.get("team", {}).get("abbreviation", "") or block.get("abbreviation", "")
                if not raw_abbr:
                    t_name = str(block.get("displayName", "") or block.get("team", {}).get("displayName", "")).lower()
                    raw_abbr = name_to_abbr.get(t_name, "")
                abbr = norm_nba(raw_abbr)
                for item in block.get("injuries", []):
                    item_abbr = abbr or norm_nba(item.get("athlete", {}).get("team", {}).get("abbreviation", ""))
                    if item_abbr not in inj_map:
                        continue
                    parsed = self._parse_nba_injury(item)
                    if parsed:
                        inj_map[item_abbr].append(parsed)
        except Exception as e:
            print(f"[WARN] NBA Injuries Global: {e}")

        for abbr in NBA_TEAMS:
            if inj_map[abbr]:
                inj_map[abbr].sort(key=lambda x: x["impact_pts"], reverse=True)
                continue
            slug = ESPN_NBA_SLUGS.get(abbr, abbr.lower())
            try:
                r_tm = self.http.get(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{slug}/roster", timeout=6)
                for ath in r_tm.json().get("athletes", []):
                    for inj in ath.get("injuries", []):
                        inj_copy = dict(inj)
                        inj_copy["athlete"] = ath
                        parsed = self._parse_nba_injury(inj_copy)
                        if parsed:
                            inj_map[abbr].append(parsed)
                inj_map[abbr].sort(key=lambda x: x["impact_pts"], reverse=True)
            except Exception:
                pass

        self.injuries = inj_map

        try:
            r_news = self.http.get("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/news?lang=es", timeout=8)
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
            print(f"[WARN] NBA News: {e}")

    def _compute_fatigue_profile(self, team_abbr: str, is_away_today: bool, game_date_iso: str = None) -> dict:
        tz_mx = timezone(timedelta(hours=-6))
        if game_date_iso:
            try:
                ref_date = datetime.fromisoformat(game_date_iso.replace("Z", "+00:00")).astimezone(tz_mx).date()
            except Exception:
                ref_date = datetime.now(tz_mx).date()
        else:
            ref_date = datetime.now(tz_mx).date()

        entries = self.recent_schedule_log.get(team_abbr, [])

        is_b2b = team_abbr in self.yesterday_teams and not game_date_iso
        games_last_3_days = 0
        consecutive_away = 1 if is_away_today else 0

        for item in reversed(entries):
            try:
                g_dt = datetime.strptime(item["date"][:10], "%Y-%m-%d").date()
                diff = (ref_date - g_dt).days
                if diff == 1:
                    is_b2b = True
                if 1 <= diff <= 3:
                    games_last_3_days += 1
            except Exception:
                continue

        if is_away_today:
            for item in reversed(entries):
                if item.get("away"):
                    consecutive_away += 1
                else:
                    break

        is_3in4 = is_b2b and games_last_3_days >= 2
        is_long_road = is_away_today and consecutive_away >= 3

        pts_penalty = 0.0
        tags = []
        if is_3in4:
            pts_penalty -= 1.8
            tags.append("3-in-4 Nights")
        elif is_b2b:
            pts_penalty -= 1.4
            tags.append("Back-to-Back")

        if is_long_road:
            pts_penalty -= 0.8
            tags.append(f"Gira Visita #{consecutive_away}")

        return {
            "is_b2b": is_b2b,
            "is_3in4": is_3in4,
            "is_long_road": is_long_road,
            "consecutive_away": consecutive_away,
            "pts_adj": round(pts_penalty, 2),
            "label": " · ".join(tags) if tags else "Descanso normal",
        }

    def simulate_matchup(
        self,
        away_team: str,
        home_team: str,
        market_spread: float = None,
        market_total: float = None,
        custom_adj_home: float = 0.0,
        custom_adj_away: float = 0.0,
        neutral_site: bool = False,
        seed_id: str = None,
        game_date_iso: str = None,
    ):
        hs = self.team_stats.get(home_team)
        as_ = self.team_stats.get(away_team)
        if not hs or not as_:
            return None

        h_inj_list = self.injuries.get(home_team, [])
        a_inj_list = self.injuries.get(away_team, [])
        h_inj_pts = min(5.5, sum(x["impact_pts"] for x in h_inj_list) * 0.55)
        a_inj_pts = min(5.5, sum(x["impact_pts"] for x in a_inj_list) * 0.55)

        h_fat = self._compute_fatigue_profile(home_team, is_away_today=False, game_date_iso=game_date_iso)
        a_fat = self._compute_fatigue_profile(away_team, is_away_today=True, game_date_iso=game_date_iso)
        h_fat_pts = h_fat["pts_adj"]
        a_fat_pts = a_fat["pts_adj"]

        # Motivación / implicación de Playoffs (Eliminado / Comodín / Clasificado · Rotación)
        h_mot = compute_playoff_motivation(self.team_stats, "nba", home_team)
        a_mot = compute_playoff_motivation(self.team_stats, "nba", away_team)
        mot_diff = float(h_mot["pts_adj"]) - float(a_mot["pts_adj"])

        exp_pace = (hs["pace"] + as_["pace"]) / 2.0
        if h_fat["is_3in4"] and a_fat["is_3in4"]:
            exp_pace -= 0.6

        h_off_exp = (hs["ortg"] + as_["drtg"]) / 2.0
        a_off_exp = (as_["ortg"] + hs["drtg"]) / 2.0

        base_hca = 0.0 if neutral_site else float(self.state.get("hca_points", 2.4))
        altitude_bonus = 0.0
        if not neutral_site and home_team in ALTITUDE_TEAMS and away_team not in ALTITUDE_TEAMS:
            altitude_bonus = 1.85 if (a_fat["is_b2b"] or a_fat["is_3in4"]) else 1.35
        hca = base_hca + altitude_bonus

        eff_home_pts = (h_off_exp / 100.0) * exp_pace + (hca / 2.0) - (h_inj_pts * 0.6) + (h_fat_pts * 0.5) + (mot_diff / 2.0) + custom_adj_home
        eff_away_pts = (a_off_exp / 100.0) * exp_pace - (hca / 2.0) - (a_inj_pts * 0.6) + (a_fat_pts * 0.5) - (mot_diff / 2.0) + custom_adj_away

        eff_margin = eff_home_pts - eff_away_pts
        inj_total_drag = (h_inj_pts + a_inj_pts) * 0.30
        eff_total = ((h_off_exp + a_off_exp) / 100.0) * exp_pace - inj_total_drag + custom_adj_home + custom_adj_away

        if self.model_spread is not None and self.model_total is not None:
            X_p = pd.DataFrame([{
                "elo_diff": hs["elo"] - as_["elo"],
                "ortg_diff": hs["ortg"] - as_["ortg"],
                "drtg_diff": as_["drtg"] - hs["drtg"],
                "net_rtg_diff": hs["net_rtg"] - as_["net_rtg"],
                "expected_pace": exp_pace,
                "combined_rtg": (hs["ortg"] + as_["drtg"] + as_["ortg"] + hs["drtg"]) / 2.0,
            }])
            ml_margin = float(self.model_spread.predict(X_p)[0]) + altitude_bonus + mot_diff - h_inj_pts + a_inj_pts + h_fat_pts - a_fat_pts + custom_adj_home - custom_adj_away
            ml_total = float(self.model_total.predict(X_p)[0]) - (inj_total_drag * 0.5) + custom_adj_home + custom_adj_away
        else:
            ml_margin = eff_margin
            ml_total = eff_total

        w_e = max(0.70, float(self.state.get("weight_efficiency", 0.72)))
        w_m = round(1.0 - w_e, 2)
        raw_margin = (w_e * eff_margin) + (w_m * ml_margin)
        raw_total = (w_e * eff_total) + (w_m * ml_total)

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
        sim_margins = rng.normal(loc=proj_margin, scale=float(self.state.get("std_spread", 11.4)), size=25000)
        sim_totals = rng.normal(loc=proj_total, scale=float(self.state.get("std_total", 14.2)), size=25000)

        ties = np.abs(sim_margins) < 0.5
        ot_home = rng.random(size=25000) < (0.5 + 0.02 * proj_margin)
        final_margins = np.where(ties, np.where(ot_home, 4.0, -4.0), sim_margins)
        final_totals = np.where(ties, sim_totals + 18.0, sim_totals)

        prob_home_win = float(np.mean(final_margins > 0))
        prob_away_win = float(np.mean(final_margins < 0))

        est_spread = -round(((hs["elo"] - as_["elo"]) / 28.0 + hca) * 2) / 2.0
        est_total = round(((hs["pf_pg"] + hs["pa_pg"] + as_["pf_pg"] + as_["pa_pg"]) / 2.0) * 2) / 2.0

        line_spread = float(market_spread) if market_spread is not None else est_spread
        line_total = float(market_total) if market_total is not None else est_total

        prob_home_cover = float(np.mean((final_margins + line_spread) > 0))
        prob_away_cover = float(np.mean((final_margins + line_spread) < 0))
        prob_over = float(np.mean(final_totals > line_total))
        prob_under = float(np.mean(final_totals < line_total))

        sim_h = np.maximum(75, np.round((final_totals + final_margins) / 2.0)).astype(int)
        sim_a = np.maximum(75, np.round((final_totals - final_margins) / 2.0)).astype(int)
        pairs = [f"{h}-{a}" for h, a in zip(sim_h, sim_a)]
        vc = pd.Series(pairs).value_counts().head(8)
        top_scores = [{"score": k, "pct": round((v / 25000) * 100, 2)} for k, v in vc.items()]

        return {
            "away_team": away_team,
            "home_team": home_team,
            "proj_home_score": proj_home_pts,
            "proj_away_score": proj_away_pts,
            "fair_spread_home": round(-proj_margin, 1),
            "proj_total": round(proj_total, 1),
            "expected_pace": round(exp_pace, 1),
            "market_spread": line_spread,
            "market_total": line_total,
            "prob_home_win": round(prob_home_win * 100, 2),
            "prob_away_win": round(prob_away_win * 100, 2),
            "prob_home_cover": round(prob_home_cover * 100, 2),
            "prob_away_cover": round(prob_away_cover * 100, 2),
            "prob_over": round(prob_over * 100, 2),
            "prob_under": round(prob_under * 100, 2),
            "home_b2b": h_fat["is_b2b"],
            "away_b2b": a_fat["is_b2b"],
            "home_fatigue": h_fat,
            "away_fatigue": a_fat,
            "home_motivation": h_mot,
            "away_motivation": a_mot,
            "altitude_bonus": round(altitude_bonus, 2),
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
            "top_scores": top_scores,
            "edge_spread": round(abs(-proj_margin - line_spread), 1),
            "edge_total": round(abs(proj_total - line_total), 1),
            "_sim_margins_mean": float(proj_margin),
            "_sim_margins_std": float(self.state.get("std_spread", 11.4)),
            "_sim_totals_mean": float(proj_total),
            "_sim_totals_std": float(self.state.get("std_total", 14.2)),
        }

    def _select_best_pick(self, sim: dict, away: str, home: str):
        sp_h = float(sim["market_spread"])
        sp_a = -sp_h
        tot_line = float(sim["market_total"])

        m_mu = float(sim.get("_sim_margins_mean", (sim["proj_home_score"] - sim["proj_away_score"])))
        m_sd = float(sim.get("_sim_margins_std", 11.4))
        t_mu = float(sim.get("_sim_totals_mean", sim["proj_total"]))
        t_sd = float(sim.get("_sim_totals_std", 14.2))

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

        # ---- 1) MONEYLINE (solo si paga >= 1.47 y probabilidad >= 45%) ----
        ml_cands = []
        if ml_h_odds and float(ml_h_odds) >= 1.47 and sim["prob_home_win"] >= 45.0:
            ml_cands.append({
                "market": "ML", "side": home, "label": f"{home} gana (ML)",
                "prob": sim["prob_home_win"], "odds": float(ml_h_odds),
                "edge": calc_ev(sim["prob_home_win"], float(ml_h_odds), ml_imp_h),
            })
        if ml_a_odds and float(ml_a_odds) >= 1.47 and sim["prob_away_win"] >= 45.0:
            ml_cands.append({
                "market": "ML", "side": away, "label": f"{away} gana (ML)",
                "prob": sim["prob_away_win"], "odds": float(ml_a_odds),
                "edge": calc_ev(sim["prob_away_win"], float(ml_a_odds), 100.0 - ml_imp_h),
            })

        sp_cands = []
        base_h_hook = _to_hook_half(sp_h, push_up=True)
        base_a_hook = _to_hook_half(sp_a, push_up=True)
        base_ph = p_home_sp(base_h_hook)
        base_pa = p_away_sp(base_a_hook)

        if base_ph >= base_pa:
            for delta in [0.0, 1.0]:
                lh = round(base_h_hook + delta, 1)
                is_base = delta == 0.0 and abs(lh - sp_h) < 1e-6
                oh = sp_h_odds if is_base else alt_odds(sp_h_odds, abs(lh - sp_h))
                tag = "" if is_base else " Alt"
                ph = p_home_sp(lh)
                if lh > 8.5:
                    ph = min(ph, 61.9)
                if oh >= 1.47:
                    sp_cands.append({
                        "market": "SPREAD", "side": home, "line": lh,
                        "label": f"{home} {lh:+g} (Spread{tag})",
                        "prob": round(ph, 2), "odds": oh, "edge": calc_ev(ph, oh),
                    })
        else:
            for delta in [0.0, 1.0]:
                la = round(base_a_hook + delta, 1)
                is_base = delta == 0.0 and abs(la - sp_a) < 1e-6
                oa = sp_a_odds if is_base else alt_odds(sp_a_odds, abs(la - sp_a))
                tag = "" if is_base else " Alt"
                pa = p_away_sp(la)
                if la > 8.5:
                    pa = min(pa, 61.9)
                if oa >= 1.47:
                    sp_cands.append({
                        "market": "SPREAD", "side": away, "line": la,
                        "label": f"{away} {la:+g} (Spread{tag})",
                        "prob": round(pa, 2), "odds": oa, "edge": calc_ev(pa, oa),
                    })

        tot_cands = []
        base_ov = _to_hook_half(tot_line, push_up=False)
        base_un = _to_hook_half(tot_line, push_up=True)
        base_pov = p_over_tot(base_ov)
        base_pun = p_under_tot(base_un)

        if base_pov >= base_pun:
            for delta in [0.0, 2.0]:
                l_ov = round(base_ov - delta, 1)
                is_base = delta == 0.0 and abs(l_ov - tot_line) < 1e-6
                o_ov = ov_odds if is_base else alt_odds(ov_odds, abs(tot_line - l_ov))
                tag = "" if is_base else " Alt"
                pov = p_over_tot(l_ov)
                if o_ov >= 1.47:
                    tot_cands.append({
                        "market": "TOTAL", "side": "OVER", "line": l_ov,
                        "label": f"Over {l_ov} Pts{tag}",
                        "prob": pov, "odds": o_ov, "edge": calc_ev(pov, o_ov),
                    })
        else:
            for delta in [0.0, 2.0]:
                l_un = round(base_un + delta, 1)
                is_base = delta == 0.0 and abs(l_un - tot_line) < 1e-6
                o_un = un_odds if is_base else alt_odds(un_odds, abs(l_un - tot_line))
                tag = "" if is_base else " Alt"
                pun = p_under_tot(l_un)
                if o_un >= 1.47:
                    tot_cands.append({
                        "market": "TOTAL", "side": "UNDER", "line": l_un,
                        "label": f"Under {l_un} Pts{tag}",
                        "prob": pun, "odds": o_un, "edge": calc_ev(pun, o_un),
                    })

        def base_score(c: dict) -> float:
            blowout_pen = 4.5 if (c["market"] == "SPREAD" and float(c.get("line", 0.0)) > 8.5) else 0.0
            return (c["prob"] * 0.55) + (max(c["edge"], 0.0) * 2.1) - blowout_pen

        all_cands = ml_cands + sp_cands + tot_cands
        main_cands = [c for c in all_cands if "Alt" not in c.get("label", "")]
        alt_cands = [c for c in all_cands if "Alt" in c.get("label", "")]

        main_viable = [c for c in main_cands if c["prob"] >= 58.0 and (not c["odds"] or float(c["odds"]) >= 1.47)]
        best_main = max(main_viable, key=base_score) if main_viable else (
            max([c for c in main_cands if not c["odds"] or float(c["odds"]) >= 1.47] or main_cands, key=base_score)
            if main_cands else None
        )

        qualified_alts = [
            c for c in alt_cands
            if c["prob"] >= 58.0
            and c.get("odds")
            and float(c["odds"]) >= 1.50
            and (
                best_main is None
                or c["edge"] > best_main["edge"]
                or c["prob"] >= (best_main["prob"] + 3.0)
            )
        ]

        if qualified_alts:
            best_alt = max(qualified_alts, key=base_score)
            if best_main is None or base_score(best_alt) >= base_score(best_main):
                return best_alt

        if best_main:
            return best_main
        return max(all_cands, key=base_score)

    def _eval_outcome(self, pick: dict, status: str, h_score: int, a_score: int, sim: dict, h_abbr: str):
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
            "confiable": self._summarize_parlay(f"PARLAY DUNK-IA CONFIABLE ({date_label})", to_legs(safe_games)) if len(safe_games) >= 2 else None,
            "arriesgado": self._summarize_parlay(f"PARLAY DUNK-IA ARRIESGADO ({date_label})", to_legs(risky_games)) if risky_games else None,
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

    def _fetch_espn_nba_date(self, date_yyyymmdd: str):
        url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={date_yyyymmdd}"
        r = self.http.get(url, timeout=10)
        events = r.json().get("events", [])
        if not events:
            return []

        now_utc = datetime.now(timezone.utc)
        pre_events = [e for e in events if e["competitions"][0]["status"]["type"]["state"] == "pre"]
        odds_api_map = self.odds_provider.get_sport_odds_map("nba", has_upcoming_games=len(pre_events) > 0)

        out = []
        vault_dirty = False
        for ev in events:
            gid = str(ev["id"])
            comp = ev["competitions"][0]
            st_type = comp["status"]["type"]["state"]
            st_detail = comp["status"]["type"]["shortDetail"]
            home_c = next(c for c in comp["competitors"] if c["homeAway"] == "home")
            away_c = next(c for c in comp["competitors"] if c["homeAway"] == "away")
            h_abbr = norm_nba(home_c["team"]["abbreviation"])
            a_abbr = norm_nba(away_c["team"]["abbreviation"])
            h_score = int(home_c.get("score", 0) or 0)
            a_score = int(away_c.get("score", 0) or 0)
            neutral = bool(comp.get("neutralSite", False))
            notes = comp.get("notes", [])
            comp_label = notes[0].get("headline", "NBA REGULAR") if notes else "NBA REGULAR"
            if "cup" in comp_label.lower():
                comp_label = "EMIRATES NBA CUP"

            try:
                ev_kickoff = datetime.fromisoformat(ev["date"].replace("Z", "+00:00"))
            except Exception:
                ev_kickoff = now_utc
            should_lock_game = now_utc >= (ev_kickoff - timedelta(hours=4))

            locked = self.vault.get_game("nba", gid, f"{h_abbr}_{a_abbr}")

            if st_type in ["in", "post"]:
                if locked:
                    sim = locked["simulation"]
                    best_pick = locked["best_pick"]
                    if not sim.get("lock_hash"):
                        seal = build_lock_seal(gid, best_pick["label"], best_pick["prob"])
                        sim.update({"is_locked": True, **seal})
                else:
                    sim = self.simulate_matchup(a_abbr, h_abbr, neutral_site=neutral, seed_id=gid, game_date_iso=ev["date"])
                    if not sim:
                        continue
                    best_pick = self._select_best_pick(sim, a_abbr, h_abbr)
                    seal = build_lock_seal(gid, best_pick["label"], best_pick["prob"])
                    sim.update({"odds_source": "Modelo NBA (Reconstruido)", "is_locked": True, **seal})
            else:
                if locked and should_lock_game and "Reconstruido" not in locked.get("simulation", {}).get("odds_source", ""):
                    sim = locked["simulation"]
                    best_pick = locked["best_pick"]
                    if not sim.get("lock_hash"):
                        seal = build_lock_seal(gid, best_pick["label"], best_pick["prob"])
                        sim.update({"is_locked": True, **seal})
                else:
                    espn_fb = OddsProvider.extract_espn_fallback(comp, "nba")
                    api_q = odds_api_map.get(f"{a_abbr}_{h_abbr}", {})

                    mkt_sp = api_q.get("spread_line") if api_q.get("spread_line") is not None else espn_fb["spread_line"]
                    mkt_tot = api_q.get("total_line") if api_q.get("total_line") is not None else espn_fb["total_line"]

                    sim = self.simulate_matchup(
                        a_abbr, h_abbr,
                        market_spread=mkt_sp, market_total=mkt_tot,
                        neutral_site=neutral, seed_id=gid,
                        game_date_iso=ev["date"],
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
                        self.vault.save_game("nba", gid, {"simulation": sim, "best_pick": best_pick}, flush=False)
                        vault_dirty = True

            sim["home_last5"] = self.team_stats.get(h_abbr, {}).get("last5", sim.get("home_last5", []))
            sim["away_last5"] = self.team_stats.get(a_abbr, {}).get("last5", sim.get("away_last5", []))

            sim_clean = {k: v for k, v in sim.items() if not k.startswith("_")}
            audit_status = self._eval_outcome(best_pick, st_type, h_score, a_score, sim, h_abbr)
            out.append({
                "game_id": gid,
                "date_str": date_yyyymmdd,
                "kickoff": ev["date"],
                "competition": comp_label,
                "status": st_type,
                "status_detail": st_detail,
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

    def _get_teams_played_on_date(self, date_yyyymmdd: str) -> set:
        try:
            url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={date_yyyymmdd}"
            events = self.http.get(url, timeout=6).json().get("events", [])
            teams = set()
            for ev in events:
                for c in ev["competitions"][0]["competitors"]:
                    teams.add(norm_nba(c["team"]["abbreviation"]))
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
            yest_games = self._fetch_espn_nba_date(yest)

            self.yesterday_teams = {g["home_team"] for g in yest_games} | {g["away_team"] for g in yest_games}
            today_games = self._fetch_espn_nba_date(today)
            tomo_games = self._fetch_espn_nba_date(tomo)

            today_by_id = {g["game_id"]: g for g in today_games}
            reconciled_yest = []
            for yg in yest_games:
                if yg.get("status") != "post" and yg["game_id"] in today_by_id:
                    reconciled_yest.append(today_by_id[yg["game_id"]])
                else:
                    reconciled_yest.append(yg)
            yest_games = reconciled_yest

            self.upcoming_games = today_games + tomo_games
            print(f"[DUNK-IA] Cartelera sincronizada -> Ayer: {len(yest_games)}, Hoy: {len(today_games)}, Mañana: {len(tomo_games)}")

            today_lbl = now_mx.strftime("%d %b").upper()
            tomo_lbl = (now_mx + timedelta(days=1)).strftime("%d %b").upper()
            yest_lbl = (now_mx - timedelta(days=1)).strftime("%d %b").upper()

            self.daily_parlays = {
                "today": self._build_daily_parlays(today_games, f"HOY {today_lbl}"),
                "tomorrow": self._build_daily_parlays(tomo_games, f"MAÑANA {tomo_lbl}"),
            }

            saved_days = self.vault.get_all_periods("nba")
            existing_yest = saved_days.get(yest, {})
            has_pending_yest = any(g.get("status") != "post" for g in existing_yest.get("games", []))

            if yest_games and (not existing_yest or has_pending_yest):
                self.vault.save_period_snapshot("nba", yest, {
                    "date_key": yest,
                    "label": yest_lbl,
                    "tag": "AUDITADA (FINALIZADA)",
                    "games": yest_games,
                    "parlays": self._build_daily_parlays(yest_games, yest_lbl),
                })

            saved_days = self.vault.get_all_periods("nba")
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
                active_blocks.append({"label": f"HOY {today_lbl}", "tag": "JORNADA EN CURSO", "games": today_games, "parlays": self.daily_parlays["today"]})
            if tomo_games:
                active_blocks.append({"label": f"MAÑANA {tomo_lbl}", "tag": "PRÓXIMA (PENDIENTE)", "games": tomo_games, "parlays": self.daily_parlays["tomorrow"]})

            self.audit_days = past_blocks + active_blocks
        except Exception as e:
            import traceback
            print(f"[WARN] NBA Schedule Sync: {e}")
            traceback.print_exc()

    def run_full_pipeline(self):
        self.fetch_player_stats_map()
        hist = self.fetch_nba_standings_and_history()
        self.train_and_recalibrate(hist)
        self.fetch_injuries_and_news()
        self.sync_live_schedule_and_audit()
