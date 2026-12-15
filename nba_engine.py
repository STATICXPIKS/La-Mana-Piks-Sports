import os
import json
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error
from odds_provider import OddsProvider
from season_vault import SeasonVault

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
    return mapping.get(str(abbr).upper(), str(abbr).upper())


class DunkEngine:
    def __init__(self):
        self.state = self._load_json(NBA_STATE_FILE, {
            "version": "DUNK-IA v2.2",
            "weight_efficiency": 0.62,
            "weight_ml": 0.38,
            "home_court_adv": 2.4,
            "std_spread": 12.6,
            "std_total": 14.8,
            "spread_mae": 8.6,
            "total_mae": 10.9,
            "last_calibrated": datetime.now(timezone.utc).isoformat(),
            "calibration_log": [],
        })
        self.vault = SeasonVault()
        self.odds_provider = OddsProvider()
        self.team_stats = {}
        self.elo_ratings = {t: 1500.0 for t in NBA_TEAMS}
        self.model_spread = None
        self.model_total = None
        self.injuries = {}
        self.news = []
        self.upcoming_games = []
        self.daily_parlays = {}
        self.audit_days = []
        self.team_recent_dates = {t: [] for t in NBA_TEAMS}
        self.cup_total_delta = 0.0

    def _load_json(self, path, default):
        if os.path.exists(path):
            try:
                with open(path, "r") as f:
                    return json.load(f)
            except Exception:
                pass
        return default

    def _save_state(self):
        with open(NBA_STATE_FILE, "w") as f:
            json.dump(self.state, f, indent=2)

    def fetch_nba_data_and_elo(self):
        hist_games = []
        for season_year, start_dt, end_dt in [
            (2026, datetime(2025, 10, 21), datetime(2026, 4, 15)),
            (2027, datetime(2026, 10, 20), datetime.now() - timedelta(days=1)),
        ]:
            curr = start_dt
            while curr <= end_dt:
                step = 2 if season_year == 2026 else 1
                d_str = curr.strftime("%Y%m%d")
                try:
                    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d_str}"
                    evs = requests.get(url, timeout=6).json().get("events", [])
                    for ev in evs:
                        comp = ev["competitions"][0]
                        if comp["status"]["type"]["state"] != "post":
                            continue
                        notes = " ".join([n.get("headline", "") for n in comp.get("notes", [])]).upper()
                        is_cup = ("CUP" in notes) or ("EMIRATES" in notes)
                        home_c = next(c for c in comp["competitors"] if c["homeAway"] == "home")
                        away_c = next(c for c in comp["competitors"] if c["homeAway"] == "away")
                        h = norm_nba(home_c["team"]["abbreviation"])
                        a = norm_nba(away_c["team"]["abbreviation"])
                        if h in NBA_TEAMS and a in NBA_TEAMS:
                            hist_games.append({
                                "game_id": ev["id"],
                                "season": season_year,
                                "date": ev["date"][:10],
                                "is_cup": int(is_cup),
                                "home_team": h,
                                "away_team": a,
                                "home_score": int(home_c.get("score", 0)),
                                "away_score": int(away_c.get("score", 0)),
                            })
                except Exception:
                    pass
                curr += timedelta(days=step)

        if not hist_games:
            return pd.DataFrame()

        df_games = pd.DataFrame(hist_games).drop_duplicates(subset=["game_id"]).sort_values("date")
        df_games["total_pts"] = df_games["home_score"] + df_games["away_score"]
        cup_df = df_games[df_games["is_cup"] == 1]
        reg_df = df_games[df_games["is_cup"] == 0]
        if len(cup_df) >= 10 and len(reg_df) >= 20:
            self.cup_total_delta = float(np.clip(cup_df["total_pts"].mean() - reg_df["total_pts"].mean(), -3.0, 3.5))
        else:
            self.cup_total_delta = 0.0

        if len(df_games) >= 40:
            real_hca = float((df_games["home_score"] - df_games["away_score"]).mean())
            self.state["home_court_adv"] = round(float(np.clip(real_hca, 1.5, 3.4)), 2)

        elo = {t: 1500.0 for t in NBA_TEAMS}
        curr_s = 2026
        elo_rows = []
        for _, row in df_games.iterrows():
            if row["season"] != curr_s:
                elo = {t: 1500.0 + 0.75 * (r - 1500.0) for t, r in elo.items()}
                curr_s = row["season"]
            h, a = row["home_team"], row["away_team"]
            elo_rows.append({"game_id": row["game_id"], "home_elo_pre": elo[h], "away_elo_pre": elo[a]})
            hca_elo = self.state["home_court_adv"] * 26.0
            exp_h = 1.0 / (1.0 + 10.0 ** ((elo[a] - (elo[h] + hca_elo)) / 400.0))
            act_h = 1.0 if row["home_score"] > row["away_score"] else 0.0
            margin = abs(row["home_score"] - row["away_score"])
            mov = ((margin + 3.0) ** 0.78) / (7.5 + 0.006 * abs(elo[h] - elo[a]))
            delta = 18.0 * mov * (act_h - exp_h)
            elo[h] += delta
            elo[a] -= delta

        self.elo_ratings = elo
        df_curr = df_games[df_games["season"] == 2027]
        if len(df_curr) < 30:
            df_curr = df_games
        league_avg_ppg = float(df_curr["total_pts"].mean() / 2.0)

        for team in NBA_TEAMS:
            tg = df_curr[(df_curr["home_team"] == team) | (df_curr["away_team"] == team)].sort_values("date")
            if tg.empty:
                continue

            self.team_recent_dates[team] = list(tg["date"].tail(6))
            wins, losses, pf, pa = 0, 0, 0, 0
            home_margins, away_margins = [], []
            recent_pf, recent_pa, recent_margins = [], [], []

            for _, r in tg.iterrows():
                is_h = r["home_team"] == team
                s_for = int(r["home_score"] if is_h else r["away_score"])
                s_agt = int(r["away_score"] if is_h else r["home_score"])
                pf += s_for
                pa += s_agt
                m = s_for - s_agt
                recent_pf.append(s_for)
                recent_pa.append(s_agt)
                recent_margins.append(m)
                if is_h:
                    home_margins.append(m)
                else:
                    away_margins.append(m)
                if s_for > s_agt:
                    wins += 1
                else:
                    losses += 1

            gp = max(wins + losses, 1)
            pf_season = pf / gp
            pa_season = pa / gp
            pf_l10 = float(np.mean(recent_pf[-10:])) if recent_pf else pf_season
            pa_l10 = float(np.mean(recent_pa[-10:])) if recent_pa else pa_season

            pf_blend = 0.60 * pf_l10 + 0.40 * pf_season
            pa_blend = 0.60 * pa_l10 + 0.40 * pa_season

            pace = round(99.0 + ((pf_blend + pa_blend) - (2.0 * league_avg_ppg)) * 0.24, 1)
            ortg = (pf_blend / pace) * 100.0
            drtg = (pa_blend / pace) * 100.0
            net_rtg = ortg - drtg
            l10_net = float(np.mean(recent_margins[-10:])) if recent_margins else 0.0
            home_split = float(np.mean(home_margins[-12:])) if home_margins else self.state["home_court_adv"]
            away_split = float(np.mean(away_margins[-12:])) if away_margins else -self.state["home_court_adv"]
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
                "pf_pg": round(pf_blend, 1),
                "pa_pg": round(pa_blend, 1),
                "pace": pace,
                "ortg": round(ortg, 1),
                "drtg": round(drtg, 1),
                "net_rtg": round(net_rtg, 1),
                "l10_margin": round(l10_net, 1),
                "home_net": round(home_split, 1),
                "away_net": round(away_split, 1),
                "elo": round(self.elo_ratings[team], 1),
                "pyth_pct": round(pyth * 100, 1),
            }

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
                "l10_diff": hs["l10_margin"] - as_["l10_margin"],
                "split_edge": hs["home_net"] - as_["away_net"],
                "combined_pace": (hs["pace"] + as_["pace"]) / 2.0,
                "combined_ortg": hs["ortg"] + as_["ortg"],
                "combined_drtg": hs["drtg"] + as_["drtg"],
                "is_cup": g.get("is_cup", 0),
                "actual_margin": g["home_score"] - g["away_score"],
                "actual_total": g["home_score"] + g["away_score"],
            })

        df_ml = pd.DataFrame(rows)
        features = ["elo_diff", "l10_diff", "split_edge", "combined_pace", "combined_ortg", "combined_drtg", "is_cup"]
        X = df_ml[features]
        self.model_spread = lgb.LGBMRegressor(n_estimators=110, learning_rate=0.035, max_depth=3, num_leaves=8, min_child_samples=15, random_state=42, verbose=-1)
        self.model_total = lgb.LGBMRegressor(n_estimators=110, learning_rate=0.035, max_depth=3, num_leaves=8, min_child_samples=15, random_state=42, verbose=-1)
        self.model_spread.fit(X, df_ml["actual_margin"])
        self.model_total.fit(X, df_ml["actual_total"])

        val = df_ml.tail(90).copy()
        if len(val) >= 25:
            ml_margin = self.model_spread.predict(val[features])
            eff_margin = (val["elo_diff"] / 28.0) + self.state["home_court_adv"] + (val["split_edge"] * 0.25)
            best_w = self.state["weight_efficiency"]
            best_mae = 999.0
            for w in np.linspace(0.45, 0.80, 8):
                mae = mean_absolute_error(val["actual_margin"], w * eff_margin + (1 - w) * ml_margin)
                if mae < best_mae:
                    best_mae = mae
                    best_w = round(float(w), 2)

            res_spread = val["actual_margin"] - (best_w * eff_margin + (1 - best_w) * ml_margin)
            ml_total = self.model_total.predict(val[features])
            res_total = val["actual_total"] - ml_total

            v_num = max(2.2, float(self.state["version"].split("v")[-1]) + 0.1)
            self.state["version"] = f"DUNK-IA v{v_num:.1f}"
            self.state["weight_efficiency"] = best_w
            self.state["weight_ml"] = round(1.0 - best_w, 2)
            self.state["spread_mae"] = round(float(best_mae), 2)
            self.state["total_mae"] = round(float(mean_absolute_error(val["actual_total"], ml_total)), 2)
            self.state["std_spread"] = round(float(np.clip(np.std(res_spread), 11.8, 14.5)), 2)
            self.state["std_total"] = round(float(np.clip(np.std(res_total), 13.5, 16.5)), 2)
            self.state["last_calibrated"] = datetime.now(timezone.utc).isoformat()
            self.state["calibration_log"].append({
                "timestamp": self.state["last_calibrated"],
                "version": self.state["version"],
                "w_struct": self.state["weight_efficiency"],
                "w_ml": self.state["weight_ml"],
                "spread_mae": self.state["spread_mae"],
            })
            self.state["calibration_log"] = self.state["calibration_log"][-15:]
            self._save_state()

    def _estimate_player_war(self, athlete: dict, status_low: str) -> float:
        pos = athlete.get("position", {}).get("abbreviation", "") if isinstance(athlete.get("position"), dict) else ""
        ppg = 0.0
        apg = 0.0
        for st in athlete.get("statistics", []):
            name = str(st.get("name", "")).lower()
            val = float(st.get("value", 0) or 0)
            if "avgpoints" in name or name == "points":
                ppg = val
            elif "avgassists" in name or name == "assists":
                apg = val

        if ppg > 0:
            base_pts = (ppg * 0.18) + (apg * 0.12)
        else:
            exp = int(athlete.get("experience", {}).get("years", 2) or 2) if isinstance(athlete.get("experience"), dict) else 2
            base_pts = 2.4 if pos in ["PG", "G", "SF", "PF", "C"] and exp >= 3 else 1.5

        base_pts = float(np.clip(base_pts, 0.9, 5.2))
        if "out" in status_low:
            mult = 1.0
        elif "doubtful" in status_low:
            mult = 0.72
        else:
            mult = 0.28
        return round(base_pts * mult, 2)

    def _parse_nba_injury(self, item: dict) -> dict | None:
        status = str(item.get("status", "Day-To-Day"))
        status_low = status.lower()
        if any(k in status_low for k in ["injured reserve", "ir"]):
            return None
        if not any(k in status_low for k in ["out", "doubtful", "questionable", "day-to-day"]):
            return None
        athlete = item.get("athlete", {})
        pos = athlete.get("position", {}).get("abbreviation", "") if isinstance(athlete.get("position"), dict) else ""
        name = athlete.get("displayName") or athlete.get("fullName") or "Jugador"
        impact = self._estimate_player_war(athlete, status_low)
        return {"player": name, "pos": pos, "status": status, "impact_pts": impact}

    def fetch_injuries_and_news(self):
        inj_map = {t: [] for t in NBA_TEAMS}
        name_to_abbr = {v[0].lower(): k for k, v in NBA_TEAMS.items()}

        try:
            r = requests.get("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries", timeout=8)
            for block in r.json().get("injuries", []):
                raw_abbr = block.get("team", {}).get("abbreviation", "") or block.get("abbreviation", "")
                if not raw_abbr:
                    t_name = str(block.get("displayName", "") or block.get("team", {}).get("displayName", "")).lower()
                    raw_abbr = name_to_abbr.get(t_name, "")
                abbr = norm_nba(raw_abbr)

                for item in block.get("injuries", []):
                    athlete = item.get("athlete", {})
                    item_abbr = abbr
                    if not item_abbr:
                        a_team = athlete.get("team", {})
                        item_abbr = norm_nba(a_team.get("abbreviation", ""))
                    if item_abbr not in inj_map:
                        continue
                    parsed = self._parse_nba_injury(item)
                    if parsed:
                        inj_map[item_abbr].append(parsed)
        except Exception as e:
            print(f"[WARN] NBA Injuries Global: {e}")

        espn_slug = {"GSW": "gs", "NOP": "no", "NYK": "ny", "SAS": "sa", "UTA": "utah", "WAS": "wsh"}
        for abbr in NBA_TEAMS:
            if inj_map[abbr]:
                inj_map[abbr].sort(key=lambda x: x["impact_pts"], reverse=True)
                continue
            try:
                slug = espn_slug.get(abbr, abbr.lower())
                r_tm = requests.get(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{slug}/roster", timeout=6)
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
            r_news = requests.get("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/news?lang=es", timeout=8)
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

    def _compute_fatigue_adjustment(self, team: str, is_away: bool, game_date_str: str = None) -> tuple[float, bool]:
        dates = self.team_recent_dates.get(team, [])
        if not dates:
            return 0.0, False
        try:
            ref_dt = datetime.strptime(game_date_str[:10], "%Y-%m-%d") if game_date_str else datetime.now()
            parsed_dts = [datetime.strptime(d[:10], "%Y-%m-%d") for d in dates if d[:10] < ref_dt.strftime("%Y-%m-%d")]
            if not parsed_dts:
                return 0.0, False
            last_dt = max(parsed_dts)
            rest_days = (ref_dt - last_dt).days
            games_in_4_days = sum(1 for d in parsed_dts if (ref_dt - d).days <= 3)

            is_b2b = rest_days == 1
            adj = 0.0
            if is_b2b:
                adj -= 2.4 if is_away else 1.9
            if games_in_4_days >= 2:
                adj -= 1.3
            if rest_days >= 3:
                adj += 0.7
            return round(adj, 2), is_b2b
        except Exception:
            return 0.0, False

    def simulate_matchup(
        self,
        away_team: str,
        home_team: str,
        market_spread: float = None,
        market_total: float = None,
        custom_adj_home: float = 0.0,
        custom_adj_away: float = 0.0,
        is_nba_cup: bool = False,
        seed_id: str = None,
        game_date_str: str = None,
    ):
        hs = self.team_stats.get(home_team)
        as_ = self.team_stats.get(away_team)
        if not hs or not as_:
            return None

        league_avg_ortg = float(np.mean([x["ortg"] for x in self.team_stats.values()]))
        league_avg_total = float(np.mean([x["pf_pg"] + x["pa_pg"] for x in self.team_stats.values()]))

        h_inj_list = self.injuries.get(home_team, [])
        a_inj_list = self.injuries.get(away_team, [])
        h_inj_pts = min(4.0, sum(x["impact_pts"] for x in h_inj_list[:5]) * 0.45)
        a_inj_pts = min(4.0, sum(x["impact_pts"] for x in a_inj_list[:5]) * 0.45)

        h_fat_adj, h_b2b = self._compute_fatigue_adjustment(home_team, is_away=False, game_date_str=game_date_str)
        a_fat_adj, a_b2b = self._compute_fatigue_adjustment(away_team, is_away=True, game_date_str=game_date_str)
        cup_adj = self.cup_total_delta if is_nba_cup else 0.0

        expected_pace = (hs["pace"] + as_["pace"]) / 2.0
        h_exp_ortg = hs["ortg"] + (as_["drtg"] - league_avg_ortg)
        a_exp_ortg = as_["ortg"] + (hs["drtg"] - league_avg_ortg)

        elo_margin = (hs["elo"] - as_["elo"]) / 28.0
        net_margin = (h_exp_ortg - a_exp_ortg) * expected_pace / 100.0
        split_margin = (hs["home_net"] - as_["away_net"]) * 0.22

        eff_margin = (
            (0.42 * elo_margin)
            + (0.38 * net_margin)
            + (0.20 * split_margin)
            + self.state["home_court_adv"]
            - h_inj_pts
            + a_inj_pts
            + h_fat_adj
            - a_fat_adj
            + custom_adj_home
            - custom_adj_away
        )
        eff_total = ((h_exp_ortg + a_exp_ortg) * expected_pace / 100.0) + cup_adj - (h_inj_pts + a_inj_pts) * 0.30 + (h_fat_adj + a_fat_adj) * 0.30 + custom_adj_home + custom_adj_away

        if self.model_spread is not None and self.model_total is not None:
            X_p = pd.DataFrame([{
                "elo_diff": hs["elo"] - as_["elo"],
                "l10_diff": hs["l10_margin"] - as_["l10_margin"],
                "split_edge": hs["home_net"] - as_["away_net"],
                "combined_pace": expected_pace,
                "combined_ortg": hs["ortg"] + as_["ortg"],
                "combined_drtg": hs["drtg"] + as_["drtg"],
                "is_cup": int(is_nba_cup),
            }])
            ml_margin = float(self.model_spread.predict(X_p)[0]) - h_inj_pts + a_inj_pts + h_fat_adj - a_fat_adj + custom_adj_home - custom_adj_away
            ml_total = float(self.model_total.predict(X_p)[0]) + cup_adj - (h_inj_pts + a_inj_pts) * 0.30 + custom_adj_home + custom_adj_away
        else:
            ml_margin = eff_margin
            ml_total = eff_total

        w_e = self.state["weight_efficiency"]
        w_m = self.state["weight_ml"]
        raw_margin = (w_e * eff_margin) + (w_m * ml_margin)
        raw_total = (w_e * eff_total) + (w_m * ml_total)

        if market_spread is not None:
            proj_margin = (0.65 * raw_margin) + (0.35 * (-float(market_spread)))
        else:
            proj_margin = raw_margin

        # Anclaje bayesiano del total al mercado real (55% línea / 45% modelo) para evitar sesgo al Under
        if market_total is not None:
            proj_total = (0.45 * raw_total) + (0.55 * float(market_total))
        else:
            proj_total = (0.75 * raw_total) + (0.25 * league_avg_total)

        proj_home_pts = round((proj_total + proj_margin) / 2.0, 1)
        proj_away_pts = round((proj_total - proj_margin) / 2.0, 1)

        rng = np.random.default_rng(abs(hash(seed_id)) % (2**32) if seed_id else None)
        sim_margins = rng.normal(loc=proj_margin, scale=self.state["std_spread"], size=25000)
        sim_totals = rng.normal(loc=proj_total, scale=self.state["std_total"], size=25000)

        prob_home_win = float(np.mean(sim_margins > 0))
        prob_away_win = float(np.mean(sim_margins < 0))

        est_spread = -round((elo_margin + self.state["home_court_adv"]) * 2) / 2.0
        est_total = round(((hs["pf_pg"] + hs["pa_pg"] + as_["pf_pg"] + as_["pa_pg"]) / 2.0) * 2) / 2.0
        if est_total < 190:
            est_total = round(league_avg_total * 2) / 2.0

        line_spread = float(market_spread) if market_spread is not None else est_spread
        line_total = float(market_total) if market_total is not None else est_total

        prob_home_cover = float(np.mean((sim_margins + line_spread) > 0))
        prob_away_cover = float(np.mean((sim_margins + line_spread) < 0))
        prob_over = float(np.mean(sim_totals > line_total))
        prob_under = float(np.mean(sim_totals < line_total))

        sim_h = np.round((sim_totals + sim_margins) / 2.0).astype(int)
        sim_a = np.round((sim_totals - sim_margins) / 2.0).astype(int)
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
            "expected_pace": round(expected_pace, 1),
            "market_spread": line_spread,
            "market_total": line_total,
            "prob_home_win": round(prob_home_win * 100, 2),
            "prob_away_win": round(prob_away_win * 100, 2),
            "prob_home_cover": round(prob_home_cover * 100, 2),
            "prob_away_cover": round(prob_away_cover * 100, 2),
            "prob_over": round(prob_over * 100, 2),
            "prob_under": round(prob_under * 100, 2),
            "home_b2b": h_b2b,
            "away_b2b": a_b2b,
            "is_nba_cup": is_nba_cup,
            "home_injury_pts": round(h_inj_pts, 1),
            "away_injury_pts": round(a_inj_pts, 1),
            "home_injuries_top": [f"{x['player']} ({x['pos']} · {x['status']})" for x in h_inj_list[:5]],
            "away_injuries_top": [f"{x['player']} ({x['pos']} · {x['status']})" for x in a_inj_list[:5]],
            "top_scores": top_scores,
            "edge_spread": round(abs(-proj_margin - line_spread), 1),
            "edge_total": round(abs(proj_total - line_total), 1),
        }

    def _select_best_pick(self, sim: dict, away: str, home: str):
        sp_h = sim["market_spread"]
        sp_a = -sp_h

        def calc_ev(prob_pct, dec_odds, fallback_imp):
            if dec_odds and dec_odds > 1.01:
                return round(((prob_pct / 100.0) * dec_odds - 1.0) * 100.0, 2)
            return round(prob_pct - fallback_imp, 2)

        ml_imp_h = min(85.0, max(15.0, 50.0 - sp_h * 3.0))
        cands = [
            {"market": "SPREAD", "side": home, "label": f"{home} {sp_h:+g} (Spread)", "prob": sim["prob_home_cover"],
             "odds": sim.get("spread_home_odds"), "edge": calc_ev(sim["prob_home_cover"], sim.get("spread_home_odds"), 52.38)},
            {"market": "SPREAD", "side": away, "label": f"{away} {sp_a:+g} (Spread)", "prob": sim["prob_away_cover"],
             "odds": sim.get("spread_away_odds"), "edge": calc_ev(sim["prob_away_cover"], sim.get("spread_away_odds"), 52.38)},
            {"market": "ML", "side": home, "label": f"{home} gana (ML)", "prob": sim["prob_home_win"],
             "odds": sim.get("ml_home_odds"), "edge": calc_ev(sim["prob_home_win"], sim.get("ml_home_odds"), ml_imp_h)},
            {"market": "ML", "side": away, "label": f"{away} gana (ML)", "prob": sim["prob_away_win"],
             "odds": sim.get("ml_away_odds"), "edge": calc_ev(sim["prob_away_win"], sim.get("ml_away_odds"), 100.0 - ml_imp_h)},
        ]

        # Solo incluye Over/Under si hay una ventaja real >= 4.5 pts respecto a la línea
        if abs(sim["proj_total"] - sim["market_total"]) >= 4.5:
            cands.extend([
                {"market": "TOTAL", "side": "OVER", "label": f"Over {sim['market_total']} Pts", "prob": min(74.0, sim["prob_over"]),
                 "odds": sim.get("over_odds"), "edge": calc_ev(min(74.0, sim["prob_over"]), sim.get("over_odds"), 52.38)},
                {"market": "TOTAL", "side": "UNDER", "label": f"Under {sim['market_total']} Pts", "prob": min(74.0, sim["prob_under"]),
                 "odds": sim.get("under_odds"), "edge": calc_ev(min(74.0, sim["prob_under"]), sim.get("under_odds"), 52.38)},
            ])

        # Exige cuota mínima >= 1.52 (-192) para evitar momios demasiado bajos en favoritos ML
        viable = [c for c in cands if c["prob"] >= 54.5 and c["edge"] > 1.5 and (not c["odds"] or c["odds"] >= 1.52)]
        if viable:
            return max(viable, key=lambda x: x["prob"] * 0.65 + x["edge"] * 1.2)
        non_cheap = [c for c in cands if not c["odds"] or c["odds"] >= 1.50]
        pool = non_cheap if non_cheap else cands
        return max(pool, key=lambda x: x["prob"])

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

        high_conf_pool = [l for l in legs_all if l["prob"] >= 63.0]
        top3 = high_conf_pool[:3] if len(high_conf_pool) >= 3 else legs_all[: min(3, len(legs_all))]

        if len(high_conf_pool) >= 5:
            risky_legs = high_conf_pool[: min(7, len(high_conf_pool))]
        else:
            risky_legs = high_conf_pool if high_conf_pool else legs_all[: min(5, len(legs_all))]

        return {
            "confiable": self._summarize_parlay(f"PARLAY DUNK-IA CONFIABLE ({date_label})", top3),
            "arriesgado": self._summarize_parlay(f"PARLAY DUNK-IA ARRIESGADO ({date_label})", risky_legs),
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
        r = requests.get(url, timeout=8)
        events = r.json().get("events", [])
        if not events:
            return []

        # Sella los picks de la jornada únicamente cuando faltan 4 horas o menos para el primer juego del día
        now_utc = datetime.now(timezone.utc)
        kickoffs = []
        for ev in events:
            try:
                kickoffs.append(datetime.fromisoformat(ev["date"].replace("Z", "+00:00")))
            except Exception:
                pass
        first_kickoff = min(kickoffs) if kickoffs else now_utc
        should_lock_day = now_utc >= (first_kickoff - timedelta(hours=4))

        pre_events = [e for e in events if e["competitions"][0]["status"]["type"]["state"] == "pre"]
        odds_api_map = self.odds_provider.get_sport_odds_map("nba", has_upcoming_games=len(pre_events) > 0)

        out = []
        vault_dirty = False
        for ev in events:
            gid = str(ev["id"])
            comp = ev["competitions"][0]
            notes = " ".join([n.get("headline", "") for n in comp.get("notes", [])]).upper()
            is_cup = ("CUP" in notes) or ("EMIRATES" in notes)
            st_type = comp["status"]["type"]["state"]
            home_c = next(c for c in comp["competitors"] if c["homeAway"] == "home")
            away_c = next(c for c in comp["competitors"] if c["homeAway"] == "away")
            h_abbr = norm_nba(home_c["team"]["abbreviation"])
            a_abbr = norm_nba(away_c["team"]["abbreviation"])
            h_score = int(home_c.get("score", 0))
            a_score = int(away_c.get("score", 0))
            g_date = ev.get("date", "")[:10]

            locked = self.vault.get_game("nba", gid, f"{h_abbr}_{a_abbr}")

            if st_type in ["in", "post"]:
                if locked:
                    sim = locked["simulation"]
                    best_pick = locked["best_pick"]
                else:
                    sim = self.simulate_matchup(a_abbr, h_abbr, is_nba_cup=is_cup, seed_id=gid, game_date_str=g_date)
                    if not sim:
                        continue
                    sim["odds_source"] = "Modelo NBA (Reconstruido)"
                    best_pick = self._select_best_pick(sim, a_abbr, h_abbr)
                    self.vault.save_game("nba", gid, {"simulation": sim, "best_pick": best_pick}, flush=False)
                    vault_dirty = True
            else:
                if locked and "Reconstruido" not in locked.get("simulation", {}).get("odds_source", ""):
                    sim = locked["simulation"]
                    best_pick = locked["best_pick"]
                else:
                    espn_fb = OddsProvider.extract_espn_fallback(comp, "nba")
                    api_q = odds_api_map.get(f"{a_abbr}_{h_abbr}", {})

                    mkt_sp = api_q.get("spread_line") if api_q.get("spread_line") is not None else espn_fb["spread_line"]
                    mkt_tot = api_q.get("total_line") if api_q.get("total_line") is not None else espn_fb["total_line"]

                    sim = self.simulate_matchup(
                        a_abbr, h_abbr,
                        market_spread=mkt_sp,
                        market_total=mkt_tot,
                        is_nba_cup=is_cup,
                        seed_id=gid,
                        game_date_str=g_date,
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
                        "is_locked": should_lock_day,
                    })
                    best_pick = self._select_best_pick(sim, a_abbr, h_abbr)

                    if should_lock_day:
                        self.vault.save_game("nba", gid, {"simulation": sim, "best_pick": best_pick}, flush=False)
                        vault_dirty = True

            audit_status = self._eval_outcome(best_pick, st_type, h_score, a_score, sim, h_abbr)
            out.append({
                "game_id": gid,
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
                "audit_status": audit_status,
            })

        if vault_dirty:
            self.vault.flush()
        return out

    def _register_schedule_dates(self, games_list: list):
        for g in games_list:
            d_iso = g.get("kickoff", "")[:10]
            if not d_iso:
                continue
            for tm in (g.get("home_team"), g.get("away_team")):
                if tm in self.team_recent_dates and d_iso not in self.team_recent_dates[tm]:
                    self.team_recent_dates[tm].append(d_iso)
                    self.team_recent_dates[tm] = sorted(self.team_recent_dates[tm])[-8:]

    def sync_live_schedule_and_audit(self):
        try:
            self.vault.reload()
            now_mx = datetime.now(timezone(timedelta(hours=-6)))
            yest = (now_mx - timedelta(days=1)).strftime("%Y%m%d")
            today = now_mx.strftime("%Y%m%d")
            tomo = (now_mx + timedelta(days=1)).strftime("%Y%m%d")

            yest_games = self._fetch_espn_nba_date(yest)
            self._register_schedule_dates(yest_games)

            today_games = self._fetch_espn_nba_date(today)
            self._register_schedule_dates(today_games)

            tomo_games = self._fetch_espn_nba_date(tomo)
            self.upcoming_games = today_games + tomo_games

            today_lbl = now_mx.strftime("%d %b").upper()
            tomo_lbl = (now_mx + timedelta(days=1)).strftime("%d %b").upper()
            yest_lbl = (now_mx - timedelta(days=1)).strftime("%d %b").upper()

            self.daily_parlays = {
                "today": self._build_daily_parlays(today_games, f"HOY {today_lbl}"),
                "tomorrow": self._build_daily_parlays(tomo_games, f"MAÑANA {tomo_lbl}"),
            }

            if yest_games:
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
            print(f"[WARN] NBA Schedule Sync: {e}")

    def run_full_pipeline(self):
        hist = self.fetch_nba_data_and_elo()
        self.train_and_recalibrate(hist)
        self.fetch_injuries_and_news()
        self.sync_live_schedule_and_audit()
