import os
import math
import json
import threading
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

from season_vault import SeasonVault

ESPN_NHL_SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard"
ESPN_NHL_SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/summary"
ESPN_NHL_TEAMS = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/teams"
ESPN_NHL_INJURIES = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries"

CDMX_TZ = ZoneInfo("America/Mexico_City")

NHL_TEAMS = [
    "ANA", "BOS", "BUF", "CGY", "CAR", "CHI", "COL", "CBJ",
    "DAL", "DET", "EDM", "FLA", "LAK", "MIN", "MTL", "NSH",
    "NJD", "NYI", "NYR", "OTT", "PHI", "PIT", "SJS", "SEA",
    "STL", "TBL", "TOR", "UTA", "VAN", "VGK", "WSH", "WPG",
]

ESPN_ABBR_MAP = {
    "LA": "LAK",
    "NJ": "NJD",
    "SJ": "SJS",
    "TB": "TBL",
    "UTAH": "UTA",
    "ARI": "UTA",
}

def norm_abbr(abbr: str) -> str:
    a = (abbr or "").strip().upper()
    return ESPN_ABBR_MAP.get(a, a)


class NHLPredictorEngine:
    def __init__(self):
        self.vault = SeasonVault()
        self.lock = threading.Lock()
        self.version = "FROST-IA v1.2"
        self.structural_weight = 0.35
        self.lgb_weight = 0.65
        self.mae_goals = 1.48
        self.model_home = None
        self.model_away = None
        self.elo = {t: 1500.0 for t in NHL_TEAMS}
        self.team_stats = {
            t: {
                "gp": 0,
                "gf_avg": 3.05,
                "ga_avg": 3.05,
                "home_gf": 3.18,
                "home_ga": 2.92,
                "away_gf": 2.92,
                "away_ga": 3.18,
                "last_game_date": None,
                "recent_results": [],
                "name": t,
                "logo": f"https://a.espncdn.com/i/teamlogos/nhl/500/scoreboard/{t.lower()}.png",
            }
            for t in NHL_TEAMS
        }
        self.injuries_cache = {}
        self.calibration_log = []
        self._bootstrap_and_train()

    def _fetch_team_directory(self):
        try:
            r = requests.get(ESPN_NHL_TEAMS, timeout=10)
            if r.status_code == 200:
                sports = r.json().get("sports", [])
                leagues = sports[0].get("leagues", []) if sports else []
                teams = leagues[0].get("teams", []) if leagues else []
                for item in teams:
                    t = item.get("team", {})
                    abbr = norm_abbr(t.get("abbreviation", ""))
                    if abbr in self.team_stats:
                        self.team_stats[abbr]["name"] = t.get("displayName", abbr)
                        logos = t.get("logos", [])
                        if logos:
                            self.team_stats[abbr]["logo"] = logos[0].get("href", self.team_stats[abbr]["logo"])
        except Exception as e:
            print(f"[NHL] Error directorio equipos: {e}")

    def _fetch_injuries(self):
        try:
            r = requests.get(ESPN_NHL_INJURIES, timeout=10)
            if r.status_code == 200:
                data = r.json()
                parsed = {}
                for team_block in data.get("injuries", []):
                    t_info = team_block.get("team", {})
                    abbr = norm_abbr(t_info.get("abbreviation", ""))
                    if not abbr:
                        continue
                    inj_list = []
                    for inj in team_block.get("injuries", []):
                        athlete = inj.get("athlete", {})
                        name = athlete.get("displayName", "Jugador")
                        pos = athlete.get("position", {}).get("abbreviation", "")
                        status = inj.get("status", "Out")
                        label = f"{name} ({pos} · {status})" if pos else f"{name} ({status})"
                        inj_list.append(label)
                    parsed[abbr] = inj_list
                if parsed:
                    self.injuries_cache = parsed
        except Exception as e:
            print(f"[NHL] Error lesiones: {e}")

    def _fetch_scoreboard_date(self, date_str: str) -> list:
        try:
            r = requests.get(f"{ESPN_NHL_SCOREBOARD}?dates={date_str}", timeout=10)
            if r.status_code == 200:
                return r.json().get("events", [])
        except Exception as e:
            print(f"[NHL] Error scoreboard {date_str}: {e}")
        return []

    def _extract_odds_from_event(self, event: dict) -> dict:
        comps = event.get("competitions", [])
        if not comps:
            return {}
        odds_list = comps[0].get("odds", [])
        if not odds_list:
            return {}
        o = odds_list[0]
        provider = o.get("provider", {}).get("name", "BetRivers")
        spread = o.get("spread")
        over_under = o.get("overUnder")

        ml_home, ml_away = None, None
        sp_home_odds, sp_away_odds = None, None
        over_odds, under_odds = None, None

        def am_to_dec(val):
            try:
                v = float(val)
                if v == 0:
                    return None
                return round(1.0 + (v / 100.0 if v > 0 else 100.0 / abs(v)), 2)
            except Exception:
                return None

        h_odds = o.get("homeTeamOdds", {})
        a_odds = o.get("awayTeamOdds", {})
        if h_odds.get("moneyLine") is not None:
            ml_home = am_to_dec(h_odds.get("moneyLine"))
        if a_odds.get("moneyLine") is not None:
            ml_away = am_to_dec(a_odds.get("moneyLine"))
        if h_odds.get("spreadOdds") is not None:
            sp_home_odds = am_to_dec(h_odds.get("spreadOdds"))
        if a_odds.get("spreadOdds") is not None:
            sp_away_odds = am_to_dec(a_odds.get("spreadOdds"))
        if o.get("overOdds") is not None:
            over_odds = am_to_dec(o.get("overOdds"))
        if o.get("underOdds") is not None:
            under_odds = am_to_dec(o.get("underOdds"))

        return {
            "odds_source": provider,
            "market_puckline": float(spread) if spread is not None else -1.5,
            "market_total": float(over_under) if over_under is not None else 6.0,
            "ml_home_odds": ml_home,
            "ml_away_odds": ml_away,
            "spread_home_odds": sp_home_odds,
            "spread_away_odds": sp_away_odds,
            "over_odds": over_odds,
            "under_odds": under_odds,
        }

    def _bootstrap_and_train(self):
        self._fetch_team_directory()
        self._fetch_injuries()

        now_cdmx = datetime.now(CDMX_TZ)
        hist_games = []

        # Recolecta últimos 45 días de temporada real para estadísticas, Elo y entrenamiento
        for days_back in range(45, 0, -1):
            d_str = (now_cdmx - timedelta(days=days_back)).strftime("%Y%m%d")
            events = self._fetch_scoreboard_date(d_str)
            for ev in events:
                comps = ev.get("competitions", [])
                if not comps:
                    continue
                comp = comps[0]
                status_type = comp.get("status", {}).get("type", {})
                if status_type.get("state") != "post":
                    continue
                competitors = comp.get("competitors", [])
                if len(competitors) < 2:
                    continue
                home_c = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
                away_c = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])
                h_abbr = norm_abbr(home_c.get("team", {}).get("abbreviation", ""))
                a_abbr = norm_abbr(away_c.get("team", {}).get("abbreviation", ""))
                if h_abbr not in self.team_stats or a_abbr not in self.team_stats:
                    continue
                try:
                    h_score = int(float(home_c.get("score", 0)))
                    a_score = int(float(away_c.get("score", 0)))
                except Exception:
                    continue

                hist_games.append({
                    "date": d_str,
                    "home": h_abbr,
                    "away": a_abbr,
                    "h_goals": h_score,
                    "a_goals": a_score,
                })

        rows_X = []
        y_home = []
        y_away = []

        for g in hist_games:
            h, a = g["home"], g["away"]
            hs, as_ = self.team_stats[h], self.team_stats[a]
            h_elo, a_elo = self.elo[h], self.elo[a]

            h_b2b = 1.0 if hs["last_game_date"] and (datetime.strptime(g["date"], "%Y%m%d") - datetime.strptime(hs["last_game_date"], "%Y%m%d")).days == 1 else 0.0
            a_b2b = 1.0 if as_["last_game_date"] and (datetime.strptime(g["date"], "%Y%m%d") - datetime.strptime(as_["last_game_date"], "%Y%m%d")).days == 1 else 0.0

            if hs["gp"] >= 3 and as_["gp"] >= 3:
                rows_X.append([
                    hs["gf_avg"], hs["ga_avg"], hs["home_gf"], hs["home_ga"],
                    as_["gf_avg"], as_["ga_avg"], as_["away_gf"], as_["away_ga"],
                    h_elo - a_elo, h_b2b, a_b2b
                ])
                y_home.append(g["h_goals"])
                y_away.append(g["a_goals"])

            # Actualización exponencial de estadísticas y Elo
            alpha = 0.14
            hs["gp"] += 1
            as_["gp"] += 1
            hs["gf_avg"] = (1 - alpha) * hs["gf_avg"] + alpha * g["h_goals"]
            hs["ga_avg"] = (1 - alpha) * hs["ga_avg"] + alpha * g["a_goals"]
            hs["home_gf"] = (1 - alpha) * hs["home_gf"] + alpha * g["h_goals"]
            hs["home_ga"] = (1 - alpha) * hs["home_ga"] + alpha * g["a_goals"]

            as_["gf_avg"] = (1 - alpha) * as_["gf_avg"] + alpha * g["a_goals"]
            as_["ga_avg"] = (1 - alpha) * as_["ga_avg"] + alpha * g["h_goals"]
            as_["away_gf"] = (1 - alpha) * as_["away_gf"] + alpha * g["a_goals"]
            as_["away_ga"] = (1 - alpha) * as_["away_ga"] + alpha * g["h_goals"]

            hs["last_game_date"] = g["date"]
            as_["last_game_date"] = g["date"]

            exp_h = 1.0 / (1.0 + 10.0 ** ((a_elo - (h_elo + 25.0)) / 400.0))
            actual_h = 1.0 if g["h_goals"] > g["a_goals"] else 0.0
            k_factor = 18.0
            self.elo[h] += k_factor * (actual_h - exp_h)
            self.elo[a] -= k_factor * (actual_h - exp_h)

        if HAS_LGB and len(rows_X) >= 30:
            try:
                X_df = pd.DataFrame(rows_X)
                self.model_home = lgb.LGBMRegressor(n_estimators=90, learning_rate=0.05, max_depth=3, random_state=42, verbose=-1)
                self.model_away = lgb.LGBMRegressor(n_estimators=90, learning_rate=0.05, max_depth=3, random_state=42, verbose=-1)
                self.model_home.fit(X_df, y_home)
                self.model_away.fit(X_df, y_away)

                preds_h = self.model_home.predict(X_df[-40:])
                preds_a = self.model_away.predict(X_df[-40:])
                tot_err = np.mean(np.abs((preds_h + preds_a) - (np.array(y_home[-40:]) + np.array(y_away[-40:]))))
                self.mae_goals = round(float(tot_err), 2)
            except Exception as e:
                print(f"[NHL] Error entrenando LightGBM: {e}")

        self.calibration_log.append({
            "version": self.version,
            "timestamp": datetime.now(CDMX_TZ).strftime("%d/%m/%Y, %I:%M:%S %p"),
            "structural_pct": int(self.structural_weight * 100),
            "lgb_pct": int(self.lgb_weight * 100),
            "mae": self.mae_goals,
        })

    def simulate_matchup(
        self,
        away_team: str,
        home_team: str,
        market_puckline: float = -1.5,
        market_total: float = 6.0,
        home_b2b: bool = False,
        away_b2b: bool = False,
        custom_odds: dict = None,
        n_sims: int = 25000,
    ) -> dict:
        h = norm_abbr(home_team)
        a = norm_abbr(away_team)
        hs = self.team_stats.get(h, self.team_stats["NYR"])
        as_ = self.team_stats.get(a, self.team_stats["BOS"])
        h_elo = self.elo.get(h, 1500.0)
        a_elo = self.elo.get(a, 1500.0)

        league_avg = 3.05
        struct_h = ((hs["gf_avg"] * 0.55 + hs["home_gf"] * 0.45) * (as_["ga_avg"] * 0.55 + as_["away_ga"] * 0.45)) / league_avg
        struct_a = ((as_["gf_avg"] * 0.55 + as_["away_gf"] * 0.45) * (hs["ga_avg"] * 0.55 + hs["home_ga"] * 0.45)) / league_avg

        # Ventaja de hielo local y diferencial Elo
        elo_diff = (h_elo - a_elo) / 400.0
        struct_h += 0.14 + elo_diff * 0.35
        struct_a -= elo_diff * 0.25

        if self.model_home is not None and self.model_away is not None:
            feat = pd.DataFrame([[
                hs["gf_avg"], hs["ga_avg"], hs["home_gf"], hs["home_ga"],
                as_["gf_avg"], as_["ga_avg"], as_["away_gf"], as_["away_ga"],
                h_elo - a_elo, 1.0 if home_b2b else 0.0, 1.0 if away_b2b else 0.0
            ]])
            lgb_h = float(self.model_home.predict(feat)[0])
            lgb_a = float(self.model_away.predict(feat)[0])
            lam_home = self.structural_weight * struct_h + self.lgb_weight * lgb_h
            lam_away = self.structural_weight * struct_a + self.lgb_weight * lgb_a
        else:
            lam_home = struct_h
            lam_away = struct_a

        if home_b2b:
            lam_home -= 0.18
        if away_b2b:
            lam_away -= 0.22

        home_injuries = self.injuries_cache.get(h, [])
        away_injuries = self.injuries_cache.get(a, [])

        # Solo penaliza bajas recientes (Out / Day-To-Day), ignorando IR de larga duración
        def calc_nhl_injury_penalty(inj_list):
            penalty = 0.0
            for item in (inj_list or []):
                text = str(item).lower()
                if "injured reserve" in text or "(ir)" in text:
                    continue
                if "out" in text:
                    penalty += 0.14
                elif "day-to-day" in text or "questionable" in text:
                    penalty += 0.06
            return min(0.25, round(penalty, 2))

        h_inj_pen = calc_nhl_injury_penalty(home_injuries)
        a_inj_pen = calc_nhl_injury_penalty(away_injuries)

        lam_home = max(1.65, lam_home - h_inj_pen)
        lam_away = max(1.65, lam_away - a_inj_pen)

        rng = np.random.default_rng(abs(hash(f"{a}_{h}_{market_total}_{market_puckline}")) % (2**32))
        sim_h_reg = rng.poisson(lam_home * 0.92, size=n_sims)
        sim_a_reg = rng.poisson(lam_away * 0.92, size=n_sims)

        ties = sim_h_reg == sim_a_reg
        prob_ot = float(np.mean(ties) * 100.0)

        p_ot_home = lam_home / (lam_home + lam_away)
        ot_home_wins = rng.random(size=n_sims) < p_ot_home

        final_h = sim_h_reg + (ties & ot_home_wins).astype(int)
        final_a = sim_a_reg + (ties & (~ot_home_wins)).astype(int)

        prob_home_win = float(np.mean(final_h > final_a) * 100.0)
        prob_away_win = 100.0 - prob_home_win

        # Puck Line
        prob_home_pl = float(np.mean((final_h + market_puckline) > final_a) * 100.0)
        prob_away_pl = 100.0 - prob_home_pl

        # Totales (excluye push exacto si la línea es entera)
        tot_goals = final_h + final_a
        over_hits = tot_goals > market_total
        under_hits = tot_goals < market_total
        valid_tot = over_hits | under_hits
        if np.any(valid_tot):
            prob_over = float(np.sum(over_hits) / np.sum(valid_tot) * 100.0)
            prob_under = 100.0 - prob_over
        else:
            prob_over, prob_under = 50.0, 50.0

        # Marcadores exactos más probables
        pairs, counts = np.unique(np.column_stack((final_h, final_a)), axis=0, return_counts=True)
        order = np.argsort(-counts)[:8]
        top_scores = [
            {"score": f"{int(pairs[idx][0])}-{int(pairs[idx][1])}", "pct": round(float(counts[idx] / n_sims * 100.0), 2)}
            for idx in order
        ]

        proj_h = round(float(np.mean(final_h)), 2)
        proj_a = round(float(np.mean(final_a)), 2)
        proj_tot = round(proj_h + proj_a, 2)

        odds_data = custom_odds or {}
        return {
            "away_team": a,
            "home_team": h,
            "proj_home_goals": proj_h,
            "proj_away_goals": proj_a,
            "proj_total": proj_tot,
            "market_puckline": market_puckline,
            "market_total": market_total,
            "prob_home_win": round(prob_home_win, 2),
            "prob_away_win": round(prob_away_win, 2),
            "prob_ot": round(prob_ot, 2),
            "prob_home_pl": round(prob_home_pl, 2),
            "prob_away_pl": round(prob_away_pl, 2),
            "prob_over": round(prob_over, 2),
            "prob_under": round(prob_under, 2),
            "home_b2b": home_b2b,
            "away_b2b": away_b2b,
            "home_injuries_top": home_injuries[:5],
            "away_injuries_top": away_injuries[:5],
            "top_scores": top_scores,
            "edge_goals": round(abs(proj_h - proj_a), 2),
            "edge_total": round(abs(proj_tot - market_total), 2),
            "odds_source": odds_data.get("odds_source", "BetRivers"),
            "ml_home_odds": odds_data.get("ml_home_odds"),
            "ml_away_odds": odds_data.get("ml_away_odds"),
            "spread_home_odds": odds_data.get("spread_home_odds"),
            "spread_away_odds": odds_data.get("spread_away_odds"),
            "over_odds": odds_data.get("over_odds"),
            "under_odds": odds_data.get("under_odds"),
        }

    def _select_best_pick(self, sim: dict, away: str, home: str):
        pl_h = sim["market_puckline"]
        pl_a = -pl_h
        edge_tot = abs(sim["proj_total"] - sim["market_total"])

        def calc_ev(prob_pct, dec_odds, fallback_imp):
            if dec_odds and dec_odds > 1.01:
                return round(((prob_pct / 100.0) * dec_odds - 1.0) * 100.0, 2)
            return round(prob_pct - fallback_imp, 2)

        cands = [
            {"market": "ML", "side": home, "label": f"{home} gana (ML)", "prob": sim["prob_home_win"],
             "odds": sim.get("ml_home_odds"), "edge": calc_ev(sim["prob_home_win"], sim.get("ml_home_odds"), 54.0)},
            {"market": "ML", "side": away, "label": f"{away} gana (ML)", "prob": sim["prob_away_win"],
             "odds": sim.get("ml_away_odds"), "edge": calc_ev(sim["prob_away_win"], sim.get("ml_away_odds"), 46.0)},
            {"market": "PL", "side": home, "label": f"{home} {pl_h:+g} (Puck Line)", "prob": sim["prob_home_pl"],
             "odds": sim.get("spread_home_odds"), "edge": calc_ev(sim["prob_home_pl"], sim.get("spread_home_odds"), 52.38)},
            {"market": "PL", "side": away, "label": f"{away} {pl_a:+g} (Puck Line)", "prob": sim["prob_away_pl"],
             "odds": sim.get("spread_away_odds"), "edge": calc_ev(sim["prob_away_pl"], sim.get("spread_away_odds"), 52.38)},
        ]

        # Solo habilita Over/Under si existe una desviación real >= 0.85 goles respecto a la línea
        if edge_tot >= 0.85:
            cands.extend([
                {"market": "TOTAL", "side": "OVER", "label": f"Over {sim['market_total']} Goles", "prob": sim["prob_over"],
                 "odds": sim.get("over_odds"), "edge": calc_ev(sim["prob_over"], sim.get("over_odds"), 52.38)},
                {"market": "TOTAL", "side": "UNDER", "label": f"Under {sim['market_total']} Goles", "prob": sim["prob_under"],
                 "odds": sim.get("under_odds"), "edge": calc_ev(sim["prob_under"], sim.get("under_odds"), 52.38)},
            ])

        playable = [c for c in cands if (not c["odds"] or c["odds"] >= 1.38) and c["edge"] > -1.0]
        if playable:
            return max(playable, key=lambda x: x["prob"] * 0.70 + x["edge"] * 0.65)
        return max(cands, key=lambda x: x["prob"])

    def _evaluate_pick(self, pick: dict, home: str, away: str, h_score: int, a_score: int, sim: dict) -> str:
        mkt = pick.get("market")
        side = pick.get("side")
        if mkt == "ML":
            winner = home if h_score > a_score else away
            return "WIN" if side == winner else "LOSS"
        if mkt == "PL":
            pl_h = sim.get("market_puckline", -1.5)
            if side == home:
                return "WIN" if (h_score + pl_h) > a_score else "LOSS"
            else:
                return "WIN" if (a_score - pl_h) > h_score else "LOSS"
        if mkt == "TOTAL":
            tot = h_score + a_score
            line = sim.get("market_total", 6.0)
            if tot == line:
                return "PUSH"
            if side == "OVER":
                return "WIN" if tot > line else "LOSS"
            return "WIN" if tot < line else "LOSS"
        return "PENDING"

    def _build_parlays(self, games: list, tag_label: str) -> dict:
        if not games:
            return {}
        ranked = sorted(games, key=lambda g: g.get("best_pick", {}).get("prob", 0), reverse=True)

        def make_parlay(name: str, subset: list):
            if not subset:
                return None
            comb_prob = 1.0
            legs = []
            statuses = []
            for g in subset:
                bp = g["best_pick"]
                p = bp["prob"] / 100.0
                comb_prob *= p
                st = g.get("audit_status", "PENDING")
                statuses.append(st)
                f_score = f"{g['home_score']}-{g['away_score']}" if g.get("status") == "post" else None
                legs.append({
                    "game_id": g["game_id"],
                    "matchup": f"{g['home_team']} vs {g['away_team']}",
                    "home_team": g["home_team"],
                    "away_team": g["away_team"],
                    "home_logo": g["home_logo"],
                    "away_logo": g["away_logo"],
                    "kickoff": g["kickoff"],
                    "pick_label": bp["label"],
                    "prob": bp["prob"],
                    "status": st,
                    "final_score": f_score,
                })
            fair_dec = round(1.0 / max(comb_prob, 0.001), 2)
            if fair_dec >= 2.0:
                fair_am = f"+{int(round((fair_dec - 1.0) * 100))}"
            else:
                fair_am = f"{int(round(-100.0 / max(fair_dec - 1.0, 0.01)))}"

            if "LOSS" in statuses:
                overall = "LOSS"
            elif all(s in ("WIN", "PUSH") for s in statuses) and "WIN" in statuses:
                overall = "WIN"
            else:
                overall = "PENDING"

            wins_count = sum(1 for s in statuses if s == "WIN")
            return {
                "name": name,
                "count": len(legs),
                "combined_prob": round(comb_prob * 100.0, 1),
                "fair_decimal": fair_dec,
                "fair_american": fair_am,
                "status": overall,
                "hits": f"{wins_count}/{len(legs)}",
                "legs": legs,
            }

        conf_legs = ranked[:3]
        arr_legs = ranked[: min(7, len(ranked))]
        return {
            "confiable": make_parlay(f"PARLAY FROST-IA CONFIABLE ({tag_label})", conf_legs),
            "arriesgado": make_parlay(f"PARLAY FROST-IA ARRIESGADO ({tag_label})", arr_legs),
        }

    def sync_live_schedule_and_audit(self) -> dict:
        with self.lock:
            self.vault.reload()
            now_cdmx = datetime.now(CDMX_TZ)
            yest_dt = now_cdmx - timedelta(days=1)
            tom_dt = now_cdmx + timedelta(days=1)

            dates_to_check = [
                ("yesterday", yest_dt.strftime("%Y%m%d"), yest_dt.strftime("%d %b").upper()),
                ("today", now_cdmx.strftime("%Y%m%d"), f"HOY {now_cdmx.strftime('%d %b').upper()}"),
                ("tomorrow", tom_dt.strftime("%Y%m%d"), f"MAÑANA {tom_dt.strftime('%d %b').upper()}"),
            ]

            new_saved = False
            buckets = {"yesterday": [], "today": [], "tomorrow": []}

            for bucket_key, d_str, label_tag in dates_to_check:
                events = self._fetch_scoreboard_date(d_str)
                for ev in events:
                    gid = str(ev.get("id", ""))
                    comps = ev.get("competitions", [])
                    if not comps:
                        continue
                    comp = comps[0]
                    competitors = comp.get("competitors", [])
                    if len(competitors) < 2:
                        continue
                    home_c = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
                    away_c = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])
                    h_abbr = norm_abbr(home_c.get("team", {}).get("abbreviation", ""))
                    a_abbr = norm_abbr(away_c.get("team", {}).get("abbreviation", ""))
                    if not h_abbr or not a_abbr:
                        continue

                    status_obj = comp.get("status", {}).get("type", {})
                    state = status_obj.get("state", "pre")
                    detail = status_obj.get("shortDetail", "")
                    h_score = int(float(home_c.get("score", 0))) if state in ("in", "post") else 0
                    a_score = int(float(away_c.get("score", 0))) if state in ("in", "post") else 0

                    matchup_key = f"{h_abbr}_{a_abbr}"
                    cached = self.vault.get_game("nhl", gid, matchup_key)

                    if cached and cached.get("simulation") and cached.get("best_pick"):
                        sim = cached["simulation"]
                        best_pick = cached["best_pick"]
                    else:
                        odds_info = self._extract_odds_from_event(ev)
                        h_last = self.team_stats.get(h_abbr, {}).get("last_game_date")
                        a_last = self.team_stats.get(a_abbr, {}).get("last_game_date")
                        h_b2b = bool(h_last and (datetime.strptime(d_str, "%Y%m%d") - datetime.strptime(h_last, "%Y%m%d")).days == 1)
                        a_b2b = bool(a_last and (datetime.strptime(d_str, "%Y%m%d") - datetime.strptime(a_last, "%Y%m%d")).days == 1)

                        sim = self.simulate_matchup(
                            away_team=a_abbr,
                            home_team=h_abbr,
                            market_puckline=odds_info.get("market_puckline", -1.5),
                            market_total=odds_info.get("market_total", 6.0),
                            home_b2b=h_b2b,
                            away_b2b=a_b2b,
                            custom_odds=odds_info,
                        )
                        best_pick = self._select_best_pick(sim, a_abbr, h_abbr)
                        self.vault.save_game("nhl", gid, {"simulation": sim, "best_pick": best_pick}, flush=False)
                        new_saved = True

                    audit_st = self._evaluate_pick(best_pick, h_abbr, a_abbr, h_score, a_score, sim) if state == "post" else "PENDING"

                    game_entry = {
                        "game_id": gid,
                        "date_str": d_str,
                        "kickoff": ev.get("date", ""),
                        "status": state,
                        "status_detail": detail,
                        "away_team": a_abbr,
                        "home_team": h_abbr,
                        "away_logo": self.team_stats.get(a_abbr, {}).get("logo", ""),
                        "home_logo": self.team_stats.get(h_abbr, {}).get("logo", ""),
                        "away_score": a_score,
                        "home_score": h_score,
                        "simulation": sim,
                        "best_pick": best_pick,
                        "audit_status": audit_st,
                    }
                    buckets[bucket_key].append(game_entry)

                # Si es ayer y todos los juegos terminaron, guarda snapshot auditado
                if bucket_key == "yesterday" and buckets["yesterday"]:
                    if all(g["status"] == "post" for g in buckets["yesterday"]):
                        snap = {
                            "date_key": d_str,
                            "label": label_tag,
                            "tag": "AUDITADA (FINALIZADA)",
                            "games": buckets["yesterday"],
                            "parlays": self._build_parlays(buckets["yesterday"], label_tag),
                        }
                        self.vault.save_period_snapshot("nhl", d_str, snap)

            if new_saved:
                self.vault.flush()

            today_tag = now_cdmx.strftime("%d %b").upper()
            tomorrow_tag = tom_dt.strftime("%d %b").upper()
            yest_tag = yest_dt.strftime("%d %b").upper()

            all_days = self.vault.get_all_periods("nhl")
            history_list = []

            for k in sorted(all_days.keys(), reverse=True):
                if k in (now_cdmx.strftime("%Y%m%d"), tom_dt.strftime("%Y%m%d")):
                    continue
                history_list.append(all_days[k])

            if not any(d.get("date_key") == yest_dt.strftime("%Y%m%d") for d in history_list) and buckets["yesterday"]:
                history_list.insert(0, {
                    "date_key": yest_dt.strftime("%Y%m%d"),
                    "label": yest_tag,
                    "tag": "AUDITADA (FINALIZADA)" if all(g["status"] == "post" for g in buckets["yesterday"]) else "JORNADA EN CURSO",
                    "games": buckets["yesterday"],
                    "parlays": self._build_parlays(buckets["yesterday"], yest_tag),
                })

            history_list.append({
                "date_key": now_cdmx.strftime("%Y%m%d"),
                "label": f"HOY {today_tag}",
                "tag": "JORNADA EN CURSO",
                "games": buckets["today"],
                "parlays": self._build_parlays(buckets["today"], f"HOY {today_tag}"),
            })

            if buckets["tomorrow"]:
                history_list.append({
                    "date_key": tom_dt.strftime("%Y%m%d"),
                    "label": f"MAÑANA {tomorrow_tag}",
                    "tag": "PRÓXIMA (PENDIENTE)",
                    "games": buckets["tomorrow"],
                    "parlays": self._build_parlays(buckets["tomorrow"], f"MAÑANA {tomorrow_tag}"),
                })

            return {
                "version": self.version,
                "weights": {
                    "structural": int(self.structural_weight * 100),
                    "lgb": int(self.lgb_weight * 100),
                    "mae": self.mae_goals,
                },
                "today_games": buckets["today"],
                "tomorrow_games": buckets["tomorrow"],
                "today_parlays": self._build_parlays(buckets["today"], f"HOY {today_tag}"),
                "tomorrow_parlays": self._build_parlays(buckets["tomorrow"], f"MAÑANA {tomorrow_tag}"),
                "audit_days": history_list,
                "calibration_log": self.calibration_log,
            }

    def recalibrate(self) -> dict:
        with self.lock:
            self._bootstrap_and_train()
        return self.sync_live_schedule_and_audit()
