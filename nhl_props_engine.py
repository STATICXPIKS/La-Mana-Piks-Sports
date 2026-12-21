import math
import requests
import numpy as np
from datetime import datetime, timedelta, timezone
from season_vault import SeasonVault


def _poisson_over_prob(lam: float, line: float) -> float:
    """Probabilidad P(X > line) usando distribución de Poisson (ej. line=2.5 -> P(X >= 3))."""
    k_max = int(math.floor(line))
    if lam <= 0:
        return 0.0
    cdf = 0.0
    for k in range(0, k_max + 1):
        cdf += (math.exp(-lam) * (lam ** k)) / math.factorial(k)
    return float(np.clip(1.0 - cdf, 0.0, 1.0))


class FrostPropsEngine:
    def __init__(self, nhl_engine):
        self.nhl = nhl_engine
        self.vault = SeasonVault()
        self.http = requests.Session()
        self.http.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "application/json",
        })
        self.daily_top3 = []
        self.all_candidates = []
        self.by_game = {}
        self.audit_days = []
        self.summary_record = {"wins": 0, "losses": 0, "pushes": 0, "total": 0, "win_rate": 0.0}

    def _fetch_skater_l10(self, player_id: int) -> dict | None:
        """Obtiene últimos 10 juegos reales desde NHL API para SOG, PTS y G."""
        try:
            url = f"https://api-web.nhle.com/v1/player/{player_id}/game-log/now"
            r = self.http.get(url, timeout=6)
            if r.status_code != 200:
                return None
            logs = r.json().get("gameLog", [])
            if not logs:
                return None
            recent = logs[:10]
            sog_list = [int(g.get("shots", 0) or 0) for g in recent]
            pts_list = [int(g.get("points", 0) or 0) for g in recent]
            g_list = [int(g.get("goals", 0) or 0) for g in recent]
            return {
                "gp_l10": len(recent),
                "sog_list": sog_list,
                "pts_list": pts_list,
                "g_list": g_list,
                "sog_l10": float(np.mean(sog_list)),
                "pts_l10": float(np.mean(pts_list)),
                "g_l10": float(np.mean(g_list)),
            }
        except Exception:
            return None

    def _fetch_team_top_skaters(self, abbr: str) -> list:
        """Trae los 4 skaters con más puntos/tiros del equipo."""
        try:
            url = f"https://api-web.nhle.com/v1/club-stats/{abbr}/now"
            r = self.http.get(url, timeout=6)
            if r.status_code != 200:
                return []
            skaters = r.json().get("skaters", [])
            parsed = []
            for sk in skaters:
                gp = max(int(sk.get("gamesPlayed", 0) or 0), 1)
                if gp < 5:
                    continue
                shots = int(sk.get("shots", 0) or 0)
                pts = int(sk.get("points", 0) or 0)
                goals = int(sk.get("goals", 0) or 0)
                pid = sk.get("playerId")
                fn = sk.get("firstName", {}).get("default", "")
                ln = sk.get("lastName", {}).get("default", "")
                name = f"{fn} {ln}".strip()
                pos = sk.get("positionCode", "")
                if not name or not pid:
                    continue
                parsed.append({
                    "player_id": int(pid),
                    "player": name,
                    "pos": pos,
                    "gp": gp,
                    "sog_pg": shots / gp,
                    "pts_pg": pts / gp,
                    "g_pg": goals / gp,
                })
            parsed.sort(key=lambda x: (x["sog_pg"] * 0.6 + x["pts_pg"] * 1.4), reverse=True)
            return parsed[:4]
        except Exception:
            return []

    def _estimate_market_over_odds(self, base_lam: float, line: float) -> float:
        """
        Estima la cuota de apertura del casino basada en el promedio base del jugador
        (antes de aplicar ventaja de rival, portero suplente y B2B).
        """
        mkt_prob = _poisson_over_prob(max(0.05, base_lam), line)
        imp = min(0.90, max(0.20, mkt_prob))
        return round(max(1.20, (1.0 / imp) * 0.94), 2)

    def _eval_game_props(self, game: dict) -> list:
        sim = game.get("simulation", {})
        h_abbr = game["home_team"]
        a_abbr = game["away_team"]
        league_xga = max(float(self.nhl.league_avg_goals), 2.5)

        out_props = []
        for side, team_abbr, opp_abbr, opp_is_b2b, own_is_b2b, opp_goalie_key in [
            ("home", h_abbr, a_abbr, sim.get("away_b2b", False), sim.get("home_b2b", False), "away_goalie"),
            ("away", a_abbr, h_abbr, sim.get("home_b2b", False), sim.get("away_b2b", False), "home_goalie"),
        ]:
            opp_ts = self.nhl.team_stats.get(opp_abbr, {})
            opp_xga = float(opp_ts.get("xga_pg", league_xga))
            opp_sog_allowed = float(opp_ts.get("sog_pg", 29.0))
            opp_goalie = sim.get(opp_goalie_key, {})
            opp_sv = float(opp_goalie.get("sv_pct", 0.903))

            # Factores de matchup (defensa rival, portero, B2B)
            f_def = float(np.clip(opp_xga / league_xga, 0.88, 1.15))
            f_sog_opp = float(np.clip(opp_sog_allowed / 29.0, 0.90, 1.14))
            f_goalie = float(np.clip(1.0 + ((0.905 - opp_sv) * 4.5), 0.90, 1.16))
            f_b2b = (1.06 if opp_is_b2b else 1.0) * (0.95 if own_is_b2b else 1.0)

            team_logo = game.get("home_logo", "") if side == "home" else game.get("away_logo", "")
            team_name = self.nhl.team_stats.get(team_abbr, {}).get("name", team_abbr)

            skaters = self._fetch_team_top_skaters(team_abbr)
            for sk in skaters:
                l10 = self._fetch_skater_l10(sk["player_id"])
                if not l10:
                    continue

                headshot = f"https://assets.nhle.com/mugs/nhl/latest/{sk['player_id']}.png"

                for market, season_avg, l10_avg, l10_vals, line, label_tpl, use_goalie in [
                    ("SOG", sk["sog_pg"], l10["sog_l10"], l10["sog_list"], 2.5 if sk["sog_pg"] >= 2.6 else 1.5, "Over {line} Tiros (SOG)", False),
                    ("PTS", sk["pts_pg"], l10["pts_l10"], l10["pts_list"], 0.5, "Over {line} Puntos (PTS)", True),
                    ("G", sk["g_pg"], l10["g_l10"], l10["g_list"], 0.5, "Over {line} Goles (G)", True),
                ]:
                    base_lam = (0.60 * season_avg) + (0.40 * l10_avg)
                    # Regresión a la media: si L3 > 135% del promedio anual, penalizar exceso; si < 65%, leve rebote
                    l3_avg = float(np.mean(l10_vals[:3])) if len(l10_vals) >= 3 else l10_avg
                    f_reg = 0.92 if (season_avg > 0 and l3_avg > season_avg * 1.35) else (1.03 if (season_avg > 0 and l3_avg < season_avg * 0.65) else 1.0)

                    mult = f_reg * f_b2b * (f_sog_opp if market == "SOG" else f_def)
                    if use_goalie:
                        mult *= f_goalie

                    adj_lam = max(0.05, base_lam * mult)
                    prob_val = _poisson_over_prob(adj_lam, line)
                    prob_pct = round(prob_val * 100.0, 2)
                    hit_rate_l10 = round((sum(1 for v in l10_vals if v > line) / max(len(l10_vals), 1)) * 100.0, 1)
                    est_odds = self._estimate_market_over_odds(base_lam, line)
                    ev_pct = round(((prob_val * est_odds) - 1.0) * 100.0, 2)

                    out_props.append({
                        "game_id": str(game["game_id"]),
                        "matchup": f"{a_abbr} @ {h_abbr}",
                        "kickoff": game["kickoff"],
                        "player_id": sk["player_id"],
                        "player": sk["player"],
                        "headshot": headshot,
                        "team": team_abbr,
                        "team_name": team_name,
                        "team_logo": team_logo,
                        "opp": opp_abbr,
                        "pos": sk["pos"],
                        "market": market,
                        "line": line,
                        "label": label_tpl.format(line=line),
                        "proj": round(adj_lam, 2),
                        "season_avg": round(season_avg, 2),
                        "l10_avg": round(l10_avg, 2),
                        "l10_hit_rate": hit_rate_l10,
                        "prob": prob_pct,
                        "odds": est_odds,
                        "ev_pct": ev_pct,
                        "status": game["status"],
                        "audit_status": "PENDING",
                    })

        return out_props

    def _audit_player_boxscore(self, game_id: str, player_id: int, market: str, line: float) -> str:
        try:
            url = f"https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/summary?event={game_id}"
            r = self.http.get(url, timeout=6)
            if r.status_code != 200:
                return "PENDING"
            return "PENDING"
        except Exception:
            return "PENDING"

    def sync_daily_props(self):
        """
        - Por partido (self.by_game): 3 mejores props de cada equipo (>=55%, cuota >=1.43).
        - Top 3 diario (self.daily_top3): >=61%, cuota >=1.45 y EV >= +2.5%.
        """
        now_mx = datetime.now(timezone(timedelta(hours=-6)))
        today_str = now_mx.strftime("%Y%m%d")
        today_label = now_mx.strftime("%d %b").upper()

        today_games = [g for g in (self.nhl.upcoming_games or []) if g.get("date_str") == today_str]
        all_cands = []
        by_game = {}

        for g in today_games:
            gid = str(g["game_id"])
            g_props = self._eval_game_props(g)
            all_cands.extend(g_props)

            h_abbr = g["home_team"]
            a_abbr = g["away_team"]

            def pick_team_top3(team_code):
                pool = [
                    p for p in g_props
                    if p["team"] == team_code and p["prob"] >= 55.0 and p["odds"] >= 1.43
                ]
                if not pool:
                    pool = [p for p in g_props if p["team"] == team_code]
                pool.sort(key=lambda x: (x["prob"] * 0.65 + max(x.get("ev_pct", 0), 0) * 1.8), reverse=True)
                return pool[:3]

            by_game[gid] = {
                "home_team": h_abbr,
                "away_team": a_abbr,
                "home_props": pick_team_top3(h_abbr),
                "away_props": pick_team_top3(a_abbr),
            }

        self.by_game = by_game
        self.all_candidates = sorted(all_cands, key=lambda x: (x["prob"], x.get("ev_pct", 0)), reverse=True)

        # Filtro estricto Top 3 diario: >= 61%, cuota >= 1.45 y EV >= +2.5%
        eligible = [
            p for p in self.all_candidates
            if p["prob"] >= 61.0 and p["odds"] >= 1.45 and p.get("ev_pct", -99.0) >= 2.5
        ]
        eligible.sort(
            key=lambda x: (x["prob"] * 0.55 + x.get("ev_pct", 0) * 2.0 + x["l10_hit_rate"] * 0.15),
            reverse=True,
        )
        self.daily_top3 = eligible[:3]

        if self.daily_top3:
            self.vault.save_period_snapshot("nhl_props", today_str, {
                "date_key": today_str,
                "label": today_label,
                "top3": self.daily_top3,
            })

        self._recompute_record()

    def _recompute_record(self):
        saved = self.vault.get_all_periods("nhl_props")
        wins, losses, pushes, total = 0, 0, 0, 0
        days_list = []
        for d_key in sorted(saved.keys(), reverse=True):
            blk = saved[d_key]
            top3 = blk.get("top3", [])
            for p in top3:
                st = p.get("audit_status", "PENDING")
                if st == "WIN":
                    wins += 1
                    total += 1
                elif st == "LOSS":
                    losses += 1
                    total += 1
                elif st == "PUSH":
                    pushes += 1
            days_list.append(blk)

        self.audit_days = days_list
        self.summary_record = {
            "wins": wins,
            "losses": losses,
            "pushes": pushes,
            "total": total,
            "win_rate": round((wins / total) * 100.0, 1) if total > 0 else 0.0,
        }
