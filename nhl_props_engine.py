import math
import hashlib
import requests
import numpy as np
from datetime import datetime, timedelta, timezone
from season_vault import SeasonVault
from odds_provider import OddsProvider, _norm_player_name


def _poisson_over_prob(lam: float, line: float) -> float:
    """Probabilidad P(X > line) usando distribución de Poisson (ej. line=2.5 -> P(X >= 3))."""
    k_max = int(math.floor(line))
    if lam <= 0:
        return 0.0
    cdf = 0.0
    for k in range(0, k_max + 1):
        cdf += (math.exp(-lam) * (lam ** k)) / math.factorial(k)
    return float(np.clip(1.0 - cdf, 0.0, 1.0))


def _parse_kickoff_utc(iso_str: str) -> datetime | None:
    if not iso_str:
        return None
    try:
        return datetime.fromisoformat(str(iso_str).replace("Z", "+00:00")).astimezone(timezone.utc)
    except Exception:
        return None


def _build_lock_meta(prop: dict, now_utc: datetime, tz_mx: timezone) -> dict:
    """
    Mismo criterio de sellado que los juegos:
    - <= 4 horas para iniciar o partido iniciado/finalizado -> SELLADO (is_locked=True).
    - > 4 horas para iniciar -> LÍNEA ABIERTA (is_locked=False).
    """
    kickoff_dt = _parse_kickoff_utc(prop.get("kickoff", ""))
    status = str(prop.get("status", "pre")).lower()
    hours_to_start = ((kickoff_dt - now_utc).total_seconds() / 3600.0) if kickoff_dt else 99.0
    should_lock = (status != "pre") or (hours_to_start <= 4.0)

    if should_lock:
        raw_sig = f"{prop['game_id']}|{prop['player_id']}|{prop['market']}|{prop['line']}|{prop['prob']}|{prop['odds']}"
        lock_hash = hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:6].upper()
        locked_at = now_utc.astimezone(tz_mx).strftime("%d %b · %I:%M %p CDMX").upper()
        return {
            "is_locked": True,
            "locked_at": locked_at,
            "lock_hash": lock_hash,
        }

    return {
        "is_locked": False,
        "locked_at": "",
        "lock_hash": "",
    }


class FrostPropsEngine:
    def __init__(self, nhl_engine):
        self.nhl = nhl_engine
        self.vault = SeasonVault()
        self.odds_provider = OddsProvider()
        self.http = requests.Session()
        self.http.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "application/json",
        })
        self.daily_top3 = []
        self.top3_by_date = {}
        self.all_candidates = []
        self.by_game = {}
        self.audit_days = []
        self.summary_record = {"wins": 0, "losses": 0, "pushes": 0, "total": 0, "win_rate": 0.0}

    def _fetch_skater_l10(self, player_id: int) -> dict | None:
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
        mkt_prob = _poisson_over_prob(max(0.05, base_lam), line)
        imp = min(0.90, max(0.20, mkt_prob))
        return round(max(1.20, (1.0 / imp) * 0.94), 2)

    def _eval_game_props(self, game: dict, now_utc: datetime, tz_mx: timezone, props_odds_map: dict = None) -> list:
        sim = game.get("simulation", {})
        h_abbr = game["home_team"]
        a_abbr = game["away_team"]
        league_xga = max(float(self.nhl.league_avg_goals), 2.5)
        date_str = str(game.get("date_str", ""))
        game_odds_bucket = (props_odds_map or {}).get(f"{a_abbr}_{h_abbr}", {})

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
                p_norm = _norm_player_name(sk["player"])

                for market, season_avg, l10_avg, l10_vals, default_line, label_tpl, use_goalie in [
                    ("SOG", sk["sog_pg"], l10["sog_l10"], l10["sog_list"], 2.5 if sk["sog_pg"] >= 2.6 else 1.5, "Over {line} Tiros (SOG)", False),
                    ("PTS", sk["pts_pg"], l10["pts_l10"], l10["pts_list"], 0.5, "Over {line} Puntos (PTS)", True),
                    ("G", sk["g_pg"], l10["g_l10"], l10["g_list"], 0.5, "Over {line} Goles (G)", True),
                ]:
                    base_lam = (0.60 * season_avg) + (0.40 * l10_avg)
                    l3_avg = float(np.mean(l10_vals[:3])) if len(l10_vals) >= 3 else l10_avg
                    f_reg = 0.92 if (season_avg > 0 and l3_avg > season_avg * 1.35) else (1.03 if (season_avg > 0 and l3_avg < season_avg * 0.65) else 1.0)

                    mult = f_reg * f_b2b * (f_sog_opp if market == "SOG" else f_def)
                    if use_goalie:
                        mult *= f_goalie

                    adj_lam = max(0.05, base_lam * mult)

                    # Prioridad: línea y momio REAL de Parlay API (caché 4h) -> Fallback Poisson
                    real_prop = game_odds_bucket.get(p_norm, {}).get(market)
                    if real_prop:
                        final_line = float(real_prop["line"])
                        est_odds = float(real_prop["over_odds"])
                        odds_source = real_prop.get("source", "Parlay API")
                    else:
                        final_line = float(default_line)
                        est_odds = self._estimate_market_over_odds(base_lam, final_line)
                        odds_source = "Poisson (Estimado)"

                    prob_val = _poisson_over_prob(adj_lam, final_line)
                    prob_pct = round(prob_val * 100.0, 2)
                    hit_rate_l10 = round((sum(1 for v in l10_vals if v > final_line) / max(len(l10_vals), 1)) * 100.0, 1)
                    fair_odds = round(1.0 / max(prob_val, 0.01), 2)
                    ev_pct = round(((prob_val * est_odds) - 1.0) * 100.0, 2)

                    prop_obj = {
                        "game_id": str(game["game_id"]),
                        "date_str": date_str,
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
                        "line": final_line,
                        "label": label_tpl.format(line=final_line),
                        "proj": round(adj_lam, 2),
                        "season_avg": round(season_avg, 2),
                        "l10_avg": round(l10_avg, 2),
                        "l10_hit_rate": hit_rate_l10,
                        "prob": prob_pct,
                        "fair_odds": fair_odds,
                        "odds": est_odds,
                        "odds_source": odds_source,
                        "ev_pct": ev_pct,
                        "status": game["status"],
                        "audit_status": "PENDING",
                    }
                    prop_obj.update(_build_lock_meta(prop_obj, now_utc, tz_mx))
                    out_props.append(prop_obj)

        return out_props

    def _pick_diversified_top3(self, cands: list) -> list:
        """
        Elige Top 3 diversificado (MÁXIMO 1 prop por equipo):
        1) Primero prioridad élite: prob >= 61%, cuota >= 1.45 y EV >= +2.5%.
        2) Si no se completan 3 élite, rellena con los mejores disponibles (prob >= 55%, cuota >= 1.43)
           respetando máximo 1 por equipo.
        """
        sort_key = lambda x: (x["prob"] * 0.55 + x.get("ev_pct", 0) * 2.0 + x["l10_hit_rate"] * 0.15)
        elite = sorted(
            [p for p in cands if p["prob"] >= 61.0 and p["odds"] >= 1.45 and p.get("ev_pct", -99.0) >= 2.5],
            key=sort_key,
            reverse=True,
        )
        fallback = sorted(
            [p for p in cands if p["prob"] >= 55.0 and p["odds"] >= 1.43],
            key=sort_key,
            reverse=True,
        )

        chosen = []
        used_teams = set()
        for pool in (elite, fallback):
            for p in pool:
                if p["team"] in used_teams:
                    continue
                chosen.append(p)
                used_teams.add(p["team"])
                if len(chosen) == 3:
                    return chosen
        return chosen

    def sync_daily_props(self):
        now_utc = datetime.now(timezone.utc)
        tz_mx = timezone(timedelta(hours=-6))
        now_mx = now_utc.astimezone(tz_mx)
        today_str = now_mx.strftime("%Y%m%d")

        saved_periods = self.vault.get_all_periods("nhl_props") or {}

        games_all = self.nhl.upcoming_games or []
        props_odds_map = self.odds_provider.get_player_props_map(
            "nhl",
            has_upcoming_games=len(games_all) > 0,
        )

        all_cands = []
        by_game = {}
        cands_by_date = {}
        label_by_date = {}

        for g in games_all:
            gid = str(g["game_id"])
            d_str = str(g.get("date_str", today_str))
            if d_str not in label_by_date:
                k_dt = _parse_kickoff_utc(g.get("kickoff", ""))
                label_by_date[d_str] = k_dt.astimezone(tz_mx).strftime("%d %b").upper() if k_dt else d_str

            g_props = self._eval_game_props(g, now_utc, tz_mx, props_odds_map=props_odds_map)
            all_cands.extend(g_props)
            cands_by_date.setdefault(d_str, []).extend(g_props)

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
                "date_str": d_str,
                "home_props": pick_team_top3(h_abbr),
                "away_props": pick_team_top3(a_abbr),
            }

        self.by_game = by_game
        self.all_candidates = sorted(all_cands, key=lambda x: (x["prob"], x.get("ev_pct", 0)), reverse=True)

        top3_by_date = {}
        for d_str, d_cands in cands_by_date.items():
            prev_blk = saved_periods.get(d_str, {})
            prev_top3 = prev_blk.get("top3", [])
            prev_locked = [p for p in prev_top3 if p.get("is_locked")]

            fresh_top3 = self._pick_diversified_top3(d_cands)
            if prev_locked:
                merged = list(prev_locked)
                used_teams = {p["team"] for p in merged}
                for cand in fresh_top3:
                    if len(merged) >= 3:
                        break
                    if cand["team"] in used_teams:
                        continue
                    merged.append(cand)
                    used_teams.add(cand["team"])
                final_top3 = merged[:3]
            else:
                final_top3 = fresh_top3

            top3_by_date[d_str] = final_top3

            if final_top3:
                self.vault.save_period_snapshot("nhl_props", d_str, {
                    "date_key": d_str,
                    "label": label_by_date.get(d_str, d_str),
                    "top3": final_top3,
                })

        self.top3_by_date = top3_by_date
        self.daily_top3 = top3_by_date.get(today_str, [])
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
