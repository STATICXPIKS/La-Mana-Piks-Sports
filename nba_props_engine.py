import math
import hashlib
import requests
import numpy as np
from datetime import datetime, timedelta, timezone
from season_vault import SeasonVault
from odds_provider import OddsProvider, _norm_player_name

ESPN_NBA_SLUGS = {
    "GSW": "gs", "NOP": "no", "NYK": "ny", "SAS": "sa", "UTA": "utah", "WAS": "wsh"
}


def _normal_over_prob(mu: float, sigma: float, line: float) -> float:
    """Probabilidad P(X > line) usando distribución Normal (ideal para PTS, REB, AST y PRA en NBA)."""
    sd = max(float(sigma), 0.75)
    z = (float(line) - float(mu)) / sd
    cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return float(np.clip(1.0 - cdf, 0.01, 0.99))


def _parse_kickoff_utc(iso_str: str) -> datetime | None:
    if not iso_str:
        return None
    try:
        return datetime.fromisoformat(str(iso_str).replace("Z", "+00:00")).astimezone(timezone.utc)
    except Exception:
        return None


def _build_lock_meta(prop: dict, now_utc: datetime, tz_mx: timezone) -> dict:
    """
    Mismo criterio de sellado que los juegos y NHL Props:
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


def _to_half_line(val: float) -> float:
    """Redondea al .5 más cercano hacia abajo para evitar push."""
    return round(math.floor(val) + 0.5, 1)


class DunkPropsEngine:
    def __init__(self, nba_engine):
        self.nba = nba_engine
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
        self._roster_cache = {}
        self._gamelog_cache = {}

    def _fetch_team_top_players(self, abbr: str) -> list:
        """Obtiene los 4 jugadores con mayor impacto del equipo vía ESPN roster (con foto real)."""
        if abbr in self._roster_cache:
            return self._roster_cache[abbr]

        slug = ESPN_NBA_SLUGS.get(abbr, abbr.lower())
        players = []
        try:
            url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{slug}/roster"
            r = self.http.get(url, timeout=8)
            if r.status_code != 200:
                return []
            raw_athletes = r.json().get("athletes", [])
            # ESPN puede devolver una lista plana de atletas o grupos con 'items'
            athletes = []
            for entry in raw_athletes:
                if isinstance(entry, dict) and "items" in entry:
                    athletes.extend(entry["items"])
                elif isinstance(entry, dict):
                    athletes.append(entry)

            for ath in athletes:
                pid = str(ath.get("id", "")).strip()
                name = ath.get("displayName") or ath.get("fullName") or ""
                pos = ath.get("position", {}).get("abbreviation", "") if isinstance(ath.get("position"), dict) else ""
                if not pid or not name:
                    continue
                hs_obj = ath.get("headshot", {})
                headshot = hs_obj.get("href", "") if isinstance(hs_obj, dict) else f"https://a.espncdn.com/i/headshots/nba/players/full/{pid}.png"
                if not headshot:
                    headshot = f"https://a.espncdn.com/i/headshots/nba/players/full/{pid}.png"
                impact = float(self.nba.player_impact_map.get(name.strip().lower(), 0.25))
                players.append({
                    "player_id": pid,
                    "player": name,
                    "pos": pos or "JUG",
                    "headshot": headshot,
                    "impact": impact,
                })
        except Exception as e:
            print(f"[NBA PROPS WARN] Roster {abbr}: {e}")
            return []

        players.sort(key=lambda x: x["impact"], reverse=True)
        top_players = players[:4]
        self._roster_cache[abbr] = top_players
        return top_players

    def _fetch_player_stats_fallback(self, player_id: str) -> dict | None:
        """Respaldo: lee promedios de temporada (PPG, RPG, APG) desde ESPN Athlete overview/stats."""
        try:
            url = f"https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/athletes/{player_id}/overview"
            r = self.http.get(url, timeout=7)
            if r.status_code != 200:
                return None
            data = r.json()
            stats_root = data.get("statistics", {})
            labels = [str(x).upper() for x in stats_root.get("names", [])]
            splits = stats_root.get("splits", [])
            if not labels or not splits:
                return None
            vals = splits[0].get("stats", [])
            if not vals:
                return None

            def _grab(keys):
                for k in keys:
                    if k in labels:
                        idx = labels.index(k)
                        if idx < len(vals):
                            try:
                                return float(str(vals[idx]).strip())
                            except Exception:
                                pass
                return None

            pts = _grab(["AVGPTS", "PTS"])
            reb = _grab(["AVGREBOUNDS", "AVGREB", "REB"])
            ast = _grab(["AVGASSISTS", "AVGAST", "AST"])
            if pts is None:
                return None
            reb = reb if reb is not None else 4.0
            ast = ast if ast is not None else 3.0
            pra = pts + reb + ast

            return {
                "gp": 10,
                "pts_season": pts, "reb_season": reb, "ast_season": ast, "pra_season": pra,
                "pts_l10": pts, "reb_l10": reb, "ast_l10": ast, "pra_l10": pra,
                "pts_list": [pts] * 5, "reb_list": [reb] * 5, "ast_list": [ast] * 5, "pra_list": [pra] * 5,
                "pts_std": max(3.5, pts * 0.28),
                "reb_std": max(1.8, reb * 0.35),
                "ast_std": max(1.6, ast * 0.38),
                "pra_std": max(4.8, pra * 0.26),
            }
        except Exception:
            return None

    def _fetch_player_l10(self, player_id: str) -> dict | None:
        """Descarga los últimos 10 juegos reales del jugador desde ESPN gamelog (con respaldo automático)."""
        if player_id in self._gamelog_cache:
            return self._gamelog_cache[player_id]

        out = None
        try:
            url = f"https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/athletes/{player_id}/gamelog"
            r = self.http.get(url, timeout=7)
            if r.status_code == 200:
                data = r.json()
                labels = [str(x).upper() for x in (data.get("labels") or data.get("names") or [])]
                idx_pts = labels.index("PTS") if "PTS" in labels else -1
                idx_reb = labels.index("REB") if "REB" in labels else -1
                idx_ast = labels.index("AST") if "AST" in labels else -1

                pts_list, reb_list, ast_list, pra_list = [], [], [], []
                if idx_pts >= 0 and idx_reb >= 0 and idx_ast >= 0:
                    for st in data.get("seasonTypes", []):
                        for cat in st.get("categories", []):
                            for ev in cat.get("events", []):
                                stats = ev.get("stats", [])
                                if len(stats) <= max(idx_pts, idx_reb, idx_ast):
                                    continue
                                try:
                                    p = float(stats[idx_pts])
                                    rb = float(stats[idx_reb])
                                    a = float(stats[idx_ast])
                                except Exception:
                                    continue
                                pts_list.append(p)
                                reb_list.append(rb)
                                ast_list.append(a)
                                pra_list.append(p + rb + a)

                if len(pts_list) >= 2:
                    recent_pts = pts_list[:10]
                    recent_reb = reb_list[:10]
                    recent_ast = ast_list[:10]
                    recent_pra = pra_list[:10]
                    out = {
                        "gp": len(pts_list),
                        "pts_season": float(np.mean(pts_list)),
                        "reb_season": float(np.mean(reb_list)),
                        "ast_season": float(np.mean(ast_list)),
                        "pra_season": float(np.mean(pra_list)),
                        "pts_l10": float(np.mean(recent_pts)),
                        "reb_l10": float(np.mean(recent_reb)),
                        "ast_l10": float(np.mean(recent_ast)),
                        "pra_l10": float(np.mean(recent_pra)),
                        "pts_list": recent_pts,
                        "reb_list": recent_reb,
                        "ast_list": recent_ast,
                        "pra_list": recent_pra,
                        "pts_std": float(np.std(recent_pts)) if len(recent_pts) >= 4 else max(3.5, float(np.mean(recent_pts)) * 0.28),
                        "reb_std": float(np.std(recent_reb)) if len(recent_reb) >= 4 else max(1.8, float(np.mean(recent_reb)) * 0.35),
                        "ast_std": float(np.std(recent_ast)) if len(recent_ast) >= 4 else max(1.6, float(np.mean(recent_ast)) * 0.38),
                        "pra_std": float(np.std(recent_pra)) if len(recent_pra) >= 4 else max(4.8, float(np.mean(recent_pra)) * 0.26),
                    }
        except Exception:
            pass

        if out is None:
            out = self._fetch_player_stats_fallback(player_id)

        if out is not None:
            self._gamelog_cache[player_id] = out
        return out

    def _estimate_market_over_odds(self, base_mu: float, sigma: float, line: float) -> float:
        mkt_prob = _normal_over_prob(base_mu, sigma, line)
        imp = min(0.90, max(0.20, mkt_prob))
        return round(max(1.25, (1.0 / imp) * 0.94), 2)

    def _eval_game_props(self, game: dict, now_utc: datetime, tz_mx: timezone, props_odds_map: dict = None) -> list:
        sim = game.get("simulation", {})
        h_abbr = game["home_team"]
        a_abbr = game["away_team"]
        date_str = str(game.get("date_str", ""))
        exp_pace = float(sim.get("expected_pace", 99.0))
        f_pace = float(np.clip(exp_pace / 99.0, 0.94, 1.07))
        game_odds_bucket = (props_odds_map or {}).get(f"{a_abbr}_{h_abbr}", {})

        out_props = []
        for side, team_abbr, opp_abbr, opp_is_b2b, own_is_b2b in [
            ("home", h_abbr, a_abbr, sim.get("away_b2b", False), sim.get("home_b2b", False)),
            ("away", a_abbr, h_abbr, sim.get("home_b2b", False), sim.get("away_b2b", False)),
        ]:
            opp_ts = self.nba.team_stats.get(opp_abbr, {})
            opp_drtg = float(opp_ts.get("drtg", 114.6))
            f_def = float(np.clip(opp_drtg / 114.6, 0.91, 1.09))
            f_b2b = (1.02 if opp_is_b2b else 1.0) * (0.97 if own_is_b2b else 1.0)

            team_logo = game.get("home_logo", "") if side == "home" else game.get("away_logo", "")
            team_name = self.nba.team_stats.get(team_abbr, {}).get("name", team_abbr)

            players = self._fetch_team_top_players(team_abbr)
            for pl in players:
                l10 = self._fetch_player_l10(pl["player_id"])
                if not l10:
                    continue

                p_norm = _norm_player_name(pl["player"])
                markets_cfg = [
                    ("PTS", l10["pts_season"], l10["pts_l10"], l10["pts_list"], l10["pts_std"], "Over {line} Puntos (PTS)", True),
                    ("REB", l10["reb_season"], l10["reb_l10"], l10["reb_list"], l10["reb_std"], "Over {line} Rebotes (REB)", False),
                    ("AST", l10["ast_season"], l10["ast_l10"], l10["ast_list"], l10["ast_std"], "Over {line} Asistencias (AST)", False),
                    ("PRA", l10["pra_season"], l10["pra_l10"], l10["pra_list"], l10["pra_std"], "Over {line} P+A+R (PRA)", True),
                ]

                for market, season_avg, l10_avg, l10_vals, sigma, label_tpl, use_def in markets_cfg:
                    base_mu = (0.60 * season_avg) + (0.40 * l10_avg)
                    if base_mu < (4.0 if market == "PTS" else (1.5 if market in ("REB", "AST") else 7.0)):
                        continue

                    l3_avg = float(np.mean(l10_vals[:3])) if len(l10_vals) >= 3 else l10_avg
                    f_reg = (
                        0.94 if (season_avg > 0 and l3_avg > season_avg * 1.28)
                        else (1.03 if (season_avg > 0 and l3_avg < season_avg * 0.72) else 1.0)
                    )

                    mult = f_reg * f_pace * f_b2b * (f_def if use_def else 1.0)
                    adj_mu = max(0.5, base_mu * mult)

                    # Prioridad: línea y momio REAL de Parlay API (caché 4h) -> Fallback Normal
                    real_prop = game_odds_bucket.get(p_norm, {}).get(market)
                    if real_prop:
                        final_line = float(real_prop["line"])
                        est_odds = float(real_prop["over_odds"])
                        odds_source = real_prop.get("source", "Parlay API")
                    else:
                        final_line = _to_half_line(base_mu * 0.96)
                        est_odds = self._estimate_market_over_odds(base_mu, sigma, final_line)
                        odds_source = "Normal (Estimado)"

                    prob_val = _normal_over_prob(adj_mu, sigma, final_line)
                    prob_pct = round(prob_val * 100.0, 2)
                    hit_rate_l10 = round((sum(1 for v in l10_vals if v > final_line) / max(len(l10_vals), 1)) * 100.0, 1)
                    fair_odds = round(1.0 / max(prob_val, 0.01), 2)
                    ev_pct = round(((prob_val * est_odds) - 1.0) * 100.0, 2)

                    prop_obj = {
                        "game_id": str(game["game_id"]),
                        "date_str": date_str,
                        "matchup": f"{a_abbr} @ {h_abbr}",
                        "kickoff": game["kickoff"],
                        "player_id": pl["player_id"],
                        "player": pl["player"],
                        "headshot": pl["headshot"],
                        "team": team_abbr,
                        "team_name": team_name,
                        "team_logo": team_logo,
                        "opp": opp_abbr,
                        "pos": pl["pos"],
                        "market": market,
                        "line": final_line,
                        "label": label_tpl.format(line=final_line),
                        "proj": round(adj_mu, 2),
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
        """Elige Top 3 diario diversificado (máximo 1 prop por equipo)."""
        sort_key = lambda x: (x["prob"] * 0.55 + x.get("ev_pct", 0) * 2.0 + x["l10_hit_rate"] * 0.15)
        elite = sorted(
            [p for p in cands if p["prob"] >= 60.0 and p["odds"] >= 1.45 and p.get("ev_pct", -99.0) >= 2.0],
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

        saved_periods = self.vault.get_all_periods("nba_props") or {}

        games_all = self.nba.upcoming_games or []
        props_odds_map = self.odds_provider.get_player_props_map(
            "nba",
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
                self.vault.save_period_snapshot("nba_props", d_str, {
                    "date_key": d_str,
                    "label": label_by_date.get(d_str, d_str),
                    "top3": final_top3,
                })

        self.top3_by_date = top3_by_date
        self.daily_top3 = top3_by_date.get(today_str, [])
        self._recompute_record()
        print(f"[NBA PROPS] Completado: {len(self.all_candidates)} candidatos en {len(self.by_game)} juegos.")

    def _recompute_record(self):
        saved = self.vault.get_all_periods("nba_props") or {}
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
