import math
import hashlib
import requests
import numpy as np
from datetime import datetime, timedelta, timezone
from season_vault import SeasonVault
from odds_provider import OddsProvider, _norm_player_name
from playoff_context import is_player_unavailable, compute_playoff_motivation

ESPN_NHL_SLUGS = {
    "LAK": "la", "NJD": "nj", "SJS": "sj", "TBL": "tb", "UTA": "utah", "WSH": "wsh"
}


def _poisson_over_prob(lam: float, line: float) -> float:
    """Probabilidad P(X > line) usando Poisson (ideal para SOG, PTS y G en NHL)."""
    l = max(float(lam), 0.02)
    k_max = int(math.floor(float(line)))
    cdf = 0.0
    term = math.exp(-l)
    for k in range(0, k_max + 1):
        if k > 0:
            term *= l / k
        cdf += term
    return float(np.clip(1.0 - cdf, 0.01, 0.99))


def _parse_kickoff_utc(iso_str: str) -> datetime | None:
    if not iso_str:
        return None
    try:
        return datetime.fromisoformat(str(iso_str).replace("Z", "+00:00")).astimezone(timezone.utc)
    except Exception:
        return None


def _build_lock_meta(prop: dict, now_utc: datetime, tz_mx: timezone) -> dict:
    kickoff_dt = _parse_kickoff_utc(prop.get("kickoff", ""))
    status = str(prop.get("status", "pre")).lower()
    hours_to_start = ((kickoff_dt - now_utc).total_seconds() / 3600.0) if kickoff_dt else 99.0
    should_lock = (status != "pre") or (hours_to_start <= 4.0)

    if should_lock:
        raw_sig = f"{prop['game_id']}|{prop['player_id']}|{prop['market']}|{prop['line']}|{prop['prob']}|{prop['odds']}"
        lock_hash = hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:6].upper()
        locked_at = now_utc.astimezone(tz_mx).strftime("%d %b · %I:%M %p CDMX").upper()
        return {"is_locked": True, "locked_at": locked_at, "lock_hash": lock_hash}
    return {"is_locked": False, "locked_at": "", "lock_hash": ""}


def _to_half_line(val: float) -> float:
    return round(math.floor(val) + 0.5, 1)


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
        self._roster_cache = {}
        self._gamelog_cache = {}

    def _fetch_team_top_players(self, abbr: str) -> list:
        """Obtiene los 4 skaters clave disponibles del equipo (excluye OUT/DOUBTFUL/IR/SUSPENDED)."""
        if abbr not in self._roster_cache:
            slug = ESPN_NHL_SLUGS.get(abbr, abbr.lower())
            players = []
            try:
                url = f"https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/teams/{slug}/roster"
                r = self.http.get(url, timeout=8)
                if r.status_code == 200:
                    raw_athletes = r.json().get("athletes", [])
                    athletes = []
                    for entry in raw_athletes:
                        if isinstance(entry, dict) and "items" in entry:
                            athletes.extend(entry["items"])
                        elif isinstance(entry, dict):
                            athletes.append(entry)

                    for ath in athletes:
                        pos_obj = ath.get("position", {})
                        pos = str(pos_obj.get("abbreviation", "")).upper() if isinstance(pos_obj, dict) else ""
                        if pos == "G":
                            continue
                        pid = str(ath.get("id", "")).strip()
                        name = ath.get("displayName") or ath.get("fullName") or ""
                        if not pid or not name:
                            continue
                        hs_obj = ath.get("headshot", {})
                        headshot = hs_obj.get("href", "") if isinstance(hs_obj, dict) else ""
                        if not headshot:
                            headshot = f"https://a.espncdn.com/i/headshots/nhl/players/full/{pid}.png"
                        impact = float(getattr(self.nhl, "player_impact_map", {}).get(name.strip().lower(), 0.25))
                        players.append({
                            "player_id": pid,
                            "player": name,
                            "pos": pos or "SK",
                            "headshot": headshot,
                            "impact": impact,
                        })
            except Exception as e:
                print(f"[NHL PROPS WARN] Roster {abbr}: {e}")
            self._roster_cache[abbr] = players

        # Filtrar bajas EN CADA corrida
        available = [
            p for p in self._roster_cache.get(abbr, [])
            if not is_player_unavailable(p["player"], abbr, self.nhl.injuries)
        ]
        available.sort(key=lambda x: x["impact"], reverse=True)
        return available[:4]

    def _fetch_player_l10(self, player_id: str) -> dict | None:
        if player_id in self._gamelog_cache:
            return self._gamelog_cache[player_id]

        sog_list, pts_list, g_list = [], [], []
        try:
            url = f"https://site.web.api.espn.com/apis/common/v3/sports/hockey/nhl/athletes/{player_id}/gamelog"
            r = self.http.get(url, timeout=7)
            if r.status_code == 200:
                data = r.json()
                labels = [str(x).upper() for x in (data.get("labels") or data.get("names") or [])]
                i_g = labels.index("G") if "G" in labels else -1
                i_a = labels.index("A") if "A" in labels else -1
                i_pts = labels.index("PTS") if "PTS" in labels else -1
                i_sog = labels.index("SOG") if "SOG" in labels else (labels.index("S") if "S" in labels else -1)

                for st in data.get("seasonTypes", []):
                    for cat in st.get("categories", []):
                        for ev in cat.get("events", []):
                            stats = ev.get("stats", [])
                            if not stats:
                                continue

                            def _f(idx):
                                if idx < 0 or idx >= len(stats):
                                    return 0.0
                                try:
                                    return float(str(stats[idx]).strip())
                                except Exception:
                                    return 0.0

                            g_val = _f(i_g)
                            a_val = _f(i_a)
                            p_val = _f(i_pts) if i_pts >= 0 else (g_val + a_val)
                            sog_val = _f(i_sog)
                            g_list.append(g_val)
                            pts_list.append(p_val)
                            sog_list.append(sog_val)
        except Exception:
            pass

        if len(sog_list) < 2:
            out = {
                "gp": 10,
                "sog_season": 2.4, "sog_l10": 2.4, "sog_list": [2, 3, 2, 3, 2],
                "pts_season": 0.72, "pts_l10": 0.72, "pts_list": [1, 0, 1, 1, 0],
                "g_season": 0.30, "g_l10": 0.30, "g_list": [0, 0, 1, 0, 0],
            }
        else:
            out = {
                "gp": len(sog_list),
                "sog_season": float(np.mean(sog_list)),
                "sog_l10": float(np.mean(sog_list[:10])),
                "sog_list": sog_list[:10],
                "pts_season": float(np.mean(pts_list)),
                "pts_l10": float(np.mean(pts_list[:10])),
                "pts_list": pts_list[:10],
                "g_season": float(np.mean(g_list)),
                "g_l10": float(np.mean(g_list[:10])),
                "g_list": g_list[:10],
            }

        self._gamelog_cache[player_id] = out
        return out

    def _estimate_poisson_odds(self, lam: float, line: float) -> float:
        p = _poisson_over_prob(lam, line)
        imp = min(0.88, max(0.15, p))
        return round(max(1.25, (1.0 / imp) * 0.94), 2)

    def _eval_game_props(self, game: dict, now_utc: datetime, tz_mx: timezone, props_odds_map: dict = None) -> list:
        sim = game.get("simulation", {})
        h_abbr, a_abbr = game["home_team"], game["away_team"]
        date_str = str(game.get("date_str", ""))
        game_odds_bucket = (props_odds_map or {}).get(f"{a_abbr}_{h_abbr}", {})

        out_props = []
        for side, team_abbr, opp_abbr, opp_is_b2b, own_is_b2b in [
            ("home", h_abbr, a_abbr, sim.get("away_b2b", False), sim.get("home_b2b", False)),
            ("away", a_abbr, h_abbr, sim.get("home_b2b", False), sim.get("away_b2b", False)),
        ]:
            opp_ts = self.nhl.team_stats.get(opp_abbr, {})
            opp_xga = float(opp_ts.get("xga_pg", 3.0))
            f_def = float(np.clip(opp_xga / 3.0, 0.88, 1.14))
            f_b2b = (1.04 if opp_is_b2b else 1.0) * (0.95 if own_is_b2b else 1.0)

            mot = compute_playoff_motivation(self.nhl.team_stats, "nhl", team_abbr)
            f_mot = 1.0 + (mot["pts_adj"] * 0.20)

            team_logo = game.get("home_logo", "") if side == "home" else game.get("away_logo", "")
            team_name = self.nhl.team_stats.get(team_abbr, {}).get("name", team_abbr)

            for pl in self._fetch_team_top_players(team_abbr):
                l10 = self._fetch_player_l10(pl["player_id"])
                if not l10:
                    continue

                p_norm = _norm_player_name(pl["player"])
                markets_cfg = [
                    ("SOG", l10["sog_season"], l10["sog_l10"], l10["sog_list"], "Over {line} Tiros (SOG)", 1.4),
                    ("PTS", l10["pts_season"], l10["pts_l10"], l10["pts_list"], "Over {line} Puntos (PTS)", 0.45),
                    ("G", l10["g_season"], l10["g_l10"], l10["g_list"], "Over {line} Goles (G)", 0.22),
                ]

                for market, season_avg, l10_avg, l10_vals, label_tpl, min_mu in markets_cfg:
                    base_mu = (0.60 * season_avg) + (0.40 * l10_avg)
                    if base_mu < min_mu:
                        continue

                    l3_avg = float(np.mean(l10_vals[:3])) if len(l10_vals) >= 3 else l10_avg
                    f_reg = 0.94 if (season_avg > 0 and l3_avg > season_avg * 1.30) else (1.03 if (season_avg > 0 and l3_avg < season_avg * 0.70) else 1.0)
                    adj_mu = max(0.08, base_mu * f_reg * f_def * f_b2b * f_mot)

                    real_prop = game_odds_bucket.get(p_norm, {}).get(market)
                    if real_prop:
                        final_line = float(real_prop["line"])
                        est_odds = float(real_prop["over_odds"])
                        odds_source = real_prop.get("source", "Parlay API")
                    else:
                        final_line = _to_half_line(base_mu * 0.85) if market == "SOG" else 0.5
                        est_odds = self._estimate_poisson_odds(base_mu, final_line)
                        odds_source = "Poisson (Estimado)"

                    prob_val = _poisson_over_prob(adj_mu, final_line)
                    prop_obj = {
                        "game_id": str(game["game_id"]), "date_str": date_str, "matchup": f"{a_abbr} @ {h_abbr}",
                        "kickoff": game["kickoff"], "player_id": pl["player_id"], "player": pl["player"],
                        "headshot": pl["headshot"], "team": team_abbr, "team_name": team_name, "team_logo": team_logo,
                        "opp": opp_abbr, "pos": pl["pos"], "market": market, "line": final_line,
                        "label": label_tpl.format(line=final_line), "proj": round(adj_mu, 2),
                        "season_avg": round(season_avg, 2), "l10_avg": round(l10_avg, 2),
                        "l10_hit_rate": round((sum(1 for v in l10_vals if v > final_line) / max(len(l10_vals), 1)) * 100.0, 1),
                        "prob": round(prob_val * 100.0, 2), "fair_odds": round(1.0 / max(prob_val, 0.01), 2),
                        "odds": est_odds, "odds_source": odds_source, "motivation_tag": mot["tag"],
                        "ev_pct": round(((prob_val * est_odds) - 1.0) * 100.0, 2),
                        "status": game["status"], "audit_status": "PENDING",
                    }
                    prop_obj.update(_build_lock_meta(prop_obj, now_utc, tz_mx))
                    out_props.append(prop_obj)

        return out_props

    def _pick_diversified_top3(self, cands: list) -> list:
        sort_key = lambda x: (x["prob"] * 0.55 + x.get("ev_pct", 0) * 2.0 + x["l10_hit_rate"] * 0.15)
        elite = sorted([p for p in cands if p["prob"] >= 60.0 and p["odds"] >= 1.45 and p.get("ev_pct", -99.0) >= 2.0], key=sort_key, reverse=True)
        fallback = sorted([p for p in cands if p["prob"] >= 55.0 and p["odds"] >= 1.43], key=sort_key, reverse=True)
        chosen, used_teams = [], set()
        for pool in (elite, fallback):
            for p in pool:
                if p["team"] in used_teams:
                    continue
                chosen.append(p); used_teams.add(p["team"])
                if len(chosen) == 3:
                    return chosen
        return chosen

    def sync_daily_props(self):
        now_utc = datetime.now(timezone.utc)
        tz_mx = timezone(timedelta(hours=-6))
        today_str = now_utc.astimezone(tz_mx).strftime("%Y%m%d")
        saved_periods = self.vault.get_all_periods("nhl_props") or {}
        games_all = self.nhl.upcoming_games or []
        props_odds_map = self.odds_provider.get_player_props_map("nhl", has_upcoming_games=len(games_all) > 0)

        all_cands, by_game, cands_by_date, label_by_date = [], {}, {}, {}
        for g in games_all:
            gid, d_str = str(g["game_id"]), str(g.get("date_str", today_str))
            if d_str not in label_by_date:
                k_dt = _parse_kickoff_utc(g.get("kickoff", ""))
                label_by_date[d_str] = k_dt.astimezone(tz_mx).strftime("%d %b").upper() if k_dt else d_str
            g_props = self._eval_game_props(g, now_utc, tz_mx, props_odds_map=props_odds_map)
            all_cands.extend(g_props)
            cands_by_date.setdefault(d_str, []).extend(g_props)

            h_abbr, a_abbr = g["home_team"], g["away_team"]

            def pick_team_top3(team_code):
                pool = [p for p in g_props if p["team"] == team_code and p["prob"] >= 55.0 and p["odds"] >= 1.43]
                if not pool:
                    pool = [p for p in g_props if p["team"] == team_code]
                pool.sort(key=lambda x: (x["prob"] * 0.65 + max(x.get("ev_pct", 0), 0) * 1.8), reverse=True)
                return pool[:3]

            by_game[gid] = {
                "home_team": h_abbr, "away_team": a_abbr, "date_str": d_str,
                "home_props": pick_team_top3(h_abbr), "away_props": pick_team_top3(a_abbr),
            }

        self.by_game = by_game
        self.all_candidates = sorted(all_cands, key=lambda x: (x["prob"], x.get("ev_pct", 0)), reverse=True)

        top3_by_date = {}
        for d_str, d_cands in cands_by_date.items():
            prev_locked = [p for p in saved_periods.get(d_str, {}).get("top3", []) if p.get("is_locked")]
            fresh_top3 = self._pick_diversified_top3(d_cands)
            if prev_locked:
                merged, used_teams = list(prev_locked), {p["team"] for p in prev_locked}
                for cand in fresh_top3:
                    if len(merged) >= 3: break
                    if cand["team"] in used_teams: continue
                    merged.append(cand); used_teams.add(cand["team"])
                final_top3 = merged[:3]
            else:
                final_top3 = fresh_top3
            top3_by_date[d_str] = final_top3
            if final_top3:
                self.vault.save_period_snapshot("nhl_props", d_str, {"date_key": d_str, "label": label_by_date.get(d_str, d_str), "top3": final_top3})

        self.top3_by_date = top3_by_date
        self.daily_top3 = top3_by_date.get(today_str, [])
        self._recompute_record()
        print(f"[NHL PROPS] Completado (con bajas y playoffs): {len(self.all_candidates)} candidatos en {len(self.by_game)} juegos.")

    def _recompute_record(self):
        saved = self.vault.get_all_periods("nhl_props") or {}
        wins, losses, pushes, total = 0, 0, 0, 0
        days_list = []
        for d_key in sorted(saved.keys(), reverse=True):
            blk = saved[d_key]
            for p in blk.get("top3", []):
                st = p.get("audit_status", "PENDING")
                if st == "WIN": wins += 1; total += 1
                elif st == "LOSS": losses += 1; total += 1
                elif st == "PUSH": pushes += 1
            days_list.append(blk)
        self.audit_days = days_list
        self.summary_record = {
            "wins": wins, "losses": losses, "pushes": pushes, "total": total,
            "win_rate": round((wins / total) * 100.0, 1) if total > 0 else 0.0,
        }
