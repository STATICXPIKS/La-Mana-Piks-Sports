import math
import hashlib
import requests
import numpy as np
from datetime import datetime, timedelta, timezone
from season_vault import SeasonVault
from odds_provider import OddsProvider, _norm_player_name
from playoff_context import is_player_unavailable, compute_playoff_motivation

ESPN_NFL_SLUGS = {
    "WAS": "wsh", "LAR": "lar", "JAX": "jax"
}


def _normal_over_prob(mu: float, sigma: float, line: float) -> float:
    sd = max(float(sigma), 0.75)
    z = (float(line) - float(mu)) / sd
    cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return float(np.clip(1.0 - cdf, 0.01, 0.99))


def _poisson_over_prob(lam: float, line: float) -> float:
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
        raw_sig = f"{prop['game_id']}|{prop['player_id']}|{prop['market']}|{prop['side']}|{prop['line']}|{prop['prob']}|{prop['odds']}"
        lock_hash = hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:6].upper()
        locked_at = now_utc.astimezone(tz_mx).strftime("%d %b · %I:%M %p CDMX").upper()
        return {"is_locked": True, "locked_at": locked_at, "lock_hash": lock_hash}
    return {"is_locked": False, "locked_at": "", "lock_hash": ""}


def _to_half_line(val: float) -> float:
    return round(math.floor(val) + 0.5, 1)


class BlitzPropsEngine:
    def __init__(self, nfl_engine):
        self.nfl = nfl_engine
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
        """Obtiene los titulares ofensivos reales y disponibles (excluye lesionados y suplentes sin impacto)."""
        if abbr not in self._roster_cache:
            slug = ESPN_NFL_SLUGS.get(abbr, abbr.lower())
            team_imp = self.nfl.player_impact_map.get(abbr, {})
            starter_qb_name = str(self.nfl.team_stats.get(abbr, {}).get("qb_name", "")).strip().lower()
            starter_qb_last = starter_qb_name.split()[-1] if starter_qb_name else ""
            players = []
            try:
                url = f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams/{slug}/roster"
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
                        if pos not in ("QB", "RB", "WR", "TE"):
                            continue
                        pid = str(ath.get("id", "")).strip()
                        name = ath.get("displayName") or ath.get("fullName") or ""
                        if not pid or not name:
                            continue
                        hs_obj = ath.get("headshot", {})
                        headshot = hs_obj.get("href", "") if isinstance(hs_obj, dict) else ""
                        if not headshot:
                            headshot = f"https://a.espncdn.com/i/headshots/nfl/players/full/{pid}.png"

                        name_low = name.strip().lower()
                        last_name = name_low.split()[-1] if name_low else ""

                        # Buscar impacto real (por nombre completo o apellido)
                        impact = team_imp.get(name_low)
                        if impact is None and last_name:
                            matches = [v for k, v in team_imp.items() if k.endswith(last_name)]
                            if matches:
                                impact = max(matches)

                        # Si no está en player_impact_map de nflverse, asignar impacto bajo para no superar a titulares
                        if impact is None:
                            impact = 0.0

                        is_real_qb_starter = False
                        if pos == "QB" and starter_qb_last:
                            if starter_qb_name == name_low or (last_name and last_name == starter_qb_last):
                                is_real_qb_starter = True
                                impact = max(impact, 10.0)  # Garantiza que el QB titular real quede #1

                        players.append({
                            "player_id": pid,
                            "player": name,
                            "pos": pos,
                            "headshot": headshot,
                            "impact": float(impact),
                            "is_qb_starter": is_real_qb_starter,
                        })
            except Exception as e:
                print(f"[NFL PROPS WARN] Roster {abbr}: {e}")
            self._roster_cache[abbr] = players

        # Filtrar bajas EN CADA sincronización (OUT / DOUBTFUL / IR / SUSPENDED)
        available = [
            p for p in self._roster_cache.get(abbr, [])
            if not is_player_unavailable(p["player"], abbr, self.nfl.injuries)
        ]

        picked = []
        # Para QB: priorizar titular real con impacto > 0
        qbs = sorted(
            [p for p in available if p["pos"] == "QB" and (p["is_qb_starter"] or p["impact"] > 0)],
            key=lambda x: (x["is_qb_starter"], x["impact"]),
            reverse=True,
        )
        picked.extend(qbs[:1])

        # Para RB, WR, TE: solo jugadores con impacto real registrado (evita suplentes de banca)
        for pos, limit in [("RB", 2), ("WR", 2), ("TE", 1)]:
            grp = sorted(
                [p for p in available if p["pos"] == pos and p["impact"] > 0],
                key=lambda x: x["impact"],
                reverse=True,
            )
            picked.extend(grp[:limit])
        return picked

    def _fetch_player_gamelog(self, player_id: str, pos: str) -> dict | None:
        if player_id in self._gamelog_cache:
            return self._gamelog_cache[player_id]

        pass_yds, rush_yds, rush_att, rec_yds, rec, tds = [], [], [], [], [], []
        try:
            url = f"https://site.web.api.espn.com/apis/common/v3/sports/football/nfl/athletes/{player_id}/gamelog"
            r = self.http.get(url, timeout=7)
            if r.status_code == 200:
                data = r.json()
                labels = [str(x).upper() for x in (data.get("labels") or data.get("names") or [])]

                def _find_idx(candidates):
                    for c in candidates:
                        if c in labels:
                            return labels.index(c)
                    return -1

                i_pyds = _find_idx(["PASSYDS", "PYDS"]) if pos == "QB" else -1
                i_ratt = _find_idx(["CAR", "RUSHATT", "ATT"]) if pos in ("RB", "QB") else -1
                i_ryds = _find_idx(["RUSHYDS", "RYDS"]) if pos in ("RB", "QB") else -1
                i_rec = _find_idx(["REC"]) if pos in ("WR", "TE", "RB") else -1
                i_recyds = _find_idx(["RECYDS"]) if pos in ("WR", "TE", "RB") else -1
                i_td = _find_idx(["TD", "RUSHTD", "RECTD", "TOTTD"])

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
                                    return float(str(stats[idx]).replace(",", "").strip())
                                except Exception:
                                    return 0.0

                            if i_pyds >= 0: pass_yds.append(_f(i_pyds))
                            if i_ratt >= 0: rush_att.append(_f(i_ratt))
                            if i_ryds >= 0: rush_yds.append(_f(i_ryds))
                            if i_rec >= 0: rec.append(_f(i_rec))
                            if i_recyds >= 0: rec_yds.append(_f(i_recyds))
                            if i_td >= 0: tds.append(_f(i_td))
        except Exception:
            pass

        def _pack(vals, default_sd):
            recent = vals[:8] if vals else []
            # NO inventar promedios fijos (evita el bug de 225.0 -> 211.5 Yds Pase)
            if len(recent) >= 2:
                return {
                    "season": float(np.mean(vals)),
                    "l8": float(np.mean(recent)),
                    "std": float(np.std(recent)) if len(recent) >= 3 else max(default_sd, float(np.mean(recent)) * 0.30),
                    "vals": recent,
                }
            return None

        out = {
            "pass_yds": _pack(pass_yds, 48.0),
            "rush_yds": _pack(rush_yds, 22.0),
            "rush_att": _pack(rush_att, 4.0),
            "rec_yds": _pack(rec_yds, 22.0),
            "rec": _pack(rec, 1.6),
            "td": _pack(tds, 0.5),
        }
        self._gamelog_cache[player_id] = out
        return out

    def _estimate_prob_odds(self, prob: float) -> float:
        imp = min(0.88, max(0.20, prob))
        return round(max(1.25, (1.0 / imp) * 0.94), 2)

    def _eval_game_props(self, game: dict, now_utc: datetime, tz_mx: timezone, props_odds_map: dict = None) -> list:
        sim = game.get("simulation", {})
        h_abbr = game["home_team"]
        a_abbr = game["away_team"]
        week_str = f"W{game.get('week', '')}"
        game_odds_bucket = (props_odds_map or {}).get(f"{a_abbr}_{h_abbr}", {})
        weather = sim.get("weather", {})
        wind_kmh = float(weather.get("wind_kmh", 0) or 0)
        f_wind_pass = 0.94 if (weather.get("roof") == "Outdoor" and wind_kmh >= 24) else 1.0
        f_wind_rush = 1.04 if (weather.get("roof") == "Outdoor" and wind_kmh >= 24) else 1.0

        out_props = []
        for side, team_abbr, opp_abbr in [("home", h_abbr, a_abbr), ("away", a_abbr, h_abbr)]:
            opp_ts = self.nfl.team_stats.get(opp_abbr, {})
            opp_def_pass = float(opp_ts.get("def_pass_epa", 0.0))
            opp_def_rush = float(opp_ts.get("def_rush_epa", 0.0))
            f_pass_def = float(np.clip(1.0 + (opp_def_pass * 0.45), 0.90, 1.12))
            f_rush_def = float(np.clip(1.0 + (opp_def_rush * 0.45), 0.90, 1.12))

            mot = compute_playoff_motivation(self.nfl.team_stats, "nfl", team_abbr)
            f_mot = 1.0 + (mot["pts_adj"] * 0.02)

            team_logo = game.get("home_logo", "") if side == "home" else game.get("away_logo", "")
            team_name = self.nfl.team_stats.get(team_abbr, {}).get("name", team_abbr)

            players = self._fetch_team_top_players(team_abbr)
            for pl in players:
                pos = pl["pos"]
                gl = self._fetch_player_gamelog(pl["player_id"], pos)
                if not gl:
                    continue

                p_norm = _norm_player_name(pl["player"])
                if pos == "QB":
                    markets_cfg = [
                        ("PASS_YDS", gl["pass_yds"], "{side} {line} Yds Pase", "normal", f_pass_def * f_wind_pass * f_mot, 120.0),
                        ("RUSH_YDS", gl["rush_yds"], "{side} {line} Yds Tierra", "normal", f_rush_def * f_wind_rush * f_mot, 10.0),
                        ("RUSH_ATT", gl["rush_att"], "{side} {line} Intentos Carrera", "normal", f_rush_def * f_wind_rush * f_mot, 2.5),
                    ]
                elif pos == "RB":
                    markets_cfg = [
                        ("RUSH_YDS", gl["rush_yds"], "{side} {line} Yds Tierra", "normal", f_rush_def * f_wind_rush * f_mot, 20.0),
                        ("RUSH_ATT", gl["rush_att"], "{side} {line} Intentos Carrera", "normal", f_rush_def * f_wind_rush * f_mot, 6.0),
                        ("REC", gl["rec"], "{side} {line} Recepciones", "normal", f_pass_def * f_wind_pass * f_mot, 1.2),
                        ("TD", gl["td"], "Anota Touchdown (Anytime TD)", "poisson", ((f_rush_def + f_pass_def) / 2.0) * f_mot, 0.25),
                    ]
                else:
                    markets_cfg = [
                        ("REC_YDS", gl["rec_yds"], "{side} {line} Yds Recepción", "normal", f_pass_def * f_wind_pass * f_mot, 18.0),
                        ("REC", gl["rec"], "{side} {line} Recepciones", "normal", f_pass_def * f_wind_pass * f_mot, 1.8),
                        ("TD", gl["td"], "Anota Touchdown (Anytime TD)", "poisson", f_pass_def * f_mot, 0.22),
                    ]

                for market, st, label_tpl, dist_type, mult, min_mu in markets_cfg:
                    # Omitir si el jugador no tiene datos reales suficientes en ESPN
                    if not st:
                        continue

                    base_mu = (0.60 * st["season"]) + (0.40 * st["l8"])
                    if base_mu < min_mu:
                        continue

                    adj_mu = max(0.1, base_mu * mult)
                    sigma = st["std"]

                    real_prop = game_odds_bucket.get(p_norm, {}).get(market)
                    if real_prop:
                        final_line = float(real_prop["line"])
                        over_odds = float(real_prop.get("over_odds") or 1.91)
                        under_odds = float(real_prop.get("under_odds") or 1.91)
                        odds_source = real_prop.get("source", "Parlay API")
                    else:
                        if dist_type == "poisson":
                            final_line = 0.5
                            p_ov_base = _poisson_over_prob(base_mu, final_line)
                            over_odds = self._estimate_prob_odds(p_ov_base)
                            under_odds = 0.0
                            odds_source = "Poisson (Estimado)"
                        else:
                            # Línea neutral real alrededor del promedio del jugador
                            final_line = _to_half_line(base_mu)
                            p_ov_base = _normal_over_prob(base_mu, sigma, final_line)
                            over_odds = self._estimate_prob_odds(p_ov_base)
                            under_odds = self._estimate_prob_odds(1.0 - p_ov_base)
                            odds_source = "Normal (Estimado)"

                    # Evaluar OVER y UNDER (excepto Anytime TD que es solo Over)
                    sides_to_eval = [("Over", _poisson_over_prob(adj_mu, final_line), over_odds)] if dist_type == "poisson" else [
                        ("Over", _normal_over_prob(adj_mu, sigma, final_line), over_odds),
                        ("Under", 1.0 - _normal_over_prob(adj_mu, sigma, final_line), under_odds),
                    ]

                    for side_name, prob_val, est_odds in sides_to_eval:
                        if not est_odds or est_odds < 1.25:
                            continue
                        prob_pct = round(prob_val * 100.0, 2)
                        if side_name == "Over":
                            hit_rate = round((sum(1 for v in st["vals"] if v > final_line) / max(len(st["vals"]), 1)) * 100.0, 1)
                        else:
                            hit_rate = round((sum(1 for v in st["vals"] if v < final_line) / max(len(st["vals"]), 1)) * 100.0, 1)
                        fair_odds = round(1.0 / max(prob_val, 0.01), 2)
                        ev_pct = round(((prob_val * est_odds) - 1.0) * 100.0, 2)

                        prop_obj = {
                            "game_id": str(game["game_id"]),
                            "date_str": week_str,
                            "matchup": f"{a_abbr} @ {h_abbr}",
                            "kickoff": game["kickoff"],
                            "player_id": pl["player_id"],
                            "player": pl["player"],
                            "headshot": pl["headshot"],
                            "team": team_abbr,
                            "team_name": team_name,
                            "team_logo": team_logo,
                            "opp": opp_abbr,
                            "pos": pos,
                            "market": market,
                            "side": side_name.upper(),
                            "line": final_line,
                            "label": label_tpl.format(side=side_name, line=final_line),
                            "proj": round(adj_mu, 2),
                            "season_avg": round(st["season"], 2),
                            "l10_avg": round(st["l8"], 2),
                            "l10_hit_rate": hit_rate,
                            "prob": prob_pct,
                            "fair_odds": fair_odds,
                            "odds": est_odds,
                            "odds_source": odds_source,
                            "motivation_tag": mot["tag"],
                            "ev_pct": ev_pct,
                            "status": game["status"],
                            "audit_status": "PENDING",
                        }
                        prop_obj.update(_build_lock_meta(prop_obj, now_utc, tz_mx))
                        out_props.append(prop_obj)

        return out_props

    def _pick_diversified_top3(self, cands: list) -> list:
        sort_key = lambda x: (x["prob"] * 0.55 + x.get("ev_pct", 0) * 2.0 + x["l10_hit_rate"] * 0.15)
        elite = sorted(
            [p for p in cands if p["prob"] >= 58.0 and p["odds"] >= 1.45 and p.get("ev_pct", -99.0) >= 2.0],
            key=sort_key,
            reverse=True,
        )
        fallback = sorted(
            [p for p in cands if p["prob"] >= 54.0 and p["odds"] >= 1.43],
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
        games_all = self.nfl.upcoming_predictions or []
        props_odds_map = self.odds_provider.get_player_props_map("nfl", has_upcoming_games=len(games_all) > 0)

        all_cands, by_game, cands_by_week = [], {}, {}
        for g in games_all:
            gid = str(g["game_id"])
            w_str = f"W{g.get('week', '')}"
            g_props = self._eval_game_props(g, now_utc, tz_mx, props_odds_map=props_odds_map)
            all_cands.extend(g_props)
            cands_by_week.setdefault(w_str, []).extend(g_props)

            h_abbr, a_abbr = g["home_team"], g["away_team"]

            def pick_team_top3(team_code):
                pool = [p for p in g_props if p["team"] == team_code and p["prob"] >= 54.0 and p["odds"] >= 1.43]
                if not pool:
                    pool = [p for p in g_props if p["team"] == team_code]
                pool.sort(key=lambda x: (x["prob"] * 0.65 + max(x.get("ev_pct", 0), 0) * 1.8), reverse=True)
                # Evitar repetir el mismo jugador + mercado en Over y Under
                selected, seen_mk = [], set()
                for p in pool:
                    mk = (p["player_id"], p["market"])
                    if mk in seen_mk:
                        continue
                    seen_mk.add(mk)
                    selected.append(p)
                    if len(selected) == 3:
                        break
                return selected

            by_game[gid] = {
                "home_team": h_abbr,
                "away_team": a_abbr,
                "date_str": w_str,
                "home_props": pick_team_top3(h_abbr),
                "away_props": pick_team_top3(a_abbr),
            }

        self.by_game = by_game
        self.all_candidates = sorted(all_cands, key=lambda x: (x["prob"], x.get("ev_pct", 0)), reverse=True)

        top3_by_date = {}
        for w_str, w_cands in cands_by_week.items():
            final_top3 = self._pick_diversified_top3(w_cands)
            top3_by_date[w_str] = final_top3
            if final_top3:
                self.vault.save_period_snapshot("nfl_props", w_str, {"date_key": w_str, "label": w_str, "top3": final_top3})

        self.top3_by_date = top3_by_date
        self.daily_top3 = next(iter(top3_by_date.values()), [])
        self._recompute_record()
        print(f"[NFL PROPS] Completado (titulares reales + Over/Under): {len(self.all_candidates)} candidatos en {len(self.by_game)} juegos.")

    def _recompute_record(self):
        saved = self.vault.get_all_periods("nfl_props") or {}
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
