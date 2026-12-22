import os
import json
import time
import requests
from datetime import datetime, timezone, timedelta

ODDS_CACHE_FILE = "odds_cache.json"
PROPS_CACHE_FILE = "props_odds_cache.json"
CACHE_TTL_SECONDS = 10800        # 3 horas para ML/Spread/Totales
PROPS_CACHE_TTL_SECONDS = 14400  # 4 horas para Player Props (Parlay API)

SPORT_KEYS = {
    "nba": "basketball_nba",
    "nhl": "icehockey_nhl",
    "nfl": "americanfootball_nfl",
    "mlb": "baseball_mlb",
}

PROPS_MARKETS_BY_SPORT = {
    "nhl": "player_shots_on_goal,player_points,player_goals",
    "nfl": "player_anytime_td,player_pass_yds,player_rush_yds,player_reception_yds",
    "nba": "player_points,player_rebounds,player_assists,player_points_rebounds_assists",
    "mlb": "player_hits,player_home_runs,pitcher_strikeouts",
}

ESPN_CORE_PATHS = {
    "nba": "basketball/leagues/nba",
    "nhl": "hockey/leagues/nhl",
    "nfl": "football/leagues/nfl",
    "mlb": "baseball/leagues/mlb",
}

ACTION_NET_LEAGUES = {
    "nba": "nba",
    "nhl": "nhl",
    "nfl": "nfl",
    "mlb": "mlb",
}

ABBR_NORMALIZE = {
    "LA": "LAK", "NJ": "NJD", "SJ": "SJS", "TB": "TBL", "UTAH": "UTA", "ARI": "UTA",
    "WSH": "WAS", "JAC": "JAX",
}

TEAM_NAME_TO_ABBR = {
    # NBA
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA", "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN", "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
    "Los Angeles Clippers": "LAC", "LA Clippers": "LAC", "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM", "Miami Heat": "MIA", "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN", "New Orleans Pelicans": "NOP", "New York Knicks": "NYK",
    "Oklahoma City Thunder": "OKC", "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX", "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SAS", "Toronto Raptors": "TOR", "Utah Jazz": "UTA",
    "Washington Wizards": "WAS",
    # NHL
    "Anaheim Ducks": "ANA", "Boston Bruins": "BOS", "Buffalo Sabres": "BUF",
    "Calgary Flames": "CGY", "Carolina Hurricanes": "CAR", "Chicago Blackhawks": "CHI",
    "Colorado Avalanche": "COL", "Columbus Blue Jackets": "CBJ", "Dallas Stars": "DAL",
    "Detroit Red Wings": "DET", "Edmonton Oilers": "EDM", "Florida Panthers": "FLA",
    "Los Angeles Kings": "LAK", "Minnesota Wild": "MIN", "Montréal Canadiens": "MTL",
    "Montreal Canadiens": "MTL", "Nashville Predators": "NSH", "New Jersey Devils": "NJD",
    "New York Islanders": "NYI", "New York Rangers": "NYR", "Ottawa Senators": "OTT",
    "Philadelphia Flyers": "PHI", "Pittsburgh Penguins": "PIT", "San Jose Sharks": "SJS",
    "Seattle Kraken": "SEA", "St. Louis Blues": "STL", "St Louis Blues": "STL",
    "Tampa Bay Lightning": "TBL", "Toronto Maple Leafs": "TOR", "Utah Hockey Club": "UTA",
    "Utah Mammoth": "UTA", "Vancouver Canucks": "VAN", "Vegas Golden Knights": "VGK",
    "Washington Capitals": "WSH", "Winnipeg Jets": "WPG",
    # NFL
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL",
    "Buffalo Bills": "BUF", "Carolina Panthers": "CAR", "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL",
    "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX",
    "Kansas City Chiefs": "KC", "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC",
    "Los Angeles Rams": "LAR", "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN",
    "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT",
    "San Francisco 49ers": "SF", "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN", "Washington Commanders": "WAS",
}


def _norm_code(abbr: str, sport: str = "") -> str:
    code = str(abbr or "").strip().upper()
    if sport == "nhl" and code == "WAS":
        return "WSH"
    if sport == "nfl" and code == "LA":
        return "LAR"
    if sport == "nba" and code == "WSH":
        return "WAS"
    return ABBR_NORMALIZE.get(code, code)


def _norm_player_name(name: str) -> str:
    return " ".join(str(name or "").strip().lower().replace(".", "").split())


def american_to_decimal(odds_val) -> float | None:
    if odds_val is None:
        return None
    try:
        val = float(str(odds_val).replace("+", "").strip())
        if val == 0:
            return None
        if 1.01 <= val <= 40.0 and not str(odds_val).strip().startswith(("+", "-")):
            return round(val, 2)
        return round(1.0 + (100.0 / abs(val)), 2) if val < 0 else round(1.0 + (val / 100.0), 2)
    except Exception:
        return None


def estimate_ml_from_spread(spread_home: float | None, sport: str) -> tuple[float | None, float | None]:
    if spread_home is None:
        return None, None
    sp = float(spread_home)
    if sport == "nhl":
        return (1.62, 2.35) if sp < 0 else (2.35, 1.62)
    step = 0.031 if sport == "nfl" else 0.030
    imp_h = min(0.90, max(0.10, 0.50 - sp * step))
    imp_a = 1.0 - imp_h
    dec_h = round(max(1.10, (1.0 / imp_h) * 0.96), 2)
    dec_a = round(max(1.10, (1.0 / imp_a) * 0.96), 2)
    return dec_h, dec_a


class OddsProvider:
    def __init__(self):
        self.sb_url = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
        self.sb_key = os.environ.get("SUPABASE_KEY", "").strip()
        self.use_supabase = bool(self.sb_url and self.sb_key)
        self.cache = self._load_cache()
        self.cache.setdefault("key_credits", {})
        self.cache.setdefault("active_key_idx", 0)
        self.props_cache = self._load_props_cache()
        self.props_cache.setdefault("active_key_idx", 0)
        self.props_cache.setdefault("exhausted_keys", {})

    def _sb_headers(self, prefer: str = None) -> dict:
        h = {
            "apikey": self.sb_key,
            "Authorization": f"Bearer {self.sb_key}",
            "Content-Type": "application/json",
        }
        if prefer:
            h["Prefer"] = prefer
        return h

    def _load_cache(self) -> dict:
        if self.use_supabase:
            try:
                r = requests.get(
                    f"{self.sb_url}/rest/v1/vault_periods?sport=eq.system&period_key=eq.odds_cache&select=data",
                    headers=self._sb_headers(),
                    timeout=8,
                )
                if r.status_code == 200:
                    rows = r.json()
                    if rows and isinstance(rows[0].get("data"), dict):
                        return rows[0]["data"]
            except Exception as e:
                print(f"[WARN] OddsProvider no pudo leer caché de Supabase: {e}")

        if os.path.exists(ODDS_CACHE_FILE):
            try:
                with open(ODDS_CACHE_FILE, "r") as f:
                    return json.load(f)
            except Exception:
                pass

        return {
            "sports": {},
            "credits_remaining": 1500,
            "key_credits": {},
            "active_key_idx": 0,
            "paused_month": None,
        }

    def _save_cache(self):
        try:
            with open(ODDS_CACHE_FILE, "w") as f:
                json.dump(self.cache, f, indent=2)
        except Exception as e:
            print(f"[WARN] No se pudo guardar odds_cache.json: {e}")

        if self.use_supabase:
            try:
                requests.post(
                    f"{self.sb_url}/rest/v1/vault_periods?on_conflict=sport,period_key",
                    headers=self._sb_headers(prefer="resolution=merge-duplicates"),
                    json=[{"sport": "system", "period_key": "odds_cache", "data": self.cache}],
                    timeout=8,
                )
            except Exception as e:
                print(f"[WARN] OddsProvider no pudo guardar caché en Supabase: {e}")

    def _load_props_cache(self) -> dict:
        if self.use_supabase:
            try:
                r = requests.get(
                    f"{self.sb_url}/rest/v1/vault_periods?sport=eq.system&period_key=eq.props_odds_cache&select=data",
                    headers=self._sb_headers(),
                    timeout=8,
                )
                if r.status_code == 200:
                    rows = r.json()
                    if rows and isinstance(rows[0].get("data"), dict):
                        return rows[0]["data"]
            except Exception as e:
                print(f"[WARN] OddsProvider no pudo leer props_odds_cache de Supabase: {e}")

        if os.path.exists(PROPS_CACHE_FILE):
            try:
                with open(PROPS_CACHE_FILE, "r") as f:
                    return json.load(f)
            except Exception:
                pass

        return {
            "sports": {},
            "active_key_idx": 0,
            "exhausted_keys": {},
            "paused_month": None,
        }

    def _save_props_cache(self):
        try:
            with open(PROPS_CACHE_FILE, "w") as f:
                json.dump(self.props_cache, f, indent=2)
        except Exception as e:
            print(f"[WARN] No se pudo guardar props_odds_cache.json: {e}")

        if self.use_supabase:
            try:
                requests.post(
                    f"{self.sb_url}/rest/v1/vault_periods?on_conflict=sport,period_key",
                    headers=self._sb_headers(prefer="resolution=merge-duplicates"),
                    json=[{"sport": "system", "period_key": "props_odds_cache", "data": self.props_cache}],
                    timeout=8,
                )
            except Exception as e:
                print(f"[WARN] OddsProvider no pudo guardar props_odds_cache en Supabase: {e}")

    def _get_api_keys(self) -> list[str]:
        keys = []
        env_vars = [
            "ODDS_API_KEY",
            "ODDS_API_KEY_2",
            "ODDS_API_KEY_3",
            "THE_ODDS_API_KEY",
            "THE_ODDS_API_KEY_2",
            "THE_ODDS_API_KEY_3",
        ]
        for var_name in env_vars:
            val = os.environ.get(var_name, "").strip()
            if val and val not in keys:
                keys.append(val)
        return keys

    def _get_parlay_api_keys(self) -> list[str]:
        keys = []
        for var_name in ["PARLAY_API_KEY", "PARLAY_API_KEYS", "PARLAY_API_KEY_2"]:
            raw = os.environ.get(var_name, "").strip()
            if not raw:
                continue
            for part in raw.split(","):
                k = part.strip()
                if k and k not in keys:
                    keys.append(k)
        return keys

    def _should_query_odds_api(self, sport: str, now_mx: datetime) -> bool:
        if not (10 <= now_mx.hour <= 21):
            return False
        if sport == "nfl" and now_mx.weekday() in (1, 2):
            return False
        return True

    def get_player_props_map(self, sport: str, has_upcoming_games: bool = True, force_refresh: bool = False) -> dict:
        """
        Consulta Parlay API para player props de toda la liga (NHL, NFL, NBA, MLB)
        con caché persistente de 4 horas y rotación automática de llaves.
        Estructura devuelta:
          {
            "away_home": {
              "player_name_norm": {
                "SOG": {"line": 2.5, "over_odds": 1.87, "source": "DraftKings"},
                "PTS": {"line": 0.5, "over_odds": 1.72, "source": "DraftKings"},
                "PRA": {"line": 32.5, "over_odds": 1.91, "source": "DraftKings"},
              }
            }
          }
        """
        sport = sport.lower()
        sport_key = SPORT_KEYS.get(sport)
        markets = PROPS_MARKETS_BY_SPORT.get(sport)
        if not sport_key or not markets:
            return {}

        now_ts = time.time()
        now_mx = datetime.now(timezone(timedelta(hours=-6)))
        curr_month = now_mx.strftime("%Y-%m")

        if self.props_cache.get("paused_month") and self.props_cache["paused_month"] != curr_month:
            self.props_cache["paused_month"] = None
            self.props_cache["exhausted_keys"] = {}
            self.props_cache["active_key_idx"] = 0

        entry = self.props_cache.get("sports", {}).get(sport, {})
        cached_data = entry.get("data", {})
        last_fetch = entry.get("fetched_at", 0)

        if not force_refresh and cached_data and (now_ts - last_fetch) < PROPS_CACHE_TTL_SECONDS:
            return cached_data

        if not has_upcoming_games:
            return cached_data

        api_keys = self._get_parlay_api_keys()
        if not api_keys or self.props_cache.get("paused_month") == curr_month:
            return cached_data

        total_keys = len(api_keys)
        start_idx = int(self.props_cache.get("active_key_idx", 0)) % total_keys
        all_exhausted = True
        parsed_map = {}

        for offset in range(total_keys):
            idx = (start_idx + offset) % total_keys
            api_key = api_keys[idx]
            key_tag = f"parlay_{idx + 1}"

            if self.props_cache.get("exhausted_keys", {}).get(key_tag) == curr_month:
                continue

            all_exhausted = False
            try:
                url = f"https://parlay-api.com/v1/sports/{sport_key}/props"
                headers = {"X-API-Key": api_key, "Accept": "application/json"}
                params = {
                    "markets": markets,
                    "bookmakers": "draftkings,fanduel,betmgm",
                    "oddsFormat": "decimal",
                }
                resp = requests.get(url, headers=headers, params=params, timeout=12)

                if resp.status_code in (401, 402, 429):
                    self.props_cache.setdefault("exhausted_keys", {})[key_tag] = curr_month
                    print(f"[ParlayAPI] Llave #{idx + 1} agotada/límite ({resp.status_code}). Rotando...")
                    continue

                if resp.status_code == 200:
                    parsed_map = self._parse_parlay_props_response(resp.json(), sport)
                    self.props_cache["active_key_idx"] = idx
                    print(f"[ParlayAPI] Props {sport.upper()} OK con Llave #{idx + 1} ({len(parsed_map)} juegos).")
                    break
                else:
                    print(f"[WARN] ParlayAPI HTTP {resp.status_code} ({sport}): {resp.text[:160]}")
            except Exception as e:
                print(f"[WARN] Error conectando ParlayAPI Llave #{idx + 1} ({sport}): {e}")

        if all_exhausted:
            self.props_cache["paused_month"] = curr_month

        if parsed_map:
            self.props_cache.setdefault("sports", {})[sport] = {
                "fetched_at": now_ts,
                "data": parsed_map,
            }
            self._save_props_cache()
            return parsed_map

        return cached_data

    def _parse_parlay_props_response(self, payload, sport: str) -> dict:
        market_code_map = {
            "player_shots_on_goal": "SOG",
            "player_points": "PTS",
            "player_goals": "G",
            "player_anytime_td": "TD",
            "player_pass_yds": "PASS_YDS",
            "player_rush_yds": "RUSH_YDS",
            "player_reception_yds": "REC_YDS",
            "player_rebounds": "REB",
            "player_assists": "AST",
            "player_points_rebounds_assists": "PRA",
            "player_hits": "HITS",
            "player_home_runs": "HR",
            "pitcher_strikeouts": "K",
        }
        events = payload if isinstance(payload, list) else (payload.get("data") or payload.get("events") or [])
        out = {}

        for ev in events:
            h_abbr = _norm_code(TEAM_NAME_TO_ABBR.get(ev.get("home_team", ""), ev.get("home_team", "")), sport)
            a_abbr = _norm_code(TEAM_NAME_TO_ABBR.get(ev.get("away_team", ""), ev.get("away_team", "")), sport)
            if not h_abbr or not a_abbr:
                continue
            g_key = f"{a_abbr}_{h_abbr}"
            game_bucket = out.setdefault(g_key, {})

            for b in ev.get("bookmakers", []):
                b_title = b.get("title") or b.get("key") or "Casino"
                for m in b.get("markets", []):
                    m_short = market_code_map.get(m.get("key", ""))
                    if not m_short:
                        continue
                    for o in m.get("outcomes", []):
                        o_name = str(o.get("name", "")).strip().lower()
                        if o_name not in ("over", "yes", "sí", "si"):
                            continue
                        p_name = _norm_player_name(o.get("description") or o.get("player") or "")
                        if not p_name:
                            continue
                        line = o.get("point")
                        price = american_to_decimal(o.get("price"))
                        if price is None:
                            continue
                        p_bucket = game_bucket.setdefault(p_name, {})
                        if m_short not in p_bucket:
                            p_bucket[m_short] = {
                                "line": float(line) if line is not None else 0.5,
                                "over_odds": price,
                                "source": b_title,
                            }
        return out

    def get_sport_odds_map(self, sport: str, has_upcoming_games: bool = True) -> dict:
        sport = sport.lower()
        sport_key = SPORT_KEYS.get(sport)
        if not sport_key:
            return {}

        now_ts = time.time()
        now_mx = datetime.now(timezone(timedelta(hours=-6)))
        curr_month = now_mx.strftime("%Y-%m")

        if self.cache.get("paused_month") and self.cache["paused_month"] != curr_month:
            self.cache["paused_month"] = None
            self.cache["key_credits"] = {}
            self.cache["active_key_idx"] = 0
            self.cache["credits_remaining"] = 1500

        sport_entry = self.cache.get("sports", {}).get(sport, {})
        cached_data = sport_entry.get("data", {})
        last_fetch = sport_entry.get("fetched_at", 0)

        if cached_data and (now_ts - last_fetch) < CACHE_TTL_SECONDS:
            return cached_data

        if not has_upcoming_games:
            return cached_data

        merged_map = {}

        # NIVEL 1: The Odds API
        api_keys = self._get_api_keys()
        if (
            api_keys
            and self.cache.get("paused_month") != curr_month
            and self._should_query_odds_api(sport, now_mx)
        ):
            total_keys = len(api_keys)
            start_idx = int(self.cache.get("active_key_idx", 0)) % total_keys
            all_keys_exhausted = True

            for offset in range(total_keys):
                idx = (start_idx + offset) % total_keys
                api_key = api_keys[idx]
                key_tag = f"key_{idx + 1}"

                known_rem = self.cache.get("key_credits", {}).get(key_tag)
                if known_rem is not None and known_rem <= 3:
                    continue

                all_keys_exhausted = False
                try:
                    url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds/"
                    params = {
                        "apiKey": api_key,
                        "regions": "us",
                        "markets": "h2h,spreads,totals",
                        "oddsFormat": "decimal",
                        "bookmakers": "betrivers,draftkings,fanduel,betmgm,bovada,betonlineag,hardrockbet",
                    }
                    resp = requests.get(url, params=params, timeout=10)

                    rem = resp.headers.get("x-requests-remaining")
                    if rem is not None:
                        rem_int = int(float(rem))
                        self.cache.setdefault("key_credits", {})[key_tag] = rem_int
                        total_rem = sum(
                            self.cache["key_credits"].get(f"key_{i + 1}", 500)
                            for i in range(total_keys)
                        )
                        self.cache["credits_remaining"] = total_rem

                        if rem_int <= 3:
                            print(f"[OddsProvider] Llave #{idx + 1} con {rem_int} créditos; rotando a la siguiente...")
                            if total_keys > 1 and offset < total_keys - 1:
                                continue

                    if resp.status_code in (401, 402, 429):
                        self.cache.setdefault("key_credits", {})[key_tag] = 0
                        print(f"[OddsProvider] Llave #{idx + 1} agotada/inválida ({resp.status_code}). Rotando...")
                        continue

                    if resp.status_code == 200:
                        merged_map = self._parse_odds_response(resp.json(), sport)
                        self.cache["active_key_idx"] = idx
                        print(
                            f"[OddsProvider] {sport.upper()} OK con Llave #{idx + 1} "
                            f"(restantes llave: {self.cache['key_credits'].get(key_tag)}, total: {self.cache['credits_remaining']})"
                        )
                        break

                except Exception as e:
                    print(f"[WARN] Error conectando The Odds API Llave #{idx + 1} ({sport}): {e}")

            if all_keys_exhausted:
                self.cache["paused_month"] = curr_month
                self.cache["credits_remaining"] = 0

        # NIVEL 2: Action Network API pública
        try:
            an_map = self._fetch_action_network_odds(sport)
            for k, v in an_map.items():
                if k not in merged_map:
                    merged_map[k] = v
                else:
                    for field in ["ml_home_odds", "ml_away_odds", "spread_line", "spread_home_odds", "spread_away_odds", "total_line", "over_odds", "under_odds"]:
                        if merged_map[k].get(field) is None and v.get(field) is not None:
                            merged_map[k][field] = v[field]
        except Exception as e:
            print(f"[WARN] Error Action Network ({sport}): {e}")

        if merged_map:
            self.cache.setdefault("sports", {})[sport] = {
                "fetched_at": now_ts,
                "data": merged_map,
            }
            self._save_cache()
            return merged_map

        return cached_data

    def _fetch_action_network_odds(self, sport: str) -> dict:
        league = ACTION_NET_LEAGUES.get(sport)
        if not league:
            return {}

        now_mx = datetime.now(timezone(timedelta(hours=-6)))
        days_ahead = 6 if sport == "nfl" else 2
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        out = {}

        for d_off in range(0, days_ahead + 1):
            d_str = (now_mx + timedelta(days=d_off)).strftime("%Y%m%d")
            url = f"https://api.actionnetwork.com/web/v1/scoreboard/{league}?date={d_str}"
            r = requests.get(url, headers=headers, timeout=8)
            if r.status_code != 200:
                continue

            for g in r.json().get("games", []):
                teams = g.get("teams", [])
                home_id = g.get("home_team_id")
                away_id = g.get("away_team_id")
                h_obj = next((t for t in teams if t.get("id") == home_id), None)
                a_obj = next((t for t in teams if t.get("id") == away_id), None)
                if not h_obj or not a_obj:
                    continue

                h_abbr = _norm_code(h_obj.get("abbr", ""), sport)
                a_abbr = _norm_code(a_obj.get("abbr", ""), sport)
                if not h_abbr or not a_abbr:
                    continue

                odds_list = g.get("odds", [])
                if not odds_list:
                    continue

                o = next((x for x in odds_list if x.get("ml_home") is not None or x.get("spread_home") is not None), odds_list[0])
                sp_line = float(o["spread_home"]) if o.get("spread_home") is not None else None
                tot_line = float(o["total"]) if o.get("total") is not None else None

                ml_h = american_to_decimal(o.get("ml_home"))
                ml_a = american_to_decimal(o.get("ml_away"))
                if ml_h is None or ml_a is None:
                    est_h, est_a = estimate_ml_from_spread(sp_line, sport)
                    ml_h = ml_h or est_h
                    ml_a = ml_a or est_a

                sp_h_o = american_to_decimal(o.get("spread_home_line")) or (1.91 if sp_line is not None and sport != "nhl" else None)
                sp_a_o = american_to_decimal(o.get("spread_away_line")) or (1.91 if sp_line is not None and sport != "nhl" else None)
                ov_o = american_to_decimal(o.get("over")) or (1.91 if tot_line is not None else None)
                un_o = american_to_decimal(o.get("under")) or (1.91 if tot_line is not None else None)

                rec = {
                    "source": "Action Network (Mercado)",
                    "ml_home_odds": ml_h,
                    "ml_away_odds": ml_a,
                    "spread_line": sp_line,
                    "spread_home_odds": sp_h_o,
                    "spread_away_odds": sp_a_o,
                    "total_line": tot_line,
                    "over_odds": ov_o,
                    "under_odds": un_o,
                }
                if any(rec[k] is not None for k in ["ml_home_odds", "spread_line", "total_line"]):
                    out[f"{a_abbr}_{h_abbr}"] = rec

        return out

    def _parse_odds_response(self, events: list, sport: str = "") -> dict:
        priority = ["betrivers", "draftkings", "fanduel", "betmgm", "bovada", "betonlineag", "hardrockbet"]
        out = {}

        for ev in events:
            h_abbr = _norm_code(TEAM_NAME_TO_ABBR.get(ev.get("home_team", ""), ""), sport)
            a_abbr = _norm_code(TEAM_NAME_TO_ABBR.get(ev.get("away_team", ""), ""), sport)
            if not h_abbr or not a_abbr:
                continue

            books = sorted(
                ev.get("bookmakers", []),
                key=lambda b: priority.index(b["key"]) if b["key"] in priority else 99,
            )
            if not books:
                continue

            rec = {
                "source": books[0]["title"],
                "ml_home_odds": None,
                "ml_away_odds": None,
                "spread_line": None,
                "spread_home_odds": None,
                "spread_away_odds": None,
                "total_line": None,
                "over_odds": None,
                "under_odds": None,
            }

            home_full = ev.get("home_team")
            away_full = ev.get("away_team")

            for b in books:
                for m in b.get("markets", []):
                    mkey = m.get("key")
                    outcomes = m.get("outcomes", [])

                    if mkey == "h2h" and rec["ml_home_odds"] is None:
                        for o in outcomes:
                            if o.get("name") == home_full:
                                rec["ml_home_odds"] = round(float(o["price"]), 2)
                            elif o.get("name") == away_full:
                                rec["ml_away_odds"] = round(float(o["price"]), 2)

                    elif mkey == "spreads" and rec["spread_line"] is None:
                        for o in outcomes:
                            if o.get("name") == home_full:
                                rec["spread_line"] = float(o["point"])
                                rec["spread_home_odds"] = round(float(o["price"]), 2)
                            elif o.get("name") == away_full:
                                rec["spread_away_odds"] = round(float(o["price"]), 2)

                    elif mkey == "totals" and rec["total_line"] is None:
                        for o in outcomes:
                            if o.get("name") == "Over":
                                rec["total_line"] = float(o["point"])
                                rec["over_odds"] = round(float(o["price"]), 2)
                            elif o.get("name") == "Under":
                                rec["under_odds"] = round(float(o["price"]), 2)

            out[f"{a_abbr}_{h_abbr}"] = rec

        return out

    @staticmethod
    def extract_espn_fallback(comp: dict, sport: str = "") -> dict:
        odds = comp.get("odds", [{}])[0] if comp.get("odds") else {}
        h_ml = odds.get("homeTeamOdds", {}).get("moneyLine")
        a_ml = odds.get("awayTeamOdds", {}).get("moneyLine")
        h_sp_o = odds.get("homeTeamOdds", {}).get("spreadOdds")
        a_sp_o = odds.get("awayTeamOdds", {}).get("spreadOdds")
        over_o = odds.get("overOdds")
        under_o = odds.get("underOdds")
        spread_val = odds.get("spread")
        total_val = odds.get("overUnder")
        provider_name = odds.get("provider", {}).get("name", "ESPN / Línea Base")

        event_id = str(comp.get("id", ""))
        core_path = ESPN_CORE_PATHS.get(sport.lower())
        if event_id and core_path and (h_ml is None or h_sp_o is None or over_o is None):
            try:
                core_url = f"https://sports.core.api.espn.com/v2/sports/{core_path}/events/{event_id}/competitions/{event_id}/odds"
                rc = requests.get(core_url, timeout=5)
                if rc.status_code == 200:
                    items = rc.json().get("items", [])
                    if items:
                        c0 = items[0]
                        provider_name = c0.get("provider", {}).get("name", provider_name)
                        spread_val = c0.get("spread", spread_val)
                        total_val = c0.get("overUnder", total_val)
                        over_o = c0.get("overOdds", over_o)
                        under_o = c0.get("underOdds", under_o)
                        h_ml = c0.get("homeTeamOdds", {}).get("moneyLine", h_ml)
                        a_ml = c0.get("awayTeamOdds", {}).get("moneyLine", a_ml)
                        h_sp_o = c0.get("homeTeamOdds", {}).get("spreadOdds", h_sp_o)
                        a_sp_o = c0.get("awayTeamOdds", {}).get("spreadOdds", a_sp_o)
            except Exception:
                pass

        dec_ml_h = american_to_decimal(h_ml)
        dec_ml_a = american_to_decimal(a_ml)
        if (dec_ml_h is None or dec_ml_a is None) and spread_val is not None:
            est_h, est_a = estimate_ml_from_spread(spread_val, sport.lower())
            dec_ml_h = dec_ml_h or est_h
            dec_ml_a = dec_ml_a or est_a

        is_nhl = sport.lower() == "nhl"
        dec_sp_h = american_to_decimal(h_sp_o) or (1.91 if (spread_val is not None and not is_nhl) else None)
        dec_sp_a = american_to_decimal(a_sp_o) or (1.91 if (spread_val is not None and not is_nhl) else None)
        dec_over = american_to_decimal(over_o) or (1.91 if total_val is not None else None)
        dec_under = american_to_decimal(under_o) or (1.91 if total_val is not None else None)

        return {
            "source": provider_name,
            "ml_home_odds": dec_ml_h,
            "ml_away_odds": dec_ml_a,
            "spread_line": spread_val,
            "spread_home_odds": dec_sp_h,
            "spread_away_odds": dec_sp_a,
            "total_line": total_val,
            "over_odds": dec_over,
            "under_odds": dec_under,
        }
