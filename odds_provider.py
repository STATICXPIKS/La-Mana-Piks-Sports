import os
import json
import time
import requests
from datetime import datetime, timezone, timedelta

ODDS_CACHE_FILE = "odds_cache.json"
CACHE_TTL_SECONDS = 3600  # 60 minutos exactos

SPORT_KEYS = {
    "nba": "basketball_nba",
    "nhl": "icehockey_nhl",
    "nfl": "americanfootball_nfl",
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


def american_to_decimal(odds_val) -> float | None:
    if odds_val is None:
        return None
    try:
        val = float(str(odds_val).replace("+", "").strip())
        if val == 0:
            return None
        if 1.01 <= val <= 40.0 and not str(odds_val).strip().startswith(("+", "-")):
            return round(val, 3)
        return round(1.0 + (100.0 / abs(val)), 3) if val < 0 else round(1.0 + (val / 100.0), 3)
    except Exception:
        return None


class OddsProvider:
    def __init__(self):
        self.cache = self._load_cache()

    def _load_cache(self) -> dict:
        if os.path.exists(ODDS_CACHE_FILE):
            try:
                with open(ODDS_CACHE_FILE, "r") as f:
                    return json.load(f)
            except Exception:
                pass
        return {"sports": {}, "credits_remaining": 500, "paused_month": None}

    def _save_cache(self):
        try:
            with open(ODDS_CACHE_FILE, "w") as f:
                json.dump(self.cache, f, indent=2)
        except Exception as e:
            print(f"[WARN] No se pudo guardar odds_cache.json: {e}")

    def _is_active_window_cdmx(self) -> bool:
        now_mx = datetime.now(timezone(timedelta(hours=-6)))
        return 10 <= now_mx.hour <= 21  # 10:00 AM a 9:59 PM CDMX

    def get_sport_odds_map(self, sport: str, has_upcoming_games: bool = True) -> dict:
        """
        Devuelve diccionario indexado por 'AWAY_HOME' con líneas y momios decimales.
        Usa caché de 60 min -> The Odds API -> Respaldo vacío (para que cada motor use ESPN).
        """
        sport = sport.lower()
        sport_key = SPORT_KEYS.get(sport)
        if not sport_key:
            return {}

        now_ts = time.time()
        now_mx = datetime.now(timezone(timedelta(hours=-6)))
        curr_month = now_mx.strftime("%Y-%m")

        # Reactivar automáticamente si ya cambió de mes
        if self.cache.get("paused_month") and self.cache["paused_month"] != curr_month:
            self.cache["paused_month"] = None
            self.cache["credits_remaining"] = 500

        sport_entry = self.cache.get("sports", {}).get(sport, {})
        cached_data = sport_entry.get("data", {})
        last_fetch = sport_entry.get("fetched_at", 0)

        # NIVEL 1: Caché vigente (< 60 minutos) -> 0 créditos
        if cached_data and (now_ts - last_fetch) < CACHE_TTL_SECONDS:
            return cached_data

        # Si no hay juegos hoy/mañana o estamos fuera de ventana horaria, reutiliza caché sin gastar
        if not has_upcoming_games or not self._is_active_window_cdmx():
            return cached_data

        api_key = os.environ.get("ODDS_API_KEY", "").strip()
        if not api_key or self.cache.get("paused_month") == curr_month:
            return cached_data

        # NIVEL 2: Consulta controlada a The Odds API
        try:
            url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds/"
            params = {
                "apiKey": api_key,
                "regions": "us,eu",
                "markets": "h2h,spreads,totals",
                "oddsFormat": "decimal",
                "bookmakers": "betrivers,unibet,pinnacle,draftkings,fanduel",
            }
            resp = requests.get(url, params=params, timeout=10)

            rem = resp.headers.get("x-requests-remaining")
            if rem is not None:
                rem_int = int(float(rem))
                self.cache["credits_remaining"] = rem_int
                if rem_int <= 20:
                    self.cache["paused_month"] = curr_month
                    print(f"[ODDS-API] Créditos bajos ({rem_int}). Pausando hasta próximo mes; usando respaldo ESPN.")

            if resp.status_code != 200:
                print(f"[WARN] The Odds API status {resp.status_code}; usando respaldo.")
                self._save_cache()
                return cached_data

            parsed_map = self._parse_odds_response(resp.json())
            self.cache.setdefault("sports", {})[sport] = {
                "fetched_at": now_ts,
                "data": parsed_map,
            }
            self._save_cache()
            return parsed_map

        except Exception as e:
            print(f"[WARN] Error conectando The Odds API ({sport}): {e}")
            return cached_data

    def _parse_odds_response(self, events: list) -> dict:
        # Prioridad de casas: Kambi (betrivers/unibet) y Pinnacle primero
        priority = ["betrivers", "unibet", "pinnacle", "draftkings", "fanduel"]
        out = {}

        for ev in events:
            h_abbr = TEAM_NAME_TO_ABBR.get(ev.get("home_team", ""))
            a_abbr = TEAM_NAME_TO_ABBR.get(ev.get("away_team", ""))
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
                                rec["ml_home_odds"] = round(float(o["price"]), 3)
                            elif o.get("name") == away_full:
                                rec["ml_away_odds"] = round(float(o["price"]), 3)

                    elif mkey == "spreads" and rec["spread_line"] is None:
                        for o in outcomes:
                            if o.get("name") == home_full:
                                rec["spread_line"] = float(o["point"])
                                rec["spread_home_odds"] = round(float(o["price"]), 3)
                            elif o.get("name") == away_full:
                                rec["spread_away_odds"] = round(float(o["price"]), 3)

                    elif mkey == "totals" and rec["total_line"] is None:
                        for o in outcomes:
                            if o.get("name") == "Over":
                                rec["total_line"] = float(o["point"])
                                rec["over_odds"] = round(float(o["price"]), 3)
                            elif o.get("name") == "Under":
                                rec["under_odds"] = round(float(o["price"]), 3)

            out[f"{a_abbr}_{h_abbr}"] = rec

        return out

    @staticmethod
    def extract_espn_fallback(comp: dict) -> dict:
        """NIVEL 3: Respaldo gratuito automático desde ESPN Scoreboard (0 créditos)."""
        odds = comp.get("odds", [{}])[0] if comp.get("odds") else {}
        h_ml = odds.get("homeTeamOdds", {}).get("moneyLine")
        a_ml = odds.get("awayTeamOdds", {}).get("moneyLine")
        h_sp_o = odds.get("homeTeamOdds", {}).get("spreadOdds", -110)
        a_sp_o = odds.get("awayTeamOdds", {}).get("spreadOdds", -110)

        return {
            "source": "ESPN Bet (Respaldo)",
            "ml_home_odds": american_to_decimal(h_ml),
            "ml_away_odds": american_to_decimal(a_ml),
            "spread_line": odds.get("spread"),
            "spread_home_odds": american_to_decimal(h_sp_o) or 1.91,
            "spread_away_odds": american_to_decimal(a_sp_o) or 1.91,
            "total_line": odds.get("overUnder"),
            "over_odds": 1.91,
            "under_odds": 1.91,
        }
