import os
import time
import requests

SPORT_KEYS = {
    "nfl": "americanfootball_nfl",
    "nba": "basketball_nba",
    "nhl": "icehockey_nhl",
}

TEAM_NAME_TO_ABBR = {
    "nfl": {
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
    },
    "nba": {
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
    },
    "nhl": {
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
        "Vancouver Canucks": "VAN", "Vegas Golden Knights": "VGK", "Washington Capitals": "WSH",
        "Winnipeg Jets": "WPG",
    },
}

PREFERRED_BOOKS = [
    "betrivers", "draftkings", "fanduel", "betmgm", "caesars", "espnbet", "bovada", "pinnacle"
]


class OddsProvider:
    CACHE_TTL_SECONDS = 7200  # 2 horas de caché por deporte

    def __init__(self):
        self.api_keys = self._load_api_keys()
        self.active_key_index = 0
        self.credits_remaining = None
        self.key_credits = {}
        self._cache = {}

    def _load_api_keys(self) -> list:
        keys = []
        for env_name in ["THE_ODDS_API_KEY", "THE_ODDS_API_KEY_2", "THE_ODDS_API_KEY_3"]:
            val = os.getenv(env_name, "").strip()
            if val and val not in keys:
                keys.append(val)
        return keys

    def _select_best_bookmaker(self, bookmakers: list) -> dict | None:
        if not bookmakers:
            return None
        by_key = {b.get("key", "").lower(): b for b in bookmakers}
        for pref in PREFERRED_BOOKS:
            if pref in by_key:
                return by_key[pref]
        return bookmakers[0]

    def get_sport_odds_map(self, sport: str, has_upcoming_games: bool = True) -> dict:
        sport_low = sport.lower()
        if not has_upcoming_games:
            return {}

        now = time.time()
        cached = self._cache.get(sport_low)
        if cached and (now - cached["ts"]) < self.CACHE_TTL_SECONDS:
            return cached["data"]

        self.api_keys = self._load_api_keys()
        if not self.api_keys:
            return cached["data"] if cached else {}

        sport_key = SPORT_KEYS.get(sport_low)
        if not sport_key:
            return {}

        name_map = TEAM_NAME_TO_ABBR.get(sport_low, {})
        total_keys = len(self.api_keys)

        for offset in range(total_keys):
            idx = (self.active_key_index + offset) % total_keys
            api_key = self.api_keys[idx]

            # Si ya sabemos que esta llave tiene < 5 créditos y hay otra disponible, rotar
            known_rem = self.key_credits.get(api_key)
            if known_rem is not None and known_rem < 5 and total_keys > 1:
                continue

            url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds"
            params = {
                "apiKey": api_key,
                "regions": "us",
                "markets": "h2h,spreads,totals",
                "oddsFormat": "decimal",
            }

            try:
                resp = requests.get(url, params=params, timeout=10)
                rem_header = resp.headers.get("x-requests-remaining")
                if rem_header is not None:
                    try:
                        rem_val = int(float(rem_header))
                        self.key_credits[api_key] = rem_val
                        self.credits_remaining = rem_val
                    except ValueError:
                        pass

                # Si la llave expiró o agotó cuota (401/429), pasa a la siguiente llave
                if resp.status_code in (401, 402, 429):
                    self.key_credits[api_key] = 0
                    print(f"[OddsProvider] Llave #{idx + 1} sin créditos ({resp.status_code}). Rotando...")
                    continue

                if resp.status_code != 200:
                    print(f"[OddsProvider] HTTP {resp.status_code} en {sport_low}")
                    continue

                events = resp.json()
                odds_map = {}

                for ev in events:
                    home_name = ev.get("home_team", "")
                    away_name = ev.get("away_team", "")
                    h_abbr = name_map.get(home_name)
                    a_abbr = name_map.get(away_name)
                    if not h_abbr or not a_abbr:
                        continue

                    book = self._select_best_bookmaker(ev.get("bookmakers", []))
                    if not book:
                        continue

                    entry = {
                        "source": book.get("title", "The Odds API"),
                        "ml_home_odds": None,
                        "ml_away_odds": None,
                        "spread_line": None,
                        "spread_home_odds": None,
                        "spread_away_odds": None,
                        "total_line": None,
                        "over_odds": None,
                        "under_odds": None,
                    }

                    for mkt in book.get("markets", []):
                        m_key = mkt.get("key")
                        outcomes = mkt.get("outcomes", [])

                        if m_key == "h2h":
                            for o in outcomes:
                                if o.get("name") == home_name:
                                    entry["ml_home_odds"] = o.get("price")
                                elif o.get("name") == away_name:
                                    entry["ml_away_odds"] = o.get("price")

                        elif m_key == "spreads":
                            for o in outcomes:
                                if o.get("name") == home_name:
                                    entry["spread_line"] = o.get("point")
                                    entry["spread_home_odds"] = o.get("price")
                                elif o.get("name") == away_name:
                                    entry["spread_away_odds"] = o.get("price")

                        elif m_key == "totals":
                            for o in outcomes:
                                if o.get("name") == "Over":
                                    entry["total_line"] = o.get("point")
                                    entry["over_odds"] = o.get("price")
                                elif o.get("name") == "Under":
                                    entry["under_odds"] = o.get("price")

                    odds_map[f"{a_abbr}_{h_abbr}"] = entry

                self.active_key_index = idx
                self._cache[sport_low] = {"ts": now, "data": odds_map}
                print(
                    f"[OddsProvider] {sport_low.upper()} OK (Llave #{idx + 1}, "
                    f"créditos restantes: {self.credits_remaining}, juegos: {len(odds_map)})"
                )
                return odds_map

            except Exception as e:
                print(f"[OddsProvider] Error con llave #{idx + 1} en {sport_low}: {e}")
                continue

        return cached["data"] if cached else {}

    @staticmethod
    def _american_to_decimal(american_odds) -> float | None:
        if american_odds is None:
            return None
        try:
            val = float(str(american_odds).replace("+", "").strip())
            if val == 0:
                return None
            if val > 0:
                return round(1.0 + (val / 100.0), 2)
            return round(1.0 + (100.0 / abs(val)), 2)
        except Exception:
            return None

    @classmethod
    def extract_espn_fallback(cls, comp: dict, sport: str) -> dict:
        out = {
            "source": "ESPN / Línea Base",
            "ml_home_odds": None,
            "ml_away_odds": None,
            "spread_line": None,
            "spread_home_odds": None,
            "spread_away_odds": None,
            "total_line": None,
            "over_odds": None,
            "under_odds": None,
        }
        try:
            odds_list = comp.get("odds", [])
            if not odds_list:
                return out
            od = odds_list[0]
            provider_name = od.get("provider", {}).get("name")
            if provider_name:
                out["source"] = f"ESPN ({provider_name})"

            if od.get("spread") is not None:
                out["spread_line"] = float(od["spread"])
            if od.get("overUnder") is not None:
                out["total_line"] = float(od["overUnder"])

            home_od = od.get("homeTeamOdds", {})
            away_od = od.get("awayTeamOdds", {})

            out["ml_home_odds"] = cls._american_to_decimal(home_od.get("moneyLine"))
            out["ml_away_odds"] = cls._american_to_decimal(away_od.get("moneyLine"))
            out["spread_home_odds"] = cls._american_to_decimal(home_od.get("spreadOdds"))
            out["spread_away_odds"] = cls._american_to_decimal(away_od.get("spreadOdds"))
            out["over_odds"] = cls._american_to_decimal(od.get("overOdds"))
            out["under_odds"] = cls._american_to_decimal(od.get("underOdds"))
        except Exception:
            pass
        return out
