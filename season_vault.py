import os
import json
import threading
import requests
from datetime import datetime, timezone

VAULT_FILENAME = "lmp_season_vault.json"
LOCAL_VAULT_CACHE = "lmp_season_vault_local.json"


def current_season_tag() -> str:
    now = datetime.now(timezone.utc)
    start_year = now.year if now.month >= 7 else now.year - 1
    return f"{start_year}-{start_year + 1}"


class SeasonVault:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.gist_id = self._clean_gist_id(os.environ.get("GIST_ID", ""))
        self.gist_token = os.environ.get("GIST_TOKEN", "").strip()
        self.data = self._load_from_gist_or_local()

    def _clean_gist_id(self, raw: str) -> str:
        s = raw.strip().rstrip("/")
        if "/" in s:
            s = s.split("/")[-1]
        return s

    def _default_payload(self) -> dict:
        return {
            "season": current_season_tag(),
            "nba": {"games": {}, "days": {}},
            "nhl": {"games": {}, "days": {}},
            "nfl": {"games": {}, "weeks": {}},
        }

    def _headers(self) -> dict:
        return {
            "Authorization": f"token {self.gist_token}",
            "Accept": "application/vnd.github+json",
        }

    def _normalize_structure(self, payload: dict) -> dict:
        season = current_season_tag()
        if not isinstance(payload, dict) or payload.get("season") != season:
            payload = self._default_payload()
        for sp in ["nba", "nhl"]:
            payload.setdefault(sp, {"games": {}, "days": {}})
            payload[sp].setdefault("games", {})
            payload[sp].setdefault("days", {})
        payload.setdefault("nfl", {"games": {}, "weeks": {}})
        payload["nfl"].setdefault("games", {})
        payload["nfl"].setdefault("weeks", {})
        return payload

    def _load_from_gist_or_local(self) -> dict:
        payload = None
        if self.gist_id and self.gist_token:
            try:
                r = requests.get(f"https://api.github.com/gists/{self.gist_id}", headers=self._headers(), timeout=10)
                if r.status_code == 200:
                    files = r.json().get("files", {})
                    raw_content = files.get(VAULT_FILENAME, {}).get("content", "")
                    if raw_content:
                        payload = json.loads(raw_content)
            except Exception as e:
                print(f"[VAULT] Error leyendo Gist: {e}")

        if payload is None and os.path.exists(LOCAL_VAULT_CACHE):
            try:
                with open(LOCAL_VAULT_CACHE, "r") as f:
                    payload = json.load(f)
            except Exception:
                pass

        return self._normalize_structure(payload or self._default_payload())

    def reload(self):
        """Relee el Gist desde GitHub para respetar cualquier edición manual."""
        with self._lock:
            fresh = self._load_from_gist_or_local()
            if fresh:
                self.data = fresh

    def _persist(self, payload: dict = None):
        target = payload if payload is not None else self.data
        try:
            with open(LOCAL_VAULT_CACHE, "w") as f:
                json.dump(target, f, indent=2)
        except Exception:
            pass

        if self.gist_id and self.gist_token:
            try:
                body = {"files": {VAULT_FILENAME: {"content": json.dumps(target, ensure_ascii=False)}}}
                requests.patch(
                    f"https://api.github.com/gists/{self.gist_id}",
                    headers=self._headers(),
                    json=body,
                    timeout=12,
                )
            except Exception as e:
                print(f"[VAULT] Error guardando en Gist: {e}")

    def get_game(self, sport: str, game_id: str, matchup_key: str = None) -> dict | None:
        with self._lock:
            games = self.data.get(sport, {}).get("games", {})
            if str(game_id) in games:
                return games[str(game_id)]
            if matchup_key and matchup_key in games:
                return games[matchup_key]
            if matchup_key and "_" in matchup_key:
                h_target, a_target = matchup_key.split("_", 1)
                for rec in games.values():
                    sim = rec.get("simulation", {})
                    if sim.get("home_team") == h_target and sim.get("away_team") == a_target:
                        return rec
            return None

    def save_game(self, sport: str, game_id: str, record: dict, flush: bool = False):
        with self._lock:
            # Si ya existe en el Gist, NUNCA se sobrescribe
            if str(game_id) in self.data[sport]["games"]:
                return
            self.data[sport]["games"][str(game_id)] = record
            if flush:
                self._persist()

    def save_period_snapshot(self, sport: str, period_key: str, snapshot: dict):
        bucket = "weeks" if sport == "nfl" else "days"
        with self._lock:
            # Si la jornada/semana ya fue guardada como AUDITADA, no se vuelve a alterar
            existing = self.data[sport][bucket].get(str(period_key))
            if existing and existing.get("games"):
                return
            self.data[sport][bucket][str(period_key)] = snapshot
            self._persist()

    def get_all_periods(self, sport: str) -> dict:
        bucket = "weeks" if sport == "nfl" else "days"
        with self._lock:
            return dict(self.data.get(sport, {}).get(bucket, {}))

    def flush(self):
        with self._lock:
            self._persist()
