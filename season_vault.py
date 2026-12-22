import os
import json
import threading
import requests
from datetime import datetime, timezone

VAULT_FILENAME = "lmp_season_vault.json"
LOCAL_VAULT_CACHE = "lmp_season_vault_local.json"

ALL_DAY_SPORTS = ["nba", "nhl", "nhl_props", "nba_props", "nfl_props", "mlb_props"]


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
        self.sb_url = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
        self.sb_key = os.environ.get("SUPABASE_KEY", "").strip()
        self.use_supabase = bool(self.sb_url and self.sb_key)

        if self.use_supabase:
            self.data = self._load_from_supabase_or_migrate()
        else:
            self.data = self._load_from_gist_or_local()
            if self._purge_stale_espn_baseline(self.data):
                self._persist(self.data)

    def _clean_gist_id(self, raw: str) -> str:
        s = raw.strip().rstrip("/")
        if "/" in s:
            s = s.split("/")[-1]
        return s

    def _default_payload(self) -> dict:
        payload = {
            "season": current_season_tag(),
            "nfl": {"games": {}, "weeks": {}},
        }
        for sp in ALL_DAY_SPORTS:
            payload[sp] = {"games": {}, "days": {}}
        return payload

    def _gist_headers(self) -> dict:
        return {
            "Authorization": f"token {self.gist_token}",
            "Accept": "application/vnd.github+json",
        }

    def _sb_headers(self, prefer: str = None) -> dict:
        h = {
            "apikey": self.sb_key,
            "Authorization": f"Bearer {self.sb_key}",
            "Content-Type": "application/json",
        }
        if prefer:
            h["Prefer"] = prefer
        return h

    def _normalize_structure(self, payload: dict) -> dict:
        season = current_season_tag()
        if not isinstance(payload, dict) or payload.get("season") != season:
            payload = self._default_payload()
        for sp in ALL_DAY_SPORTS:
            payload.setdefault(sp, {"games": {}, "days": {}})
            payload[sp].setdefault("games", {})
            payload[sp].setdefault("days", {})
        payload.setdefault("nfl", {"games": {}, "weeks": {}})
        payload["nfl"].setdefault("games", {})
        payload["nfl"].setdefault("weeks", {})
        return payload

    def _purge_stale_espn_baseline(self, payload: dict) -> bool:
        """Elimina únicamente los juegos pendientes de hoy/mañana congelados con ESPN/Línea Base
        sin tocar ningún día pasado ni auditoría finalizada."""
        changed = False
        audited_ids = set()
        for sp in ["nba", "nhl"]:
            for day_blk in payload.get(sp, {}).get("days", {}).values():
                for g in day_blk.get("games", []):
                    audited_ids.add(str(g.get("game_id", "")))

        for sp in ["nba", "nhl"]:
            games_dict = payload.get(sp, {}).get("games", {})
            to_delete = []
            for gid, rec in games_dict.items():
                if str(gid) in audited_ids:
                    continue
                src = rec.get("simulation", {}).get("odds_source", "")
                if "ESPN / Línea Base" in src:
                    to_delete.append(gid)
            for gid in to_delete:
                del games_dict[gid]
                changed = True
                print(f"[VAULT] Liberado juego pendiente {sp.upper()} {gid} para recalcular momios reales.")
        return changed

    # ------------------------------------------------------------------
    # SOPORTE SUPABASE (Postgres REST API)
    # ------------------------------------------------------------------
    def _load_from_supabase_or_migrate(self) -> dict:
        payload = self._default_payload()
        has_rows = False
        try:
            rg = requests.get(
                f"{self.sb_url}/rest/v1/vault_games?select=sport,game_id,data",
                headers=self._sb_headers(),
                timeout=10,
            )
            rp = requests.get(
                f"{self.sb_url}/rest/v1/vault_periods?select=sport,period_key,data",
                headers=self._sb_headers(),
                timeout=10,
            )
            if rg.status_code == 200 and rp.status_code == 200:
                g_rows = rg.json()
                p_rows = rp.json()
                if g_rows or p_rows:
                    has_rows = True
                    for row in g_rows:
                        sp = row["sport"]
                        if sp in payload:
                            payload[sp]["games"][str(row["game_id"])] = row["data"]
                    for row in p_rows:
                        sp = row["sport"]
                        bucket = "weeks" if sp == "nfl" else "days"
                        if sp in payload:
                            payload[sp][bucket][str(row["period_key"])] = row["data"]
        except Exception as e:
            print(f"[VAULT-SB] Error leyendo Supabase: {e}")

        if not has_rows:
            print("[VAULT-SB] Migrando historial y auditorías desde Gist hacia Supabase...")
            gist_data = self._load_from_gist_or_local()
            self._purge_stale_espn_baseline(gist_data)
            self._sync_full_to_supabase(gist_data)
            return gist_data

        if self._purge_stale_espn_baseline(payload):
            self._delete_stale_games_supabase(payload)
        return self._normalize_structure(payload)

    def _upsert_game_supabase(self, sport: str, game_id: str, record: dict):
        try:
            requests.post(
                f"{self.sb_url}/rest/v1/vault_games?on_conflict=sport,game_id",
                headers=self._sb_headers(prefer="resolution=merge-duplicates"),
                json=[{"sport": sport, "game_id": str(game_id), "data": record}],
                timeout=8,
            )
        except Exception as e:
            print(f"[VAULT-SB] Error guardando juego {game_id}: {e}")

    def _upsert_period_supabase(self, sport: str, period_key: str, snapshot: dict):
        try:
            requests.post(
                f"{self.sb_url}/rest/v1/vault_periods?on_conflict=sport,period_key",
                headers=self._sb_headers(prefer="resolution=merge-duplicates"),
                json=[{"sport": sport, "period_key": str(period_key), "data": snapshot}],
                timeout=10,
            )
        except Exception as e:
            print(f"[VAULT-SB] Error guardando periodo {period_key}: {e}")

    def _delete_stale_games_supabase(self, clean_payload: dict):
        try:
            for sp in ["nba", "nhl"]:
                rg = requests.get(
                    f"{self.sb_url}/rest/v1/vault_games?sport=eq.{sp}&select=game_id",
                    headers=self._sb_headers(),
                    timeout=8,
                )
                if rg.status_code == 200:
                    keep = set(clean_payload.get(sp, {}).get("games", {}).keys())
                    for row in rg.json():
                        gid = str(row["game_id"])
                        if gid not in keep:
                            requests.delete(
                                f"{self.sb_url}/rest/v1/vault_games?sport=eq.{sp}&game_id=eq.{gid}",
                                headers=self._sb_headers(),
                                timeout=6,
                            )
        except Exception as e:
            print(f"[VAULT-SB] Error limpiando pendientes: {e}")

    def _sync_full_to_supabase(self, payload: dict):
        g_batch = []
        p_batch = []
        for sp in ["nfl"] + ALL_DAY_SPORTS:
            for gid, rec in payload.get(sp, {}).get("games", {}).items():
                g_batch.append({"sport": sp, "game_id": str(gid), "data": rec})
            bucket = "weeks" if sp == "nfl" else "days"
            for pkey, snap in payload.get(sp, {}).get(bucket, {}).items():
                p_batch.append({"sport": sp, "period_key": str(pkey), "data": snap})
        try:
            if g_batch:
                requests.post(
                    f"{self.sb_url}/rest/v1/vault_games?on_conflict=sport,game_id",
                    headers=self._sb_headers(prefer="resolution=merge-duplicates"),
                    json=g_batch,
                    timeout=15,
                )
            if p_batch:
                requests.post(
                    f"{self.sb_url}/rest/v1/vault_periods?on_conflict=sport,period_key",
                    headers=self._sb_headers(prefer="resolution=merge-duplicates"),
                    json=p_batch,
                    timeout=15,
                )
            print(f"[VAULT-SB] Migración completa: {len(g_batch)} juegos y {len(p_batch)} auditorías.")
        except Exception as e:
            print(f"[VAULT-SB] Error en migración inicial: {e}")

    # ------------------------------------------------------------------
    # SOPORTE GIST (Respaldo / Modo Legacy)
    # ------------------------------------------------------------------
    def _load_from_gist_or_local(self) -> dict:
        payload = None
        if self.gist_id and self.gist_token:
            try:
                r = requests.get(
                    f"https://api.github.com/gists/{self.gist_id}",
                    headers=self._gist_headers(),
                    timeout=10,
                )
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
        with self._lock:
            if self.use_supabase:
                fresh = self._load_from_supabase_or_migrate()
            else:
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

        if self.use_supabase:
            return

        if self.gist_id and self.gist_token:
            try:
                body = {"files": {VAULT_FILENAME: {"content": json.dumps(target, ensure_ascii=False)}}}
                requests.patch(
                    f"https://api.github.com/gists/{self.gist_id}",
                    headers=self._gist_headers(),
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
            bucket_games = self.data.setdefault(sport, {"games": {}, "days": {}}).setdefault("games", {})
            if str(game_id) in bucket_games:
                return
            bucket_games[str(game_id)] = record
            if self.use_supabase:
                self._upsert_game_supabase(sport, game_id, record)
            elif flush:
                self._persist()

    def save_period_snapshot(self, sport: str, period_key: str, snapshot: dict):
        bucket = "weeks" if sport == "nfl" else "days"
        with self._lock:
            sport_bucket = self.data.setdefault(sport, {"games": {}, bucket: {}}).setdefault(bucket, {})
            existing = sport_bucket.get(str(period_key))
            if existing and existing.get("games") and not sport.endswith("_props"):
                return
            sport_bucket[str(period_key)] = snapshot
            if self.use_supabase:
                self._upsert_period_supabase(sport, period_key, snapshot)
            else:
                self._persist()

    def get_all_periods(self, sport: str) -> dict:
        bucket = "weeks" if sport == "nfl" else "days"
        with self._lock:
            return dict(self.data.get(sport, {}).get(bucket, {}))

    def flush(self):
        with self._lock:
            if not self.use_supabase:
                self._persist()
