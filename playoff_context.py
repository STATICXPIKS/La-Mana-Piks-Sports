def _norm_name(name: str) -> str:
    return " ".join(str(name or "").strip().lower().replace(".", "").split())


def is_player_unavailable(player_name: str, team_abbr: str, injuries_map: dict) -> bool:
    """
    Devuelve True si el jugador está reportado como OUT, DOUBTFUL, IR, PUP o SUSPENSION
    en el reporte oficial de lesionados de ESPN del equipo.
    """
    if not player_name or not injuries_map:
        return False
    p_norm = _norm_name(player_name)
    team_inj = injuries_map.get(team_abbr, []) or []
    for item in team_inj:
        status = str(item.get("status", "")).lower()
        if not any(k in status for k in ("out", "doubtful", "injured reserve", "ir", "pup", "suspension", "suspended")):
            continue
        inj_name = _norm_name(item.get("player", ""))
        if not inj_name:
            continue
        if inj_name == p_norm or (len(p_norm.split()) >= 2 and p_norm.split()[-1] == inj_name.split()[-1] and p_norm.split()[0] == inj_name.split()[0]):
            return True
    return False


def compute_playoff_motivation(team_stats: dict, sport: str, team_abbr: str) -> dict:
    """
    Calcula el contexto competitivo de Playoffs / Comodín de un equipo usando su récord
    y partidos jugados frente al resto de su conferencia.

    Devuelve:
      {
        "tag": "PELEA COMODÍN" | "PELEA PLAYOFFS" | "CLASIFICADO · ROTACIÓN" | "ELIMINADO" | "TEMPORADA REGULAR",
        "pts_adj": float,   # Ajuste de puntos (NFL/NBA) o goles (NHL)
        "color": "emerald" | "amber" | "rose" | "sky" | "slate",
      }
    """
    ts = (team_stats or {}).get(team_abbr)
    if not ts:
        return {"tag": "TEMPORADA REGULAR", "pts_adj": 0.0, "color": "slate"}

    sport = sport.lower()
    wins = int(ts.get("wins", 0))
    losses = int(ts.get("losses", 0))
    gp = max(int(ts.get("gp", wins + losses)), 1)
    win_pct = wins / gp
    conf = ts.get("conf", "")

    # Total de juegos de la temporada regular
    total_games = 17 if sport == "nfl" else 82
    progress = gp / total_games
    remaining = max(total_games - gp, 0)

    # En la primera mitad de la temporada aún nadie está eliminado ni descansando titulares
    if (sport == "nfl" and gp < 11) or (sport in ("nba", "nhl") and progress < 0.65):
        return {"tag": "TEMPORADA REGULAR", "pts_adj": 0.0, "color": "slate"}

    # Calcular posición aproximada dentro de su conferencia
    conf_teams = [t for t in team_stats.values() if t.get("conf", "") == conf]
    conf_teams.sort(key=lambda x: (x.get("wins", 0) / max(x.get("gp", 1), 1), x.get("wins", 0)), reverse=True)
    rank = next((i + 1 for i, t in enumerate(conf_teams) if t.get("abbr") == team_abbr), 8)

    # Umbrales de clasificación por liga
    playoff_cutoff = 7 if sport == "nfl" else 8
    clinch_lock_rank = 2 if sport == "nfl" else 3
    adj_unit = 1.6 if sport == "nfl" else (1.4 if sport == "nba" else 0.18)

    # Caso 1: Eliminado (muy por debajo del corte o sin margen matemático realista)
    if rank > playoff_cutoff + 4 or (sport == "nfl" and remaining <= 2 and win_pct < 0.36):
        return {
            "tag": "ELIMINADO",
            "pts_adj": round(-adj_unit, 2),
            "color": "rose",
        }

    # Caso 2: Ya clasificado con ventaja cómoda en la cima (posible descanso de titulares en cierre)
    if rank <= clinch_lock_rank and win_pct >= 0.72 and ((sport == "nfl" and remaining <= 2) or (sport in ("nba", "nhl") and remaining <= 6)):
        return {
            "tag": "CLASIFICADO · ROTACIÓN",
            "pts_adj": round(-adj_unit * 0.65, 2),
            "color": "amber",
        }

    # Caso 3: En la pelea directa por Comodín / Playoffs (máxima urgencia)
    if playoff_cutoff - 2 <= rank <= playoff_cutoff + 3:
        return {
            "tag": "PELEA PLAYOFFS / COMODÍN",
            "pts_adj": round(adj_unit * 0.85, 2),
            "color": "emerald",
        }

    # Caso 4: Clasificado peleando localía / bye
    if rank <= playoff_cutoff:
        return {
            "tag": "PELEA SEEDING",
            "pts_adj": round(adj_unit * 0.35, 2),
            "color": "sky",
        }

    return {"tag": "TEMPORADA REGULAR", "pts_adj": 0.0, "color": "slate"}
