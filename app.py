import threading
from contextlib import asynccontextmanager
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from apscheduler.schedulers.background import BackgroundScheduler
from nfl_engine import BlitzEngine
from nhl_engine import FrostEngine
from nba_engine import DunkEngine
from nhl_props_engine import FrostPropsEngine
from nba_props_engine import DunkPropsEngine
from nfl_props_engine import BlitzPropsEngine

nfl = BlitzEngine()
nhl = FrostEngine()
nba = DunkEngine()
nhl_props = FrostPropsEngine(nhl)
nba_props = DunkPropsEngine(nba)
nfl_props = BlitzPropsEngine(nfl)
scheduler = BackgroundScheduler()
is_warming_up = False


def _run_nfl_props():
    try:
        print("[NFL PROPS] Iniciando sincronización...")
        nfl_props.sync_daily_props()
        print(f"[NFL PROPS] Listo -> {len(nfl_props.by_game)} juegos con props.")
    except Exception as e:
        print(f"[NFL PROPS ERROR] {e}")


def _run_nhl_props():
    try:
        print("[NHL PROPS] Iniciando sincronización...")
        nhl_props.sync_daily_props()
        print(f"[NHL PROPS] Listo -> {len(nhl_props.by_game)} juegos con props.")
    except Exception as e:
        print(f"[NHL PROPS ERROR] {e}")


def _run_nba_props():
    try:
        print("[NBA PROPS] Iniciando sincronización...")
        nba_props.sync_daily_props()
        print(f"[NBA PROPS] Listo -> {len(nba_props.by_game)} juegos con props.")
    except Exception as e:
        print(f"[NBA PROPS ERROR] {e}")


def sync_all_sports():
    nfl.sync_live_schedule_and_audit()
    nhl.sync_live_schedule_and_audit()
    nba.sync_live_schedule_and_audit()
    for fn in (_run_nfl_props, _run_nhl_props, _run_nba_props):
        threading.Thread(target=fn, daemon=True).start()


def retrain_all_sports():
    global is_warming_up
    if is_warming_up:
        return
    is_warming_up = True
    try:
        nfl.run_full_pipeline()
        nhl.run_full_pipeline()
        nba.run_full_pipeline()
        threads = [threading.Thread(target=fn, daemon=True) for fn in (_run_nfl_props, _run_nhl_props, _run_nba_props)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        is_warming_up = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=retrain_all_sports, daemon=True).start()
    scheduler.add_job(sync_all_sports, "interval", minutes=60, id="live_sync_60m", replace_existing=True)
    scheduler.add_job(retrain_all_sports, "cron", hour=6, minute=30, id="daily_retrain", replace_existing=True)
    scheduler.start()
    yield
    scheduler.shutdown()


app = FastAPI(title="LA MAÑA PICKS · Multi-Sport Quantitative Engine", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def health():
    return {
        "status": "ONLINE",
        "ready": len(nfl.team_stats) > 0 and len(nhl.team_stats) > 0 and len(nba.team_stats) > 0,
        "warming_up": is_warming_up,
        "odds_credits_remaining": nba.odds_provider.cache.get("credits_remaining", 500),
        "engines": {
            "nfl": {"name": "BLITZ-IA", "version": nfl.state["version"], "mae": nfl.state["spread_mae"]},
            "nhl": {"name": "FROST-IA", "version": nhl.state["version"], "mae": nhl.state["goals_mae"]},
            "nba": {"name": "DUNK-IA", "version": nba.state["version"], "mae": nba.state["spread_mae"]},
        },
        "props_ready": {
            "nfl": len(nfl_props.by_game),
            "nhl": len(nhl_props.by_game),
            "nba": len(nba_props.by_game),
        },
    }


# ==================== NFL (BLITZ-IA) ====================
@app.get("/api/nfl/dashboard")
def get_nfl_dashboard():
    if not nfl.team_stats and not is_warming_up:
        threading.Thread(target=retrain_all_sports, daemon=True).start()
    teams_sorted = sorted(nfl.team_stats.values(), key=lambda x: x["elo"], reverse=True)
    return {
        "ready": len(teams_sorted) > 0,
        "model_state": nfl.state,
        "games": nfl.upcoming_predictions,
        "parlays": nfl.upcoming_parlays,
        "audit_weeks": nfl.audit_weeks,
        "teams": teams_sorted,
        "injuries": nfl.injuries,
        "news": nfl.news,
        "props_top3": nfl_props.daily_top3,
        "props_top3_by_date": nfl_props.top3_by_date,
        "props_record": nfl_props.summary_record,
        "props_by_game": nfl_props.by_game,
        "props_audit_days": nfl_props.audit_days,
    }


@app.get("/api/nfl/props")
def get_nfl_props():
    return {
        "ready": len(nfl_props.daily_top3) > 0 or len(nfl_props.all_candidates) > 0,
        "top3": nfl_props.daily_top3,
        "props_top3_by_date": nfl_props.top3_by_date,
        "by_game": nfl_props.by_game,
        "candidates": nfl_props.all_candidates[:20],
        "record": nfl_props.summary_record,
        "audit_days": nfl_props.audit_days,
    }


@app.get("/api/nfl/simulate")
def simulate_nfl(
    away: str = Query(...),
    home: str = Query(...),
    spread: float = Query(None),
    total: float = Query(None),
    qb_adj_home: float = Query(0.0),
    qb_adj_away: float = Query(0.0),
):
    res = nfl.simulate_matchup(away.upper(), home.upper(), spread, total, qb_adj_home, qb_adj_away)
    return {"model_version": nfl.state["version"], "simulation": res}


@app.post("/api/nfl/recalibrate")
def recalibrate_nfl():
    nfl.run_full_pipeline()
    _run_nfl_props()
    return {"status": "RECALIBRATED", "state": nfl.state}


# ==================== NHL (FROST-IA) ====================
@app.get("/api/nhl/dashboard")
def get_nhl_dashboard():
    if not nhl.team_stats and not is_warming_up:
        threading.Thread(target=retrain_all_sports, daemon=True).start()
    teams_sorted = sorted(nhl.team_stats.values(), key=lambda x: x["elo"], reverse=True)
    return {
        "ready": len(teams_sorted) > 0,
        "model_state": nhl.state,
        "games": nhl.upcoming_games,
        "parlays": nhl.daily_parlays,
        "audit_days": nhl.audit_days,
        "teams": teams_sorted,
        "injuries": nhl.injuries,
        "news": nhl.news,
        "props_top3": nhl_props.daily_top3,
        "props_top3_by_date": nhl_props.top3_by_date,
        "props_record": nhl_props.summary_record,
        "props_by_game": nhl_props.by_game,
        "props_audit_days": nhl_props.audit_days,
    }


@app.get("/api/nhl/props")
def get_nhl_props():
    return {
        "ready": len(nhl_props.daily_top3) > 0 or len(nhl_props.all_candidates) > 0,
        "top3": nhl_props.daily_top3,
        "props_top3_by_date": nhl_props.top3_by_date,
        "by_game": nhl_props.by_game,
        "candidates": nhl_props.all_candidates[:20],
        "record": nhl_props.summary_record,
        "audit_days": nhl_props.audit_days,
    }


@app.get("/api/nhl/simulate")
def simulate_nhl(
    away: str = Query(...),
    home: str = Query(...),
    puckline: float = Query(None),
    total: float = Query(None),
    goalie_adj_home: float = Query(0.0),
    goalie_adj_away: float = Query(0.0),
):
    res = nhl.simulate_matchup(away.upper(), home.upper(), puckline, total, goalie_adj_home, goalie_adj_away)
    return {"model_version": nhl.state["version"], "simulation": res}


@app.post("/api/nhl/recalibrate")
def recalibrate_nhl():
    nhl.run_full_pipeline()
    _run_nhl_props()
    return {"status": "RECALIBRATED", "state": nhl.state}


# ==================== NBA (DUNK-IA) ====================
@app.get("/api/nba/dashboard")
def get_nba_dashboard():
    if not nba.team_stats and not is_warming_up:
        threading.Thread(target=retrain_all_sports, daemon=True).start()
    teams_sorted = sorted(nba.team_stats.values(), key=lambda x: x["elo"], reverse=True)
    return {
        "ready": len(teams_sorted) > 0,
        "model_state": nba.state,
        "games": nba.upcoming_games,
        "parlays": nba.daily_parlays,
        "audit_days": nba.audit_days,
        "teams": teams_sorted,
        "injuries": nba.injuries,
        "news": nba.news,
        "props_top3": nba_props.daily_top3,
        "props_top3_by_date": nba_props.top3_by_date,
        "props_record": nba_props.summary_record,
        "props_by_game": nba_props.by_game,
        "props_audit_days": nba_props.audit_days,
    }


@app.get("/api/nba/props")
def get_nba_props():
    return {
        "ready": len(nba_props.daily_top3) > 0 or len(nba_props.all_candidates) > 0,
        "top3": nba_props.daily_top3,
        "props_top3_by_date": nba_props.top3_by_date,
        "by_game": nba_props.by_game,
        "candidates": nba_props.all_candidates[:20],
        "record": nba_props.summary_record,
        "audit_days": nba_props.audit_days,
    }


@app.get("/api/nba/simulate")
def simulate_nba(
    away: str = Query(...),
    home: str = Query(...),
    spread: float = Query(None),
    total: float = Query(None),
    adj_home: float = Query(0.0),
    adj_away: float = Query(0.0),
):
    res = nba.simulate_matchup(away.upper(), home.upper(), spread, total, adj_home, adj_away)
    return {"model_version": nba.state["version"], "simulation": res}


@app.post("/api/nba/recalibrate")
def recalibrate_nba():
    nba.run_full_pipeline()
    _run_nba_props()
    return {"status": "RECALIBRATED", "state": nba.state}
