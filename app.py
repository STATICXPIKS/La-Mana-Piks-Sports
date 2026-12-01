import threading
from contextlib import asynccontextmanager
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from apscheduler.schedulers.background import BackgroundScheduler
from nfl_engine import BlitzEngine
from nhl_engine import FrostEngine

nfl = BlitzEngine()
nhl = FrostEngine()
scheduler = BackgroundScheduler()
is_warming_up = False

def sync_all_sports():
    nfl.sync_live_schedule_and_audit()
    nhl.sync_live_schedule_and_audit()

def retrain_all_sports():
    global is_warming_up
    if is_warming_up:
        return
    is_warming_up = True
    try:
        nfl.run_full_pipeline()
        nhl.run_full_pipeline()
    finally:
        is_warming_up = False

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Arranca en segundo plano para que Render quede LIVE en menos de 1 segundo
    threading.Thread(target=retrain_all_sports, daemon=True).start()
    scheduler.add_job(sync_all_sports, "interval", minutes=30)
    scheduler.add_job(retrain_all_sports, "cron", hour=6, minute=30)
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
        "ready": len(nfl.team_stats) > 0 and len(nhl.team_stats) > 0,
        "warming_up": is_warming_up,
        "engines": {
            "nfl": {"name": "BLITZ-IA", "version": nfl.state["version"], "mae": nfl.state["spread_mae"]},
            "nhl": {"name": "FROST-IA", "version": nhl.state["version"], "mae": nhl.state["goals_mae"]}
        }
    }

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
        "news": nfl.news
    }

@app.get("/api/nfl/simulate")
def simulate_nfl(
    away: str = Query(...),
    home: str = Query(...),
    spread: float = Query(None),
    total: float = Query(None),
    qb_adj_home: float = Query(0.0),
    qb_adj_away: float = Query(0.0)
):
    res = nfl.simulate_matchup(away.upper(), home.upper(), spread, total, qb_adj_home, qb_adj_away)
    return {"model_version": nfl.state["version"], "simulation": res}

@app.post("/api/nfl/recalibrate")
def recalibrate_nfl():
    nfl.run_full_pipeline()
    return {"status": "RECALIBRATED", "state": nfl.state}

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
        "news": nhl.news
    }

@app.get("/api/nhl/simulate")
def simulate_nhl(
    away: str = Query(...),
    home: str = Query(...),
    puckline: float = Query(None),
    total: float = Query(None),
    goalie_adj_home: float = Query(0.0),
    goalie_adj_away: float = Query(0.0)
):
    res = nhl.simulate_matchup(away.upper(), home.upper(), puckline, total, goalie_adj_home, goalie_adj_away)
    return {"model_version": nhl.state["version"], "simulation": res}

@app.post("/api/nhl/recalibrate")
def recalibrate_nhl():
    nhl.run_full_pipeline()
    return {"status": "RECALIBRATED", "state": nhl.state}
