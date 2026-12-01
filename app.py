from contextlib import asynccontextmanager
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from apscheduler.schedulers.background import BackgroundScheduler
from engine import BlitzEngine

engine = BlitzEngine()
scheduler = BackgroundScheduler()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Al arrancar en Render, carga datos, entrena y sincroniza Jornada 13 + Auditoría
    engine.run_full_pipeline()
    # Actualización de marcadores, clima y lesiones cada 30 minutos
    scheduler.add_job(engine.sync_live_schedule_and_audit, "interval", minutes=30)
    scheduler.add_job(engine.fetch_injuries_and_news, "interval", minutes=60)
    # Reentrenamiento y auto-calibración profunda todos los martes a las 07:00 AM
    scheduler.add_job(engine.run_full_pipeline, "cron", day_of_week="tue", hour=7, minute=0)
    scheduler.start()
    yield
    scheduler.shutdown()

app = FastAPI(title="BLITZ-IA Quantitative NFL Engine", lifespan=lifespan)

# Permitir peticiones desde tu dominio de Vercel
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
        "model": engine.state["version"],
        "weights": {
            "structural_epa_elo": engine.state["weight_structural"],
            "lightgbm_ml": engine.state["weight_ml"]
        },
        "spread_mae": engine.state["spread_mae"],
        "last_calibrated": engine.state["last_calibrated"]
    }

@app.get("/api/dashboard")
def get_dashboard():
    teams_sorted = sorted(engine.team_stats.values(), key=lambda x: x["elo"], reverse=True)
    return {
        "model_state": engine.state,
        "games": engine.upcoming_predictions,
        "audit_weeks": engine.audit_weeks,
        "teams": teams_sorted,
        "injuries": engine.injuries,
        "news": engine.news
    }

@app.get("/api/simulate")
def simulate_custom(
    away: str = Query(..., description="Ej. KC"),
    home: str = Query(..., description="Ej. BUF"),
    spread: float = Query(None, description="Hándicap Local ej. -2.5"),
    total: float = Query(None, description="Línea Total ej. 48.5"),
    qb_adj_home: float = Query(0.0, description="Ajuste manual QB Local en pts"),
    qb_adj_away: float = Query(0.0, description="Ajuste manual QB Visita en pts")
):
    res = engine.simulate_matchup(
        away_team=away.upper(),
        home_team=home.upper(),
        market_spread=spread,
        market_total=total,
        custom_qb_adj_home=qb_adj_home,
        custom_qb_adj_away=qb_adj_away
    )
    return {"model_version": engine.state["version"], "simulation": res}

@app.post("/api/recalibrate")
def force_recalibrate():
    engine.run_full_pipeline()
    return {"status": "RECALIBRATED", "state": engine.state}
