from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import router
from backend.core.database import init_db
from backend.core.logging_config import setup_logging


setup_logging()
app = FastAPI(title="Smart Healthcare Disease Risk API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event():
    init_db()


app.include_router(router)


@app.get("/")
def health_check():
    return {"status": "healthy", "service": "smart-healthcare-backend"}
