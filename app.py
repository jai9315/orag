"""ORAG single-process server."""
import os
from pathlib import Path
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
import api

BASE_DIR = Path(__file__).resolve().parent
app = FastAPI(title="ORAG", lifespan=api.lifespan)

@app.get("/health")
def health():
    return api.health()

@app.get("/")
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")

app.add_api_route("/terms", api.terms, response_class=HTMLResponse, include_in_schema=False)
app.add_api_route("/privacy", api.privacy, response_class=HTMLResponse, include_in_schema=False)
app.mount("/orag-api", api.app)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
