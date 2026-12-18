"""Single-process ORAG server with separate Gradio and document API routes."""
import os

import gradio as gr
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

port = int(os.getenv("PORT", "7860"))
# Gradio event handlers execute server-side and must use the mounted API.
os.environ["RAG_API_BASE"] = f"http://127.0.0.1:{port}/orag-api"

import api
import ui

ui.API_BASE = os.environ["RAG_API_BASE"]
root_app = FastAPI(title="ORAG")


@root_app.get("/health")
def health():
    return api.health()


# Preserve the public legal links previously served by api.app at the root.
root_app.add_api_route("/terms", api.terms, response_class=HTMLResponse, include_in_schema=False)
root_app.add_api_route("/privacy", api.privacy, response_class=HTMLResponse, include_in_schema=False)
root_app.mount("/orag-api", api.app)
app = gr.mount_gradio_app(root_app, ui.demo, path="/", auth=ui.get_auth())

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=port)
