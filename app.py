"""Single-process ORAG server. API routes are registered before Gradio."""
import os
import gradio as gr
import uvicorn

# ui must target the same process, not a browser-local address.
os.environ.setdefault("RAG_API_BASE", f"http://127.0.0.1:{os.getenv('PORT', '7860')}")
from api import app
from ui import demo, get_auth

app = gr.mount_gradio_app(app, demo, path="/", auth=get_auth())

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
