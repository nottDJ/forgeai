# Hosting the UI (optional bonus)

The hosted app cannot run Ollama, so it points at a hosted **open** model on Groq's free tier
(`llama-3.1-8b-instant`, OpenAI-compatible). Nothing else changes.

## Hugging Face Spaces (Streamlit)

1. Create a new Space → SDK **Streamlit** (or Docker with `streamlit run app.py --server.port 7860`).
2. Push this repository to the Space (or connect the GitHub repo).
3. Add this YAML header to the top of the Space's `README.md` (Spaces reads it; GitHub ignores it):

   ```yaml
   ---
   title: ForgeAI
   emoji: 🏭
   sdk: streamlit
   app_file: app.py
   pinned: false
   ---
   ```
4. Space **Settings → Variables and secrets**:
   - `FORGE_BASE_URL` = `https://api.groq.com/openai/v1`
   - `FORGE_MODEL` = `llama-3.1-8b-instant`
   - `FORGE_API_KEY` = your Groq key (as a **secret**)
5. The Runs tab and the Chat tab work immediately on the committed demo runs. A full factory run on the
   free tier takes a few minutes; use "Quick mode" for a live demo.

## Streamlit Community Cloud
Same steps: point the app at `app.py` and put the three variables in *App settings → Secrets*:
```toml
FORGE_BASE_URL = "https://api.groq.com/openai/v1"
FORGE_MODEL = "llama-3.1-8b-instant"
FORGE_API_KEY = "gsk_..."
```
