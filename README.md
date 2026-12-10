# AI-Based Food Quality Assessment for the Mid-Day Meal Scheme

A mobile-friendly, single-screen Streamlit prototype for identifying food items in an uploaded Mid-Day Meal (PM POSHAN) plate photograph using a Gemini fallback chain (`gemini-3.5-flash-lite`, `gemini-3.6-flash`, `gemini-3.5-flash`, `gemini-3.8-flash`) with optional Groq vision fallback (`qwen/qwen3.8-27b` via `GROQ_API_KEY`) and a closed 19-item Kolkata menu taxonomy.

## Features

- **Required School Selector:** Dropdown of 25 pre-loaded Kolkata schools (with Ward and DISE code) plus an **Other (Type school name)** option at the bottom.
- **Automatic Upload Timestamp:** Captures and displays the current IST upload date and time automatically when a photo is uploaded.
- **Mobile-Ready White UI:** Light theme enforced via `.streamlit/config.toml` and responsive layout for phone browsers.
- **Closed Menu Output:** Annotated plate image (English bounding boxes) + de-duplicated `Food Item | Bengali Name` table (no confidence scores).

## Local Setup

1. Create and activate a Python virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Create your `.env` file from the template and add your Google AI Studio key:

   ```powershell
   Copy-Item .env.example .env
   ```

   Edit `.env`:

   ```text
   GEMINI_API_KEY=your_key_here
   # Optional fallback if Gemini is unavailable:
   GROQ_API_KEY=
   ```

4. Run locally:

   ```powershell
   streamlit run app.py
   ```

## Deploy to Streamlit Community Cloud (Mobile Access)

1. Push this repository (`app.py`, `models.py`, `prompts.py`, `schools.py`, `utils.py`, `requirements.txt`, `.streamlit/config.toml`, `.gitignore`) to GitHub. **Never commit `.env` or `.streamlit/secrets.toml`.**
2. Go to [share.streamlit.io](https://share.streamlit.io), click **New app**, select your repository, branch, and set **Main file path** to `app.py`.
3. Open **Advanced settings** $\rightarrow$ **Secrets** and paste:

   ```toml
   GEMINI_API_KEY = "your_google_ai_studio_key"
   # Optional fallback:
   GROQ_API_KEY = "your_groq_key"
   ```

4. Click **Deploy** and share the generated `https://*.streamlit.app` URL so anyone can open and use it directly from their mobile browser.

## Run Offline Tests

```powershell
python -m pytest -q
```

## Photo Guidelines & Privacy

- Capture **plate only**, **top-down**, in **good lighting**, with **no student faces** (`JPG`, `JPEG`, or `PNG`).
- **Privacy note:** School Name and upload date are kept only in the local UI session and are never sent to Gemini or Groq. If you use the **free tier** of Google AI Studio, uploaded food images sent to the API may be used by Google to improve its products; switch to a paid tier key if strict non-retention is required.
