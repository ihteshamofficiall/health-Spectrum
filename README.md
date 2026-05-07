# Health Spectrum 🏥

A full-stack health prediction web app with ML models for disease detection, mental health assessment, and diet planning.

## Tech Stack
- **Backend:** Python Flask + SQLite (auth) + scikit-learn ML models
- **Frontend:** HTML, CSS, Vanilla JavaScript
- **Deployment:** Railway

---

## Deploy to Railway (Step-by-Step)

### 1. Push to GitHub
```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/health-spectrum.git
git push -u origin main
```

> ⚠️ The `models/` folder is ~120MB. Make sure Git LFS is set up OR
> push normally (GitHub allows up to 100MB per file — if it fails, see below).

### 2. Deploy on Railway
1. Go to **https://railway.app** and sign in with GitHub
2. Click **"New Project"** → **"Deploy from GitHub repo"**
3. Select your `health-spectrum` repository
4. Railway will auto-detect Python and run `gunicorn` via the `Procfile`
5. Wait for build to complete (~3-5 minutes)
6. Click **"Generate Domain"** to get your live URL

### 3. Set Environment Variable (optional but recommended)
In Railway dashboard → your service → **Variables**:
```
SECRET_KEY = any_long_random_string_here
```

---

## Handling Large Model Files (if GitHub rejects them)

If GitHub rejects files >100MB, use **Git LFS**:
```bash
git lfs install
git lfs track "models/*.pkl"
git add .gitattributes
git add models/
git commit -m "Add models via LFS"
git push
```

Or upload models manually and use a download script at startup.

---

## Local Development
```bash
pip install -r requirements.txt
python app.py
# Visit http://localhost:5000
```

## API Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/auth/register` | Register new user |
| POST | `/auth/login` | Login |
| POST | `/auth/logout` | Logout |
| GET  | `/auth/me` | Current session |
| POST | `/predict_disease` | Disease prediction |
| POST | `/predict_mental` | Mental health assessment |
| POST | `/predict_diet` | Diet plan recommendation |
| GET  | `/health` | Health check |
