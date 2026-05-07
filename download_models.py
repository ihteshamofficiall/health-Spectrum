"""
download_models.py
Downloads ML model files from Google Drive if not already present.
Run this before starting the Flask app.
"""
import os
import urllib.request

BASE   = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(BASE, "models")
os.makedirs(MODELS, exist_ok=True)

# Google Drive direct download URL format
def gdrive_url(file_id):
    return f"https://drive.google.com/uc?export=download&id={file_id}&confirm=t"

FILES = {
    "disease_model.pkl":    "1OrC0sAMoryXN5CyA-s88NBKw_7mhprWD",
    "mental_model.pkl":     "1D0t8zKyadlF1lk7mcJVnmHORX0XozWHG",
    "diet_model.pkl":       "11yIo_A5YL3C-TAEt91nDFUFjfuO8kNlP",
    "disease_symptoms.pkl": "1prcRDQSkQJmsTCqD_h_qVleRo62f20Zm",
    "gender_encoder.pkl":   "1SOSOYV7HUuEaREQwVvcUxSdwictGbdGK",
    "activity_encoder.pkl": "1fgxXAU-UxCDZ_lmoIi53Z6zsEVmqb0Az",
    "goal_enc.pkl":         "1wab1hSrWvM8fzq6tZ94pUk6FCG0nd_pp",
}

def download_models():
    for filename, file_id in FILES.items():
        dest = os.path.join(MODELS, filename)
        if os.path.exists(dest):
            print(f"✅ Already exists: {filename}")
            continue
        print(f"⬇️  Downloading {filename} ...")
        try:
            urllib.request.urlretrieve(gdrive_url(file_id), dest)
            size = os.path.getsize(dest)
            print(f"✅ Downloaded {filename} ({size // 1024} KB)")
        except Exception as e:
            print(f"❌ Failed to download {filename}: {e}")
            raise

if __name__ == "__main__":
    download_models()
    print("\n✅ All models ready!")
