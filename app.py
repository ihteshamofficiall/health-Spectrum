"""
app.py  -  Health Spectrum - Railway-ready version
Flask API + static file serving + auth (SQLite replaces MySQL/PHP)
"""

from flask import Flask, request, jsonify, send_from_directory, session
import joblib, os, traceback, sqlite3, hashlib, secrets, re
import pandas as pd
import numpy as np

# ── APP SETUP ─────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
app  = Flask(__name__, static_folder=BASE, static_url_path="")
app.secret_key = os.environ.get("SECRET_KEY", secrets.token_hex(32))

# ── DATABASE (SQLite) ─────────────────────────────────────────────────────────
DB_PATH = os.path.join(BASE, "users.db")

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id       INTEGER PRIMARY KEY AUTOINCREMENT,
                fullname TEXT    NOT NULL,
                email    TEXT    NOT NULL UNIQUE,
                password TEXT    NOT NULL
            )
        """)
        db.commit()

init_db()

def hash_password(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

# ── CORS ──────────────────────────────────────────────────────────────────────
@app.after_request
def add_cors(response):
    response.headers["Access-Control-Allow-Origin"]  = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response

@app.route("/predict_disease", methods=["OPTIONS"])
@app.route("/predict_mental",  methods=["OPTIONS"])
@app.route("/predict_diet",    methods=["OPTIONS"])
@app.route("/auth/login",      methods=["OPTIONS"])
@app.route("/auth/register",   methods=["OPTIONS"])
def options():
    return "", 204

# ── LOAD MODELS ───────────────────────────────────────────────────────────────
def _load(name):
    return joblib.load(os.path.join(BASE, "models", name))

disease_model    = _load("disease_model.pkl")
disease_symptoms = _load("disease_symptoms.pkl")
mental_model     = _load("mental_model.pkl")
diet_model       = _load("diet_model.pkl")
gender_enc       = _load("gender_encoder.pkl")
activity_enc     = _load("activity_encoder.pkl")
goal_enc         = _load("goal_encoder.pkl")

print("All models loaded successfully.")

# ── AUTH ROUTES ───────────────────────────────────────────────────────────────
@app.route("/auth/register", methods=["POST"])
def register():
    data     = request.get_json(force=True)
    fullname = data.get("fullname", "").strip()
    email    = data.get("email", "").strip().lower()
    password = data.get("password", "")
    if not fullname or not email or not password:
        return jsonify({"success": False, "error": "All fields are required."}), 400
    if len(password) < 6:
        return jsonify({"success": False, "error": "Password must be at least 6 characters."}), 400
    if not re.search(r'[^a-zA-Z0-9]', password):
        return jsonify({"success": False, "error": "Password must contain at least one special character."}), 400
    try:
        with get_db() as db:
            db.execute("INSERT INTO users (fullname, email, password) VALUES (?, ?, ?)",
                       (fullname, email, hash_password(password)))
            db.commit()
        return jsonify({"success": True, "message": "Registration successful."})
    except sqlite3.IntegrityError:
        return jsonify({"success": False, "error": "Email already registered."}), 409

@app.route("/auth/login", methods=["POST"])
def login():
    data     = request.get_json(force=True)
    email    = data.get("email", "").strip().lower()
    password = data.get("password", "")
    with get_db() as db:
        row = db.execute("SELECT * FROM users WHERE email = ? AND password = ?",
                         (email, hash_password(password))).fetchone()
    if row:
        session["user_email"]    = email
        session["user_fullname"] = row["fullname"]
        return jsonify({"success": True, "email": email, "fullname": row["fullname"]})
    return jsonify({"success": False, "error": "Invalid email or password."}), 401

@app.route("/auth/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"success": True})

@app.route("/auth/me", methods=["GET"])
def me():
    if "user_email" in session:
        return jsonify({"loggedIn": True, "email": session["user_email"], "fullname": session["user_fullname"]})
    return jsonify({"loggedIn": False})

# ── STATIC FILES ──────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(BASE, "index.html")

@app.route("/<path:filename>")
def static_files(filename):
    return send_from_directory(BASE, filename)

# ── KNOWLEDGE BASES ───────────────────────────────────────────────────────────
DISEASE_INFO = {
    "Influenza (Flu)": {
        "description": "A contagious respiratory illness caused by influenza viruses.",
        "severity": "Moderate",
        "advice": "Rest at home, stay hydrated, take paracetamol for fever.",
        "do": ["Drink plenty of fluids", "Rest and sleep well", "Wash hands frequently"],
        "dont": ["Don't go to work or school", "Avoid contact with vulnerable people"],
        "when_to_see_doctor": "If fever exceeds 39.5C or symptoms worsen after 5 days.",
        "specialist": "General Physician / Infectious Disease Specialist",
    },
    "Common Cold": {
        "description": "A viral upper respiratory infection, usually mild and self-limiting.",
        "severity": "Mild",
        "advice": "Rest, fluids, and symptomatic relief. Usually resolves in 7-10 days.",
        "do": ["Drink warm liquids", "Use saline nasal spray", "Sleep adequately"],
        "dont": ["Avoid cold drinks", "Don't share utensils"],
        "when_to_see_doctor": "If symptoms last more than 10 days or you develop high fever.",
        "specialist": "General Physician",
    },
    "Migraine": {
        "description": "A neurological condition causing intense, throbbing headaches.",
        "severity": "Moderate",
        "advice": "Rest in a quiet, dark room. Use prescribed migraine medication.",
        "do": ["Sleep in a dark room", "Apply cold compress", "Stay hydrated"],
        "dont": ["Avoid bright screens", "Don't skip meals"],
        "when_to_see_doctor": "If headache is the worst of your life or with vision loss.",
        "specialist": "Neurologist",
    },
    "Bacterial Infection": {
        "description": "An infection caused by bacteria affecting various body systems.",
        "severity": "Moderate-High",
        "advice": "Antibiotics are usually required. Do not self-medicate.",
        "do": ["See a doctor promptly", "Complete the antibiotic course"],
        "dont": ["Don't stop antibiotics early", "Avoid sharing personal items"],
        "when_to_see_doctor": "As soon as possible.",
        "specialist": "General Physician / Infectious Disease Specialist",
    },
    "Dengue Fever": {
        "description": "A mosquito-borne viral infection causing high fever and rash.",
        "severity": "High",
        "advice": "Immediate medical attention required. Monitor platelet count.",
        "do": ["Seek emergency care", "Drink ORS fluids", "Rest completely"],
        "dont": ["Never take aspirin or NSAIDs", "Avoid mosquito bites"],
        "when_to_see_doctor": "IMMEDIATELY.",
        "specialist": "Infectious Disease Specialist / Emergency Medicine",
    },
    "Typhoid": {
        "description": "A bacterial infection caused by Salmonella typhi.",
        "severity": "High",
        "advice": "Requires antibiotic treatment. Hospitalization may be needed.",
        "do": ["Seek medical care immediately", "Drink boiled water"],
        "dont": ["Avoid raw fruits/vegetables", "Don't ignore persistent fever"],
        "when_to_see_doctor": "IMMEDIATELY.",
        "specialist": "Infectious Disease Specialist",
    },
    "Asthma": {
        "description": "A chronic respiratory condition causing airway inflammation.",
        "severity": "Moderate (can be severe)",
        "advice": "Use your prescribed inhaler. Avoid known triggers.",
        "do": ["Use prescribed inhalers", "Monitor peak flow"],
        "dont": ["Don't smoke", "Avoid known triggers"],
        "when_to_see_doctor": "If rescue inhaler is not working - call emergency services.",
        "specialist": "Pulmonologist / Allergist",
    },
    "Gastroenteritis": {
        "description": "Inflammation of the stomach and intestines.",
        "severity": "Mild-Moderate",
        "advice": "Oral rehydration therapy (ORS) is key.",
        "do": ["Drink ORS frequently", "Eat bland food (BRAT diet)"],
        "dont": ["Avoid dairy or fatty foods"],
        "when_to_see_doctor": "If vomiting/diarrhea lasts more than 48 hours.",
        "specialist": "General Physician / Gastroenterologist",
    },
    "Pneumonia": {
        "description": "A serious lung infection causing the air sacs to fill with fluid.",
        "severity": "High",
        "advice": "Requires medical evaluation and likely antibiotics.",
        "do": ["See a doctor immediately", "Take prescribed antibiotics"],
        "dont": ["Don't ignore chest pain", "Avoid smoking"],
        "when_to_see_doctor": "IMMEDIATELY if chest pain or difficulty breathing.",
        "specialist": "Pulmonologist / General Physician",
    },
    "Malaria": {
        "description": "A mosquito-borne parasitic disease causing cyclical fever.",
        "severity": "High",
        "advice": "Emergency medical treatment required.",
        "do": ["Seek hospital care urgently", "Use mosquito nets"],
        "dont": ["Never self-medicate", "Don't delay treatment"],
        "when_to_see_doctor": "IMMEDIATELY.",
        "specialist": "Infectious Disease Specialist / Emergency Medicine",
    },
    "Healthy": {
        "description": "No significant disease indicators detected.",
        "severity": "None",
        "advice": "Maintain your healthy lifestyle.",
        "do": ["Exercise 30 min/day", "Eat a balanced diet", "Sleep 7-9 hours"],
        "dont": ["Don't neglect routine check-ups", "Avoid smoking"],
        "when_to_see_doctor": "For routine annual check-ups.",
        "specialist": "General Physician (routine check-up)",
    },
}

MENTAL_INFO = {
    "Normal": {
        "description": "Your mental health indicators appear within a healthy range.",
        "severity": "Low",
        "summary": "You seem to be managing stress and daily life well.",
        "recommendations": ["Maintain regular sleep schedule", "Continue exercising", "Nurture social relationships"],
        "resources": ["Mindfulness apps (Headspace, Calm)", "Regular journaling"],
        "urgent": False,
    },
    "Mild": {
        "description": "You are showing mild signs of psychological stress.",
        "severity": "Mild",
        "summary": "Small changes can make a big difference.",
        "recommendations": ["Prioritize 7-8 hours of sleep", "Try light exercise", "Talk to a trusted friend"],
        "resources": ["CBT self-help workbooks", "Mindfulness apps"],
        "urgent": False,
    },
    "Moderate": {
        "description": "You are experiencing moderate levels of stress.",
        "severity": "Moderate",
        "summary": "Professional support is recommended.",
        "recommendations": ["Consult a counselor", "Establish a consistent sleep routine", "Exercise regularly"],
        "resources": ["Online therapy (BetterHelp, Talkspace)", "Mental health helplines"],
        "urgent": False,
    },
    "Severe": {
        "description": "You are showing signs of severe psychological distress.",
        "severity": "Severe",
        "summary": "Please seek professional mental health support immediately.",
        "recommendations": ["Contact a mental health professional immediately", "Reach out to a crisis helpline"],
        "resources": ["Crisis helpline: call your local emergency services", "Pakistan: Umang helpline 0317-4288665"],
        "urgent": True,
    },
}

DIET_DETAILS = {
    "_default": {
        "calories_range": "Consult a nutritionist for personalized calorie targets.",
        "protein_g": None, "carbs_g": None, "fat_g": None,
        "meal_frequency": "3 main meals + 2 snacks",
        "foods_to_eat": ["Whole grains", "Lean proteins", "Fruits & vegetables", "Healthy fats"],
        "foods_to_avoid": ["Processed foods", "Sugary drinks", "Trans fats"],
        "sample_day": {"breakfast": "Oats with banana and nuts", "lunch": "Grilled chicken with brown rice", "dinner": "Lentil soup", "snacks": "Greek yogurt"},
    },
    "Low Calorie Sedentary Plan": {
        "calories_range": "1200-1400 kcal/day",
        "protein_g": "80-100g", "carbs_g": "130-160g", "fat_g": "35-50g",
        "meal_frequency": "3 meals + 1 light snack",
        "foods_to_eat": ["Leafy greens", "Lean chicken/fish", "Lentils", "Low-GI fruits", "Eggs"],
        "foods_to_avoid": ["Fried foods", "White bread", "Sugary snacks", "Sodas"],
        "sample_day": {"breakfast": "2 boiled eggs + toast + green tea", "lunch": "Grilled fish + salad", "dinner": "Lentil soup + vegetables", "snacks": "Apple"},
    },
    "High Calorie Recovery Plan": {
        "calories_range": "2800-3200 kcal/day",
        "protein_g": "140-160g", "carbs_g": "350-400g", "fat_g": "80-100g",
        "meal_frequency": "5-6 meals/day",
        "foods_to_eat": ["Whole milk", "Nuts", "Chicken", "Rice", "Avocado"],
        "foods_to_avoid": ["Skipping meals"],
        "sample_day": {"breakfast": "Oatmeal with banana and peanut butter", "lunch": "Double rice + chicken curry", "dinner": "Beef with potatoes", "snacks": "Mixed nuts + protein shake"},
    },
    "Balanced Light Active Diet": {
        "calories_range": "1800-2200 kcal/day",
        "protein_g": "100-120g", "carbs_g": "220-260g", "fat_g": "55-70g",
        "meal_frequency": "3 meals + 2 snacks",
        "foods_to_eat": ["Brown rice", "Chicken breast", "Fish", "Vegetables", "Legumes"],
        "foods_to_avoid": ["Deep fried food", "Processed meats", "Excess sugar"],
        "sample_day": {"breakfast": "Whole wheat paratha + egg + tea", "lunch": "Grilled chicken + brown rice", "dinner": "Fish curry + roti", "snacks": "Fruit + yogurt"},
    },
    "Muscle Gain Plan": {
        "calories_range": "2500-3000 kcal/day",
        "protein_g": "150-180g", "carbs_g": "300-350g", "fat_g": "70-90g",
        "meal_frequency": "5 meals/day",
        "foods_to_eat": ["Chicken breast", "Eggs", "Tuna", "Brown rice", "Sweet potato"],
        "foods_to_avoid": ["Junk food", "Excessive alcohol"],
        "sample_day": {"breakfast": "6 egg whites + oats + banana", "lunch": "200g chicken + brown rice", "dinner": "Grilled beef + sweet potato", "snacks": "Protein shake"},
    },
}

def get_diet_details(plan_name):
    return DIET_DETAILS.get(plan_name, DIET_DETAILS["_default"])

def bmi_category(bmi):
    if bmi < 16.0:   return ("Severely Underweight", "red")
    elif bmi < 18.5: return ("Underweight", "orange")
    elif bmi < 25.0: return ("Normal Weight", "green")
    elif bmi < 30.0: return ("Overweight", "orange")
    elif bmi < 35.0: return ("Obese Class I", "red")
    elif bmi < 40.0: return ("Obese Class II", "red")
    else:            return ("Obese Class III (Morbid)", "darkred")

def ideal_weight_range(height_cm, gender="male"):
    h = height_cm / 100
    return round(18.5 * h * h, 1), round(24.9 * h * h, 1)

def calorie_needs(age, gender, height_cm, weight_kg, activity_level, goal):
    bmr = (10 * weight_kg + 6.25 * height_cm - 5 * age + 5) if gender == "male" \
          else (10 * weight_kg + 6.25 * height_cm - 5 * age - 161)
    factors = {"Sedentary": 1.2, "Light": 1.375, "Moderate": 1.55, "Active": 1.725}
    tdee = bmr * factors.get(activity_level, 1.375)
    target = tdee - 500 if goal == "lose" else tdee + 400 if goal == "gain" else tdee
    return {"bmr": round(bmr), "tdee": round(tdee), "target_calories": round(target)}


# ── DISEASE ENDPOINT ──────────────────────────────────────────────────────────
@app.route("/predict_disease", methods=["POST"])
def predict_disease():
    try:
        data = request.get_json(force=True)
        row  = {s: int(bool(data.get(s, 0))) for s in disease_symptoms}
        df   = pd.DataFrame([row])
        prediction = disease_model.predict(df)[0]
        probs      = disease_model.predict_proba(df)[0]
        classes    = disease_model.classes_
        top_idx    = np.argsort(probs)[-5:][::-1]
        top_predictions = [
            {"disease": str(classes[i]), "confidence": round(float(probs[i]) * 100, 1)}
            for i in top_idx if probs[i] > 0.01
        ]
        info = DISEASE_INFO.get(prediction, {
            "description": "Condition identified based on reported symptoms.",
            "severity": "Unknown", "advice": "Please consult a doctor.",
            "do": ["Consult a physician"], "dont": ["Don't self-medicate"],
            "when_to_see_doctor": "Consult a doctor promptly.", "specialist": "General Physician",
        })
        active_symptoms = [s.replace("_", " ").title() for s, v in row.items() if v == 1]
        symptom_count   = len(active_symptoms)
        risk_level = "High" if symptom_count >= 8 else "Medium" if symptom_count >= 4 else "Low"
        return jsonify({
            "success": True, "prediction": str(prediction),
            "confidence": round(float(max(probs)) * 100, 1),
            "top_predictions": top_predictions,
            "severity": info["severity"], "description": info["description"],
            "advice": info["advice"], "do_list": info["do"], "dont_list": info["dont"],
            "when_to_see_doctor": info["when_to_see_doctor"], "specialist": info["specialist"],
            "active_symptoms": active_symptoms, "symptom_count": symptom_count, "risk_level": risk_level,
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 400


# ── MENTAL HEALTH ENDPOINT ────────────────────────────────────────────────────
@app.route("/predict_mental", methods=["POST"])
def predict_mental():
    try:
        data = request.get_json(force=True)
        sleep_hours    = max(0,  min(float(data.get("sleep_hours",   6)), 12))
        stress_level   = max(1,  min(int(data.get("stress_level",    5)), 10))
        work_pressure  = max(1,  min(int(data.get("work_pressure",   5)), 10))
        social_support = max(1,  min(int(data.get("social_support",  5)), 10))
        exercise_days  = max(0,  min(int(data.get("exercise_days",   2)),  7))
        screen_time    = max(0,  min(float(data.get("screen_time",   6)), 20))
        anxiety_score  = max(1,  min(int(data.get("anxiety_score",   5)), 10))
        mood_score     = max(1,  min(int(data.get("mood_score",      5)), 10))
        df = pd.DataFrame([{
            "sleep_hours": sleep_hours, "stress_level": stress_level,
            "work_pressure": work_pressure, "social_support": social_support,
            "exercise_days": exercise_days, "screen_time": screen_time,
            "anxiety_score": anxiety_score, "mood_score": mood_score,
        }])
        prediction = mental_model.predict(df)[0]
        probs      = mental_model.predict_proba(df)[0]
        classes    = mental_model.classes_
        prob_dist  = {str(classes[i]): round(float(probs[i]) * 100, 1) for i in range(len(classes))}
        risk_factors = []
        if sleep_hours < 6:     risk_factors.append(f"Low sleep ({sleep_hours}h)")
        if stress_level >= 7:   risk_factors.append(f"High stress ({stress_level}/10)")
        if work_pressure >= 7:  risk_factors.append(f"High work pressure ({work_pressure}/10)")
        if social_support <= 3: risk_factors.append(f"Low social support ({social_support}/10)")
        if exercise_days <= 1:  risk_factors.append(f"Low physical activity ({exercise_days} days/week)")
        if anxiety_score >= 7:  risk_factors.append(f"High anxiety ({anxiety_score}/10)")
        if mood_score <= 3:     risk_factors.append(f"Low mood ({mood_score}/10)")
        if screen_time > 8:     risk_factors.append(f"Excessive screen time ({screen_time}h/day)")
        info = MENTAL_INFO.get(prediction, MENTAL_INFO["Normal"])
        return jsonify({
            "success": True, "prediction": str(prediction),
            "confidence": round(float(max(probs)) * 100, 1),
            "probability_distribution": prob_dist,
            "severity": info["severity"], "description": info["description"],
            "summary": info["summary"], "recommendations": info["recommendations"],
            "resources": info["resources"], "urgent": info["urgent"],
            "risk_factors": risk_factors,
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 400


# ── DIET ENDPOINT ─────────────────────────────────────────────────────────────
@app.route("/predict_diet", methods=["POST"])
def predict_diet():
    try:
        data           = request.get_json(force=True)
        age            = int(data.get("age", 25))
        gender         = str(data.get("gender", "male")).lower()
        height_cm      = float(data.get("height", 170))
        weight_kg      = float(data.get("weight", 70))
        activity_level = str(data.get("activity_level", "Moderate")).strip().title()
        goal           = str(data.get("goal", "maintain")).lower()
        if gender not in ["male", "female"]: gender = "male"
        if activity_level not in ["Sedentary", "Light", "Moderate", "Active"]: activity_level = "Moderate"
        if goal not in ["lose", "maintain", "gain"]: goal = "maintain"
        bmi = round(weight_kg / ((height_cm / 100) ** 2), 1)
        bmi_cat, bmi_color = bmi_category(bmi)
        iw_low, iw_high    = ideal_weight_range(height_cm, gender)
        cals               = calorie_needs(age, gender, height_cm, weight_kg, activity_level, goal)
        gender_enc_val   = int(gender_enc.transform([gender])[0])
        activity_enc_val = int(activity_enc.transform([[activity_level]])[0][0])
        goal_enc_val     = int(goal_enc.transform([goal])[0])
        df = pd.DataFrame([{
            "age": age, "gender_enc": gender_enc_val, "bmi": bmi,
            "activity_enc": activity_enc_val, "goal_enc": goal_enc_val,
        }])
        prediction = diet_model.predict(df)[0]
        probs      = diet_model.predict_proba(df)[0]
        details    = get_diet_details(prediction)
        if goal == "lose":
            weight_diff    = round(weight_kg - iw_high, 1)
            weight_message = f"You need to lose approximately {weight_diff} kg to reach healthy weight."
        elif goal == "gain":
            weight_diff    = round(iw_low - weight_kg, 1)
            weight_message = f"You need to gain approximately {max(weight_diff, 0)} kg to reach healthy weight."
        else:
            weight_message = "Aim to maintain your current weight within the healthy range."
        return jsonify({
            "success": True, "plan": str(prediction),
            "confidence": round(float(max(probs)) * 100, 1),
            "bmi": bmi, "bmi_category": bmi_cat, "bmi_color": bmi_color,
            "ideal_weight_range_kg": {"min": iw_low, "max": iw_high},
            "weight_message": weight_message, "calorie_targets": cals,
            "calories_range": details.get("calories_range"),
            "macros": {"protein_g": details.get("protein_g"), "carbs_g": details.get("carbs_g"), "fat_g": details.get("fat_g")},
            "meal_frequency": details.get("meal_frequency"),
            "foods_to_eat": details.get("foods_to_eat", []),
            "foods_to_avoid": details.get("foods_to_avoid", []),
            "sample_day": details.get("sample_day", {}),
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 400


# ── HEALTH CHECK ──────────────────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "models": ["disease", "mental", "diet"]})


# ── RUN ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
