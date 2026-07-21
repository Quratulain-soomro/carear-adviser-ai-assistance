import tkinter as tk
from tkinter import ttk, messagebox
import threading
import requests
import json
import os
import pyttsx3
import speech_recognition as sr
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

print("All imports done! Opening GUI...")

# ---------- App Configuration ----------
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:1b"
CSV_FILE = "pakistan_jobs_salary_dataset.csv"

# ---------- Theme Colors & Fonts ----------
MAIN_BG     = "#0A192F"
WIDGET_BG   = "#112240"
TEXT_COLOR  = "#CCD6F6"
USER_COLOR  = "#64FFDA"
ASSIST_COLOR= "#E6F1FF"
BTN_COLOR   = "#023E8A"
BTN_HOVER   = "#0077B6"
VOICE_BTN   = "#0096C7"
ML_BTN_COLOR= "#6A040F"
ML_BTN_HOVER= "#9D0208"
CP_BTN_COLOR= "#1B4332"
CP_BTN_HOVER= "#2D6A4F"
HIGHLIGHT   = "#FFD166"

APP_FONT   = ("Segoe UI", 11)
TITLE_FONT = ("Segoe UI", 18, "bold")
BTN_FONT   = ("Segoe UI", 10, "bold")

# ==========================================
# SLOT-FILLING STATE MACHINES
# ==========================================

SLOTS = ["skills", "experience", "education", "job_title", "location", "salary"]

QUESTIONS = {
    "skills":     "💡 What are your skills? (e.g. Python, SQL, Excel)",
    "experience": "📊 What's your experience level?\n   Type one of: Entry-Level / Mid-Level / Senior / Executive",
    "education":  "🎓 What's your highest education?\n   Type one of: Bachelors / Masters / PhD / Diploma",
    "job_title":  "🎯 Which job title are you targeting? (e.g. Data Scientist)",
    "location":   "📍 Which city are you targeting? (e.g. Lahore, Karachi, Islamabad)",
    "salary":     "💰 What's your expected monthly salary in PKR? (e.g. 150000)",
}

VALID_OPTIONS = {
    "experience": ["Entry-Level", "Mid-Level", "Senior", "Executive"],
    "education":  ["Bachelors", "Masters", "PhD", "Diploma"],
}

CP_SLOTS = ["cp_skills", "cp_experience", "cp_education"]

CP_QUESTIONS = {
    "cp_skills":     "💡 Tell me your current skills (comma-separated, e.g. Python, SQL, Excel):",
    "cp_experience": "📊 What is your current experience level?\n   Type one of: Entry-Level / Mid-Level / Senior / Executive",
    "cp_education":  "🎓 What is your highest education?\n   Type one of: Bachelors / Masters / PhD / Diploma",
}

CP_VALID_OPTIONS = {
    "cp_experience": ["Entry-Level", "Mid-Level", "Senior", "Executive"],
    "cp_education":  ["Bachelors", "Masters", "PhD", "Diploma"],
}

session = {
    "active":       False,
    "mode":         None,
    "current_slot": None,
    "data":         {}
}

# ==========================================
# CAREER PATH ENGINE
# ==========================================

JOB_SKILL_MAP = {
    "Data Scientist":            ["Python", "Machine Learning", "SQL", "Pandas", "TensorFlow"],
    "Machine Learning Engineer": ["Python", "Machine Learning", "TensorFlow", "AWS", "Pandas"],
    "Data Analyst":              ["Python", "SQL", "Excel", "Pandas", "Power BI"],
    "Software Engineer":         ["Python", "Java", "C++", "Git", "SQL"],
    "Web Developer":             ["HTML", "CSS", "JavaScript", "React", "Node.js", "Python"],
    "UI/UX Designer":            ["Figma", "Adobe XD", "HTML", "CSS", "User Research"],
    "Project Manager":           ["Agile", "Scrum", "Leadership", "Communication", "MS Project", "Excel"],
}

EXPERIENCE_ORDER = ["Entry-Level", "Mid-Level", "Senior", "Executive"]


def analyze_career_paths(user_skills_raw, user_exp, user_edu):
    user_skills = [s.strip().lower() for s in user_skills_raw.split(",")]
    results = []

    try:
        df = pd.read_csv(CSV_FILE).dropna()
    except Exception:
        df = None

    for job, required_skills in JOB_SKILL_MAP.items():
        req_lower = [s.lower() for s in required_skills]
        matched   = [s for s in req_lower if s in user_skills]
        missing   = [s for s in required_skills if s.lower() not in user_skills]
        match_pct = len(matched) / len(req_lower) if req_lower else 0

        exp_idx  = EXPERIENCE_ORDER.index(user_exp) if user_exp in EXPERIENCE_ORDER else 0
        next_exp = EXPERIENCE_ORDER[min(exp_idx + 1, len(EXPERIENCE_ORDER) - 1)]

        salary_range = "N/A"
        if df is not None:
            job_df = df[df["Job_Title"].str.lower() == job.lower()]
            if not job_df.empty:
                lo = int(job_df["Salary_PKR"].quantile(0.25))
                hi = int(job_df["Salary_PKR"].quantile(0.75))
                salary_range = f"PKR {lo:,} – {hi:,} / month"

        results.append({
            "job":          job,
            "match_pct":    match_pct,
            "matched":      [s.title() for s in matched],
            "missing":      missing,
            "next_exp":     next_exp,
            "current_exp":  user_exp,
            "salary_range": salary_range,
        })

    results.sort(key=lambda x: (-x["match_pct"], x["job"]))
    return results


def format_career_path_report(results, user_exp):
    lines = []
    lines.append("━" * 50)
    lines.append("🗺️  YOUR CAREER PATH RECOMMENDATIONS")
    lines.append("━" * 50)

    top3   = [r for r in results if r["match_pct"] >= 0.4][:3]
    others = [r for r in results if r not in top3]
    if not top3:
        top3   = results[:3]
        others = results[3:]

    for i, r in enumerate(top3, 1):
        bar_filled = int(r["match_pct"] * 10)
        bar        = "█" * bar_filled + "░" * (10 - bar_filled)
        pct_str    = f"{r['match_pct']*100:.0f}%"
        medal      = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"

        lines.append(f"\n{medal}  #{i}  {r['job']}")
        lines.append(f"   Skill Match: [{bar}] {pct_str}")
        lines.append(f"   💰 Salary Range: {r['salary_range']}")

        if r["matched"]:
            lines.append(f"   ✅ Skills you already have: {', '.join(r['matched'])}")
        if r["missing"]:
            lines.append(f"   📚 Skills to learn next: {', '.join(r['missing'][:4])}")

        exp_idx = EXPERIENCE_ORDER.index(user_exp) if user_exp in EXPERIENCE_ORDER else 0
        if exp_idx < len(EXPERIENCE_ORDER) - 1:
            lines.append(f"   🚀 Career Step: {user_exp}  →  {r['next_exp']}")

    if others:
        other_names = ", ".join(r["job"] for r in others[:3])
        lines.append(f"\n💡 Other possible paths: {other_names}")

    lines.append("\n" + "━" * 50)
    lines.append("Type any question to get more details!")
    lines.append("━" * 50)
    return "\n".join(lines)


# ==========================================
# VOICE OUTPUT
# ==========================================
def speak(text):
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 170)
        engine.setProperty('volume', 1.0)
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    except Exception as e:
        print("Speech error:", e)


# ==========================================
# SPEECH RECOGNITION
# ==========================================
def listen():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        status_label.config(text="Listening...", fg=USER_COLOR)
        root.update()
        try:
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio = recognizer.listen(source)
            text  = recognizer.recognize_google(audio)
            output_text.insert(tk.END, "You (Voice): " + text + "\n", "user")
            if session["active"]:
                handle_slot_input(text)
                return
            status_label.config(text="Thinking...", fg=USER_COLOR)
            response = generate_response(text, output_text)
            output_text.insert(tk.END, "\n\n")
            speak(response)
        except sr.UnknownValueError:
            speak("Sorry, I did not understand.")
        except sr.RequestError:
            speak("Network error.")
    status_label.config(text="Idle", fg=TEXT_COLOR)
    output_text.see(tk.END)


def start_listening():
    threading.Thread(target=listen, daemon=True).start()


# ==========================================
# OLLAMA RESPONSE
# ==========================================
def generate_response(prompt_text, text_widget, is_ml_context=False):
    try:
        system_instruction = "Answer concisely in 1-2 sentences: "
        if is_ml_context:
            system_instruction = (
                "You are a Career Advisor. Based on this Machine Learning prediction, "
                "give 1 short sentence of encouraging advice: "
            )
        payload = {
            "model":  MODEL_NAME,
            "prompt": system_instruction + prompt_text,
            "stream": True
        }
        response = requests.post(OLLAMA_URL, json=payload, stream=True, timeout=90)
        response.raise_for_status()

        full_message = ""
        text_widget.insert(tk.END, "Assistant: ", "assistant")
        for line in response.iter_lines():
            if line:
                chunk = json.loads(line.decode("utf-8"))
                token = chunk.get("response", "")
                full_message += token
                text_widget.insert(tk.END, token, "assistant")
                text_widget.see(tk.END)
                root.update_idletasks()
                if chunk.get("done"):
                    break
        return full_message
    except Exception as e:
        error_msg = f"\nOllama Error: {str(e)}"
        text_widget.insert(tk.END, error_msg, "assistant")
        return ""


# ==========================================
# SHARED SLOT HELPER
# ==========================================
def ask_next_slot():
    slot     = session["current_slot"]
    mode     = session["mode"]
    question = CP_QUESTIONS[slot] if mode == "career_path" else QUESTIONS[slot]
    output_text.insert(tk.END, f"Assistant: {question}\n\n", "assistant")
    output_text.see(tk.END)


# ==========================================
# JOB READINESS FLOW
# ==========================================
def start_ml_session():
    session["active"]       = True
    session["mode"]         = "readiness"
    session["current_slot"] = SLOTS[0]
    session["data"]         = {}
    output_text.insert(
        tk.END,
        "Assistant: 👋 Let's assess your job readiness! I'll ask you a few quick questions.\n\n",
        "assistant"
    )
    ask_next_slot()


def handle_readiness_input(user_text):
    slot  = session["current_slot"]
    value = user_text.strip()

    if slot == "salary":
        if not value.isdigit():
            output_text.insert(tk.END, "Assistant: ⚠️  Please enter a numeric salary only (e.g. 150000)\n\n", "assistant")
            output_text.see(tk.END)
            return

    if slot in VALID_OPTIONS:
        matched = next((opt for opt in VALID_OPTIONS[slot] if opt.lower() == value.lower()), None)
        if not matched:
            choices = " / ".join(VALID_OPTIONS[slot])
            output_text.insert(tk.END, f"Assistant: ⚠️  Please choose one of: {choices}\n\n", "assistant")
            output_text.see(tk.END)
            return
        value = matched

    session["data"][slot] = value
    output_text.insert(tk.END, "Assistant: ✅ Got it!\n\n", "assistant")
    output_text.see(tk.END)

    idx = SLOTS.index(slot)
    if idx + 1 < len(SLOTS):
        session["current_slot"] = SLOTS[idx + 1]
        ask_next_slot()
    else:
        session["active"] = False
        finalize_assessment()


def finalize_assessment():
    d = session["data"]
    output_text.insert(tk.END, f"Assistant: 🚀 Perfect! Running ML assessment for '{d['job_title']}' in {d['location']}...\n\n", "assistant")
    output_text.see(tk.END)

    def run():
        status_label.config(text="Training ML Models...", fg=HIGHLIGHT)
        result = run_ml_pipeline(d["skills"], d["experience"], d["education"], d["job_title"], d["location"], d["salary"])
        output_text.insert(tk.END, f"System: {result}\n\n", "assistant")
        output_text.see(tk.END)
        status_label.config(text="Asking Assistant...", fg=USER_COLOR)
        ai_response = generate_response(
            f"The user wants to be a {d['job_title']}. The ML model predicted: {result}.",
            output_text, is_ml_context=True
        )
        output_text.insert(tk.END, "\n\n")
        output_text.see(tk.END)
        status_label.config(text="Idle", fg=TEXT_COLOR)
        if ai_response:
            speak(ai_response)

    threading.Thread(target=run, daemon=True).start()


# ==========================================
# CAREER PATH FLOW
# ==========================================
def start_career_path_session():
    session["active"]       = True
    session["mode"]         = "career_path"
    session["current_slot"] = CP_SLOTS[0]
    session["data"]         = {}
    output_text.insert(
        tk.END,
        "Assistant: 🗺️  Welcome to Career Path Advisor!\n"
        "I'll analyse your skills and suggest the best career paths for you.\n"
        "Just 3 quick questions!\n\n",
        "assistant"
    )
    ask_next_slot()


def handle_career_path_input(user_text):
    slot  = session["current_slot"]
    value = user_text.strip()

    if slot in CP_VALID_OPTIONS:
        matched = next((opt for opt in CP_VALID_OPTIONS[slot] if opt.lower() == value.lower()), None)
        if not matched:
            choices = " / ".join(CP_VALID_OPTIONS[slot])
            output_text.insert(tk.END, f"Assistant: ⚠️  Please choose one of: {choices}\n\n", "assistant")
            output_text.see(tk.END)
            return
        value = matched

    session["data"][slot] = value
    output_text.insert(tk.END, "Assistant: ✅ Got it!\n\n", "assistant")
    output_text.see(tk.END)

    idx = CP_SLOTS.index(slot)
    if idx + 1 < len(CP_SLOTS):
        session["current_slot"] = CP_SLOTS[idx + 1]
        ask_next_slot()
    else:
        session["active"] = False
        finalize_career_path()


def finalize_career_path():
    d = session["data"]
    output_text.insert(tk.END, "Assistant: 🔍 Analysing your skills and building your career map...\n\n", "assistant")
    output_text.see(tk.END)

    def run():
        status_label.config(text="Analysing career paths...", fg=HIGHLIGHT)
        results = analyze_career_paths(d["cp_skills"], d["cp_experience"], d["cp_education"])
        report  = format_career_path_report(results, d["cp_experience"])
        output_text.insert(tk.END, f"Assistant:\n{report}\n\n", "assistant")
        output_text.see(tk.END)

        top_job  = results[0]["job"] if results else "a suitable career"
        top_miss = ", ".join(results[0]["missing"][:3]) if results and results[0]["missing"] else "none"
        prompt   = (
            f"The user has skills: {d['cp_skills']} and is at {d['cp_experience']} level. "
            f"Their best career match is {top_job}. "
            f"Key skills they are missing: {top_miss}. "
            "Give them one short motivational tip to reach that career goal."
        )
        status_label.config(text="Getting personalised tip...", fg=USER_COLOR)
        ai_response = generate_response(prompt, output_text, is_ml_context=True)
        output_text.insert(tk.END, "\n\n")
        output_text.see(tk.END)
        status_label.config(text="Idle", fg=TEXT_COLOR)
        if ai_response:
            speak(ai_response)

    threading.Thread(target=run, daemon=True).start()


# ==========================================
# UNIFIED SLOT HANDLER
# ==========================================
def handle_slot_input(user_text):
    if session["mode"] == "career_path":
        handle_career_path_input(user_text)
    else:
        handle_readiness_input(user_text)


# ==========================================
# TEXT CHAT INPUT
# ==========================================
def process_text(event=None):
    user_text = input_field.get()
    if not user_text.strip():
        return

    output_text.insert(tk.END, "You: " + user_text + "\n", "user")
    input_field.delete(0, tk.END)

    if session["active"]:
        handle_slot_input(user_text)
        return

    if user_text.strip().lower() in ["cancel", "stop", "quit", "exit"]:
        session["active"] = False
        session["data"]   = {}
        output_text.insert(tk.END, "Assistant: Assessment cancelled. Feel free to ask me anything!\n\n", "assistant")
        return

    def run():
        status_label.config(text="Thinking...", fg=USER_COLOR)
        full_response = generate_response(user_text, output_text)
        output_text.insert(tk.END, "\n\n")
        status_label.config(text="Idle", fg=TEXT_COLOR)
        if full_response:
            speak(full_response)

    threading.Thread(target=run, daemon=True).start()


# ==========================================
# MACHINE LEARNING PIPELINE
# ==========================================
def run_ml_pipeline(u_skills, u_exp, u_edu, target_title, target_loc, target_sal):
    try:
        if not os.path.exists(CSV_FILE):
            return "Error: Dataset CSV file not found."

        df = pd.read_csv(CSV_FILE).dropna()
        user_skills_list = [s.strip().lower() for s in u_skills.split(",")]

        def determine_readiness(row):
            req_skills = [skill.strip().lower() for skill in str(row["Required_Skills"]).split(",")]
            matches    = sum(1 for skill in req_skills if skill in user_skills_list)
            match_pct  = matches / len(req_skills) if req_skills else 0
            if u_exp in ["Entry-Level", "Mid-Level"] and row["Experience_Level"] == "Executive":
                return 0
            return 1 if match_pct >= 0.50 else 0

        df["Job_Readiness"] = df.apply(determine_readiness, axis=1)

        if df["Job_Readiness"].nunique() < 2:
            return "Error: Based on these skills, the dataset yielded only 1 class. Try adding more skills."

        target_row = pd.DataFrame([{
            "Job_Title": target_title, "Location": target_loc,
            "Experience_Level": u_exp, "Education": u_edu, "Salary_PKR": int(target_sal)
        }])

        X        = df[["Job_Title", "Location", "Experience_Level", "Education", "Salary_PKR"]]
        y        = df["Job_Readiness"]
        combined = pd.concat([X, target_row], ignore_index=True)
        combined_encoded = pd.get_dummies(combined, drop_first=True)
        combined_encoded.columns = combined_encoded.columns.str.replace(r"[ /,-]", "_", regex=True)

        X_encoded      = combined_encoded.iloc[:-1]
        target_encoded = combined_encoded.iloc[-1:]

        X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)

        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Random Forest":       RandomForestClassifier(n_estimators=50, random_state=42),
            "XGBoost":             XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42),
        }

        best_model, best_f1 = None, 0
        for name, model in models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            f1     = f1_score(y_test, y_pred, zero_division=0)
            if f1 > best_f1:
                best_f1, best_model = f1, model

        joblib.dump(best_model, "best_job_readiness_model.pkl")
        joblib.dump(list(X_encoded.columns), "model_features.pkl")

        prediction = best_model.predict(target_encoded)[0]
        result_str  = f"🚀 ML Training Complete! Best Model: {type(best_model).__name__} (F1: {best_f1:.2f})\n"
        result_str += f"Prediction: You are {'READY ✅' if prediction == 1 else 'NOT READY ❌'} for the {target_title} role."
        return result_str

    except Exception as e:
        return f"ML Error: {str(e)}"


# ==========================================
# ON CLOSE
# ==========================================
def on_closing():
    root.destroy()
    os._exit(0)


# ==========================================
# GUI LAYOUT
# ==========================================
root = tk.Tk()
root.title("🎓 Career Advisor AI")

screen_width  = root.winfo_screenwidth()
screen_height = root.winfo_screenheight()
window_width  = 600
window_height = 720
if window_height > (screen_height - 80):
    window_height = screen_height - 80

x_coordinate = int((screen_width  / 2) - (window_width  / 2))
y_coordinate  = int((screen_height / 2) - (window_height / 2)) - 40
root.geometry(f"{window_width}x{window_height}+{x_coordinate}+{y_coordinate}")
root.configure(bg=MAIN_BG)
root.protocol("WM_DELETE_WINDOW", on_closing)

# Title
tk.Label(root, text="🎓 Career Advisor AI", bg=MAIN_BG, fg=ASSIST_COLOR, font=TITLE_FONT).pack(pady=12)
tk.Label(root, text="Job Readiness  •  Career Path Suggestions  •  AI Chat",
         bg=MAIN_BG, fg=TEXT_COLOR, font=("Segoe UI", 9, "italic")).pack()

# Chat output
output_text = tk.Text(
    root, height=20, bg=WIDGET_BG, fg=TEXT_COLOR,
    insertbackground=TEXT_COLOR, font=APP_FONT, bd=0, padx=15, pady=15, wrap="word"
)
output_text.pack(padx=25, pady=10, fill="both", expand=True)
output_text.tag_config("user",      foreground=USER_COLOR,   font=("Segoe UI", 11, "bold"))
output_text.tag_config("assistant", foreground=ASSIST_COLOR)

# Welcome message
output_text.insert(
    tk.END,
    "Assistant: 👋 Hello! I'm your Career Advisor AI.\n\n"
    "I can help you in two ways:\n"
    "  📝  ML ASSESS   — Check if you're ready for a specific job role.\n"
    "  🗺️  CAREER PATH — Get personalised career path suggestions\n"
    "                    based on your current skills.\n\n"
    "You can also chat with me about careers, skills, or jobs!\n"
    "Type 'cancel' at any time to stop an assessment.\n\n",
    "assistant"
)

# Input
input_field = tk.Entry(
    root, width=48, bg=WIDGET_BG, fg=TEXT_COLOR,
    insertbackground=TEXT_COLOR, font=APP_FONT, bd=0, justify="center"
)
input_field.pack(pady=8, ipady=8)
root.bind("<Return>", process_text)

# Buttons
btn_frame = tk.Frame(root, bg=MAIN_BG)
btn_frame.pack(pady=8)

tk.Button(btn_frame, text="SEND",          command=process_text,              bg=BTN_COLOR,    fg="white", font=BTN_FONT, cursor="hand2", width=9 ).grid(row=0, column=0, padx=4)
tk.Button(btn_frame, text="🎤 SPEAK",      command=start_listening,           bg=VOICE_BTN,    fg="white", font=BTN_FONT, cursor="hand2", width=10).grid(row=0, column=1, padx=4)
tk.Button(btn_frame, text="📝 ML ASSESS",  command=start_ml_session,          bg=ML_BTN_COLOR, fg="white", font=BTN_FONT, cursor="hand2", width=12).grid(row=0, column=2, padx=4)
tk.Button(btn_frame, text="🗺️ CAREER PATH",command=start_career_path_session, bg=CP_BTN_COLOR, fg="white", font=BTN_FONT, cursor="hand2", width=14).grid(row=0, column=3, padx=4)

status_label = tk.Label(root, text="Idle", bg=MAIN_BG, fg=TEXT_COLOR, font=("Segoe UI", 10, "italic"))
status_label.pack(pady=4)

style = ttk.Style()
style.theme_use("clam")
style.configure("TCombobox", fieldbackground=WIDGET_BG, background=MAIN_BG, foreground="white")

root.mainloop()
