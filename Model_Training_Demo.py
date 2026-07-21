# ==========================================
# STEP 1: Import Required Libraries
# ==========================================
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

# ==========================================
# STEP 2: Load the Data
# ==========================================
df = pd.read_csv('pakistan_jobs_salary_dataset.csv')
df = df.dropna()

# ==========================================
# STEP 3: Create Target Variable (Advanced Threshold Logic)
# ==========================================
# Let's define a mock Candidate Profile
candidate_skills = ['Python', 'SQL', 'Pandas', 'Machine Learning']
candidate_experience_level = 'Mid-Level'

# Helper function to calculate if a candidate is "Ready"
def determine_readiness(row):
    # 1. Skill Matching Threshold
    # Split the job's required skills into a list: ['Python', 'SQL', 'AWS']
    req_skills = [skill.strip() for skill in str(row['Required_Skills']).split(',')]
    
    # Count how many required skills the candidate has
    matches = sum(1 for skill in req_skills if skill in candidate_skills)
    
    # Calculate percentage (e.g., 2 matches out of 4 required = 0.50)
    match_percentage = matches / len(req_skills) if len(req_skills) > 0 else 0
    
    # 2. Experience Check (Optional but realistic)
    # A mid-level candidate shouldn't be "ready" for an Executive role
    job_exp = row['Experience_Level']
    if candidate_experience_level in ['Entry-Level', 'Mid-Level'] and job_exp == 'Executive':
        return 0 # Not ready because of experience gap
    
    # 3. Final Decision based on 50% Skill Threshold
    if match_percentage >= 0.50:
        return 1  # Ready!
    else:
        return 0  # Not Ready!

# Apply the logic to create our Target Variable
df['Job_Readiness'] = df.apply(determine_readiness, axis=1)

print("Target Variable Distribution (0 = Not Ready, 1 = Ready):")
print(df['Job_Readiness'].value_counts())
print("-" * 50)

# ==========================================
# STEP 4: Feature Engineering
# ==========================================
# We drop 'Required_Skills' because we used it to calculate the answer. 
# We want the ML model to find patterns in Title, Location, Education, etc.
X = df[['Job_Title', 'Location', 'Experience_Level', 'Education', 'Salary_PKR']]
y = df['Job_Readiness']

# Convert Categorical text (like "Bachelors", "Lahore") into binary numbers (0s and 1s)
X_encoded = pd.get_dummies(X, drop_first=True)

# Clean column names for XGBoost (it hates spaces and symbols like /)
X_encoded.columns = X_encoded.columns.str.replace(r'[ /,-]', '_', regex=True)

# ==========================================
# STEP 5: Train-Test Split
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)

# ==========================================
# STEP 6 & 7: Train and Evaluate Models
# ==========================================
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(eval_metric='logloss', random_state=42)
}

best_model = None
best_f1 = 0

print("Evaluating Models...\n")

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    print(f"--- {name} ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}\n")
    
    if f1 > best_f1:
        best_f1 = f1
        best_model = model

print("-" * 50)
print(f"Best Model Selected: {type(best_model).__name__} with F1: {best_f1:.4f}")

# ==========================================
# STEP 8: Export the Best Model & Encoders
# ==========================================
joblib.dump(best_model, 'best_job_readiness_model.pkl')
joblib.dump(list(X_encoded.columns), 'model_features.pkl')

print("Model and Features successfully exported as .pkl files!")