# ===============================
# 1️⃣ Import Libraries
# ===============================
import gradio as gr
import joblib
import numpy as np
import sqlite3
import hashlib

# ===============================
# 2️⃣ Load Model & Scaler
# ===============================
model = joblib.load("diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")

# ===============================
# 3️⃣ SQLite Database Setup
# ===============================
conn = sqlite3.connect("users.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE,
    password TEXT
)
""")
conn.commit()

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

# Add default user if not exists
cursor.execute("SELECT * FROM users WHERE username=?", ("admin",))
if cursor.fetchone() is None:
    with conn:
        cursor.execute("INSERT INTO users (username, password) VALUES (?, ?)",
                       ("admin", hash_password("admin123")))

# ===============================
# 4️⃣ Authentication Functions
# ===============================
def register_user(username, password):
    try:
        with conn:
            cursor.execute("INSERT INTO users (username, password) VALUES (?, ?)",
                           (username, hash_password(password)))
        return "✅ Registration Successful!"
    except sqlite3.IntegrityError:
        return "❌ Username already exists!"

def login_user(username, password, state):
    cursor.execute("SELECT password FROM users WHERE username=?", (username,))
    result = cursor.fetchone()
    if result and result[0] == hash_password(password):
        state['logged_in'] = True
        state['username'] = username
        return f"✅ Welcome {username}!", state
    else:
        state['logged_in'] = False
        return "❌ Invalid Username or Password", state

# ===============================
# 5️⃣ Prediction Function with Recommendation
# ===============================
feature_names = ['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin',
                 'BMI','DiabetesPedigreeFunction','Age']

def predict_diabetes(state, *args):
    if not state['logged_in']:
        return "⚠️ You must login first to predict!"
    
    try:
        data = np.array(args, dtype=float).reshape(1, -1)
        data_scaled = scaler.transform(data)
        prob = model.predict_proba(data_scaled)[0][1]

        if prob >= 0.6:
            risk_text = "HIGH Risk of Diabetes"
            color = "red"
            recommendation = (
                "- Consult a doctor immediately.\n"
                "- Follow a strict diet plan.\n"
                "- Regular exercise and blood sugar monitoring."
            )
        elif prob >= 0.3:
            risk_text = "Moderate Risk of Diabetes"
            color = "orange"
            recommendation = (
                "- Monitor your sugar levels regularly.\n"
                "- Maintain a healthy diet.\n"
                "- Exercise regularly."
            )
        else:
            risk_text = "Low Risk of Diabetes"
            color = "green"
            recommendation = "- Maintain a healthy lifestyle.\n- Regular checkups recommended."
        
        result_md = f"""
### 📊 Prediction Result
**Probability:** {prob:.2f}  
**Risk:** <span style='color:{color}'>{risk_text}</span>

**Recommendations:**  
{recommendation}
"""
        return result_md
    except Exception as e:
        return f"⚠️ Error: {str(e)}"

# ===============================
# 6️⃣ Gradio Interface
# ===============================
css_style = """
body {background-color: #e6f2ff;}  /* soft elegant light blue */
h1 {color: #1a1a1a;}  /* dark heading for contrast */
.gr-button {background-color: #4CAF50; color: white;}
.gr-button-secondary {background-color: #008CBA; color: white;}
.gr-textbox, .gr-number {background-color: #ffffff; border-radius: 5px;}
"""

with gr.Blocks(css=css_style) as demo:
    state = gr.State(value={'logged_in': False, 'username': ''})
    gr.Markdown("<h1 style='color:#003366; text-align:center;'>Welcome to Diabetes Predictor</h1>", elem_id="main_heading")

    with gr.Row():
        # ---------- Left Column: Login/Register ----------
        with gr.Column(scale=1):
            gr.Markdown("### 🔑 Login / 📝 Register")
            login_user_box = gr.Textbox(label="Username")
            login_pass_box = gr.Textbox(label="Password", type="password")
            login_btn = gr.Button("Login", variant="primary")
            login_status = gr.Textbox(label="Status", interactive=False)

            gr.Markdown("### Register")
            reg_user_box = gr.Textbox(label="Username")
            reg_pass_box = gr.Textbox(label="Password", type="password")
            reg_btn = gr.Button("Register", variant="secondary")
            reg_status = gr.Textbox(label="Status", interactive=False)

        # ---------- Right Column: Prediction ----------
        with gr.Column(scale=2):
            welcome_text = gr.Markdown("### 👋 Welcome! Please login to predict.")
            input_boxes = [gr.Number(label=feat) for feat in feature_names]
            predict_btn = gr.Button("Predict", variant="primary")
            predict_output = gr.Markdown(label="Prediction Result")

    # ---------- Button Actions ----------
    def handle_login(u, p, s):
        msg, updated_state = login_user(u, p, s)
        if updated_state['logged_in']:
            welcome_text.value = f"### 👋 Welcome, {updated_state['username']}! You can now predict."
        return msg, updated_state

    login_btn.click(handle_login, inputs=[login_user_box, login_pass_box, state],
                    outputs=[login_status, state])
    reg_btn.click(register_user, inputs=[reg_user_box, reg_pass_box], outputs=[reg_status])
    predict_btn.click(predict_diabetes, inputs=[state] + input_boxes, outputs=[predict_output])

# ===============================
# 7️⃣ Launch App
# ===============================
demo.launch(share=True)
