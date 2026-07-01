import os
import pickle
import numpy as np
from PIL import Image
from datetime import datetime
from flask import (Flask, render_template, request, redirect, url_for,
                   flash, send_file)
from flask_login import (LoginManager, login_user, logout_user,
                         login_required, current_user)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from models import db, User, Prediction
from fpdf import FPDF
import tensorflow as tf

# ------------------------------
# App config
# ------------------------------
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-change-this'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

db.init_app(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# ------------------------------
# Load the trained model
# ------------------------------
model = tf.keras.models.load_model('brain_tumor_model.h5')
with open('class_indices.pkl', 'rb') as f:
    class_indices = pickle.load(f)
idx_to_class = {v: k for k, v in class_indices.items()}

# ------------------------------
# Medical information
# ------------------------------
tumor_info = {
    'glioma_tumor': {
        "description": "Glioma arises from glial cells. It can be malignant and may grow quickly.",
        "symptoms": "Headaches, seizures, nausea, weakness, vision problems.",
        "treatment": "Surgery, radiation therapy, chemotherapy.",
        "precautions": "Avoid unnecessary radiation exposure, healthy diet, regular neurological follow-ups."
    },
    'meningioma_tumor': {
        "description": "Meningioma originates in the meninges (brain lining). Usually benign.",
        "symptoms": "Vision changes, headaches, hearing loss, memory issues, seizures.",
        "treatment": "Surgery (often curative), radiation for inoperable cases.",
        "precautions": "Manage stress, control blood pressure, avoid head trauma."
    },
    'pituitary_tumor': {
        "description": "Pituitary tumors affect the master gland, often causing hormonal imbalances.",
        "symptoms": "Hormonal disturbances, vision problems, headaches, fatigue.",
        "treatment": "Medication, transsphenoidal surgery, radiation.",
        "precautions": "Monitor hormone levels, regular MRI scans, avoid stress."
    },
    'no_tumor': {
        "description": "No abnormal growth detected. MRI appears normal.",
        "symptoms": "None",
        "treatment": "Not required.",
        "precautions": "Maintain a healthy lifestyle, regular exercise, balanced diet."
    }
}

# ------------------------------
# User loader
# ------------------------------
@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ------------------------------
# Helper functions
# ------------------------------
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def predict_image(image_path):
    img = Image.open(image_path).convert('RGB').resize((150, 150))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    probs = model.predict(img_array)[0]
    pred_idx = np.argmax(probs)
    pred_class = idx_to_class[pred_idx]
    confidence = probs[pred_idx] * 100
    return pred_class, confidence, probs

def generate_pdf_report(prediction):
    """Generate a PDF report with a clean confidence bar (no chart)."""
    pdf = FPDF()
    pdf.add_page()

    # Header
    pdf.set_fill_color(14, 165, 233)   # light blue
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Arial", 'B', 18)
    pdf.cell(0, 12, "Brain Tumor Detection Report", ln=True, align='C', fill=True)
    pdf.ln(8)

    # Patient info
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Arial", 'B', 11)
    pdf.cell(0, 8, f"Patient: {prediction.patient.full_name}", ln=True)
    pdf.cell(0, 8, f"Date: {prediction.timestamp.strftime('%Y-%m-%d %H:%M')}", ln=True)
    pdf.ln(4)

    # Prediction result
    pdf.set_fill_color(224, 242, 254)
    pdf.set_font("Arial", 'B', 11)
    pdf.cell(0, 8, "Prediction Result:", ln=True, fill=True)
    pdf.set_font("Arial", size=11)
    pdf.cell(0, 7, f"Condition: {prediction.prediction.replace('_', ' ').title()}", ln=True)
    pdf.cell(0, 7, f"Severity: {prediction.severity}", ln=True)
    pdf.ln(2)

    # Confidence bar
    confidence = prediction.confidence
    bar_width = 150   # mm
    bar_height = 6    # mm
    bar_x = pdf.get_x()
    bar_y = pdf.get_y()
    pdf.set_fill_color(220, 220, 220)
    pdf.rect(bar_x, bar_y, bar_width, bar_height, 'F')
    filled_width = bar_width * (confidence / 100.0)
    pdf.set_fill_color(14, 165, 233)
    pdf.rect(bar_x, bar_y, filled_width, bar_height, 'F')
    pdf.set_font("Arial", 'B', 10)
    pdf.set_xy(bar_x, bar_y + bar_height + 1)
    pdf.cell(bar_width, 5, f"Confidence: {confidence:.1f}%", align='C')
    pdf.ln(10)

    # Medical report text
    pdf.set_font("Arial", 'B', 11)
    pdf.cell(0, 7, "Detailed Report:", ln=True)
    pdf.set_font("Arial", size=11)
    usable_width = pdf.w - pdf.l_margin - pdf.r_margin
    for line in prediction.report.split('\n'):
        if line.strip() == '':
            pdf.ln(5)
            continue
        pdf.multi_cell(usable_width, 5, line)
    pdf.ln(8)

    pdf.set_font("Arial", 'I', 8)
    pdf.cell(0, 10, "Generated by NeuroDetect AI - For medical review only", align='C')

    pdf_path = os.path.join(app.config['UPLOAD_FOLDER'], f"report_{prediction.id}.pdf")
    pdf.output(pdf_path)
    return pdf_path

# ------------------------------
# Routes
# ------------------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            flash('Login successful!', 'success')
            return redirect(url_for('home'))
        flash('Invalid username or password', 'error')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        full_name = request.form.get('full_name')
        role = request.form.get('role')
        if User.query.filter_by(username=username).first():
            flash('Username already exists', 'error')
            return redirect(url_for('register'))
        hashed_pw = generate_password_hash(password)
        new_user = User(username=username, password=hashed_pw, role=role, full_name=full_name)
        db.session.add(new_user)
        db.session.commit()
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('index'))

@app.route('/home')
@login_required
def home():
    if current_user.role == 'patient':
        last_pred = Prediction.query.filter_by(patient_id=current_user.id)\
                                    .order_by(Prediction.timestamp.desc()).first()
        return render_template('home.html', last_prediction=last_pred)
    elif current_user.role == 'doctor':
        patients = Prediction.query.order_by(Prediction.timestamp.desc()).all()
        return render_template('home.html', patients=patients)
    flash('Invalid role', 'error')
    return redirect(url_for('logout'))

@app.route('/patient/upload', methods=['POST'])
@login_required
def upload():
    if current_user.role != 'patient':
        flash('Only patients can upload MRI scans', 'error')
        return redirect(url_for('home'))

    if 'file' not in request.files:
        flash('No file selected', 'error')
        return redirect(url_for('home'))

    file = request.files['file']
    if file.filename == '':
        flash('No file chosen', 'error')
        return redirect(url_for('home'))

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        pred_class, confidence, probs = predict_image(filepath)

        if pred_class == 'no_tumor':
            severity = 'No Tumor'
        elif confidence >= 70:
            severity = 'Severe'
        elif confidence >= 40:
            severity = 'Moderate'
        else:
            severity = 'Mild'

        info = tumor_info[pred_class]
        report_text = (
            f"Description: {info['description']}\n"
            f"Symptoms: {info['symptoms']}\n"
            f"Treatment: {info['treatment']}\n"
            f"Precautions: {info['precautions']}"
        )
        if severity == 'Severe':
            report_text += "\n\n*** HIGH SEVERITY - Please consult a neurosurgeon immediately. ***"
        elif severity == 'Moderate':
            report_text += "\n\nModerate indicators - Please consult a doctor soon for further evaluation."
        else:
            report_text += "\n\nEarly signs or normal. Follow precautions."

        probs_str = ','.join([f"{p:.4f}" for p in probs])

        pred = Prediction(
            patient_id=current_user.id,
            filename=filename,
            prediction=pred_class,
            confidence=confidence,
            severity=severity,
            report=report_text,
            probs_str=probs_str
        )
        db.session.add(pred)
        db.session.commit()

        generate_pdf_report(pred)
        os.remove(filepath)

        flash('Analysis completed!', 'success')
        return render_template('result.html', prediction=pred)

    flash('Invalid file type. Please upload JPG/PNG.', 'error')
    return redirect(url_for('home'))

@app.route('/download_report/<int:prediction_id>')
@login_required
def download_report(prediction_id):
    pred = Prediction.query.get_or_404(prediction_id)
    if current_user.role == 'patient' and current_user.id != pred.patient_id:
        flash('Unauthorized', 'error')
        return redirect(url_for('home'))
    pdf_path = os.path.join(app.config['UPLOAD_FOLDER'], f"report_{pred.id}.pdf")
    if not os.path.exists(pdf_path):
        generate_pdf_report(pred)
    return send_file(pdf_path, as_attachment=True, download_name=f"Brain_Report_{pred.id}.pdf")
@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/team')
def team():
    return render_template('team.html')

@app.route('/blog')
def blog():
    return render_template('blog.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

# ------------------------------
# Run
# ------------------------------
if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        if not os.path.exists(app.config['UPLOAD_FOLDER']):
            os.makedirs(app.config['UPLOAD_FOLDER'])
    app.run(debug=True)