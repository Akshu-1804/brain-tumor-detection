from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from datetime import datetime

db = SQLAlchemy()

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password = db.Column(db.String(100), nullable=False)
    role = db.Column(db.String(10), nullable=False)
    full_name = db.Column(db.String(100))

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    patient = db.relationship('User', backref='predictions')
    filename = db.Column(db.String(100))
    prediction = db.Column(db.String(50))
    confidence = db.Column(db.Float)
    severity = db.Column(db.String(20))
    report = db.Column(db.Text)
    probs_str = db.Column(db.Text)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)