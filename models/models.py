from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash
import json

db = SQLAlchemy()

class User(db.Model, UserMixin):
    __tablename__ = 'users'
    
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)
    profile_pic = db.Column(db.String(200), nullable=True, default='default.png')
    is_admin = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    datasets = db.relationship('Dataset', backref='owner', cascade='all, delete-orphan', lazy=True)
    reports = db.relationship('Report', backref='owner', cascade='all, delete-orphan', lazy=True)
    activities = db.relationship('ActivityLog', backref='user', cascade='all, delete-orphan', lazy=True)
    trained_models = db.relationship('TrainedModel', backref='owner', cascade='all, delete-orphan', lazy=True)
    predictions = db.relationship('Prediction', backref='user', cascade='all, delete-orphan', lazy=True)
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
        
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class Dataset(db.Model):
    __tablename__ = 'datasets'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    filename = db.Column(db.String(200), nullable=False)
    original_name = db.Column(db.String(200), nullable=False)
    row_count = db.Column(db.Integer, default=0)
    col_count = db.Column(db.Integer, default=0)
    file_size = db.Column(db.Integer, default=0) # in bytes
    columns_metadata = db.Column(db.Text, nullable=True) # JSON representation of column info
    is_cleaned = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_modified = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    reports = db.relationship('Report', backref='dataset', cascade='all, delete-orphan', lazy=True)
    trained_models = db.relationship('TrainedModel', backref='dataset', cascade='all, delete-orphan', lazy=True)
    predictions = db.relationship('Prediction', backref='dataset', cascade='all, delete-orphan', lazy=True)
    
    def get_columns_info(self):
        if self.columns_metadata:
            try:
                return json.loads(self.columns_metadata)
            except Exception:
                return []
        return []
        
    def set_columns_info(self, columns_info_list):
        self.columns_metadata = json.dumps(columns_info_list)

class TrainedModel(db.Model):
    __tablename__ = 'trained_models'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    dataset_id = db.Column(db.Integer, db.ForeignKey('datasets.id', ondelete='CASCADE'), nullable=False)
    name = db.Column(db.String(200), nullable=False)
    algorithm = db.Column(db.String(80), nullable=False)
    task_type = db.Column(db.String(50), nullable=False) # 'classification' or 'regression'
    target_column = db.Column(db.String(100), nullable=False)
    features = db.Column(db.Text, nullable=False) # JSON list of features used
    metrics = db.Column(db.Text, nullable=False) # JSON of evaluation metrics
    hyperparameters = db.Column(db.Text, nullable=True) # JSON of best parameters
    filepath = db.Column(db.String(255), nullable=False) # Path to serialized pipeline
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    predictions = db.relationship('Prediction', backref='model', cascade='all, delete-orphan', lazy=True)
    
    def get_features(self):
        try:
            return json.loads(self.features)
        except Exception:
            return []
            
    def get_metrics(self):
        try:
            return json.loads(self.metrics)
        except Exception:
            return {}

    def get_hyperparameters(self):
        try:
            return json.loads(self.hyperparameters) if self.hyperparameters else {}
        except Exception:
            return {}

class Prediction(db.Model):
    __tablename__ = 'predictions'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    model_id = db.Column(db.Integer, db.ForeignKey('trained_models.id', ondelete='CASCADE'), nullable=False)
    dataset_id = db.Column(db.Integer, db.ForeignKey('datasets.id', ondelete='SET NULL'), nullable=True) # if batch
    prediction_type = db.Column(db.String(50), nullable=False) # 'single' or 'bulk'
    input_data = db.Column(db.Text, nullable=True) # JSON for single
    output_data = db.Column(db.Text, nullable=False) # JSON output or prediction file path
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def get_input_data(self):
        try:
            return json.loads(self.input_data) if self.input_data else {}
        except Exception:
            return {}
            
    def get_output_data(self):
        try:
            return json.loads(self.output_data)
        except Exception:
            return self.output_data

class Report(db.Model):
    __tablename__ = 'reports'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    dataset_id = db.Column(db.Integer, db.ForeignKey('datasets.id', ondelete='CASCADE'), nullable=False)
    filename = db.Column(db.String(200), nullable=False)
    report_type = db.Column(db.String(10), nullable=False) # 'pdf', 'excel', 'pptx'
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class ActivityLog(db.Model):
    __tablename__ = 'activity_logs'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    action = db.Column(db.String(100), nullable=False)
    details = db.Column(db.String(255), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
