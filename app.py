import os
import shutil
import logging
import pandas as pd
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, send_from_directory, send_file
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, login_user, logout_user, login_required, current_user

# Config & Database Models
from config import Config
from models.models import db, User, Dataset, Report, ActivityLog, TrainedModel, Prediction

# Local data utilities
from utils.helpers import allowed_file, format_size, get_safe_filename, load_dataset, save_dataset, logger
from utils.preprocessing import (
    detect_issues, fill_missing_value, drop_missing_values, 
    remove_duplicate_rows, convert_column_type, handle_column_outliers,
    auto_clean_dataset
)
from utils.statistics import get_column_types, calculate_summary_stats, calculate_correlations, get_influential_features
from utils.visualization import (
    get_distribution_plot, get_count_plot, get_pie_chart, 
    get_scatter_plot, get_box_plot, get_violin_plot, get_line_plot, 
    get_correlation_heatmap, get_missing_values_heatmap,
    get_feature_importance_plot, get_confusion_matrix_plot, get_roc_curve_plot, get_precision_recall_plot,
    get_residual_plot, get_prediction_vs_actual_plot, get_model_comparison_plot,
    get_elbow_plot, get_cluster_scatter_plot, get_pca_cluster_plot
)
from utils.insights import generate_insights, query_dataset
from utils.report_generator import (
    generate_pdf_report, generate_excel_report, generate_pptx_report,
    generate_ml_pdf_report, generate_ml_excel_report
)
from utils.automl import (
    detect_task_type, suggest_target_and_task, train_and_evaluate
)
from utils.feature_engineering import (
    apply_label_encoding, apply_one_hot_encoding, apply_standard_scaling,
    apply_min_max_scaling, apply_pca, apply_feature_selection
)
from utils.clustering import (
    run_kmeans, run_dbscan, compute_elbow_curve
)
import json
import pickle
import numpy as np

# Initialize App
app = Flask(__name__)
app.config.from_object(Config)

# Initialize Database & Login Manager
db.init_app(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Setup directories database on initial startup
with app.app_context():
    db.create_all()
    # Create default user if not exists for quick testing
    if not User.query.filter_by(username='demo').first():
        demo_user = User(username='demo', email='demo@insightx.com', is_admin=True)
        demo_user.set_password('demo1234')
        db.session.add(demo_user)
        db.session.commit()
        logger.info("Created default demo user: demo/demo1234 (Admin)")

# ----------------- HOME & STATIC ROUTES -----------------

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        message = request.form.get('message')
        # Simple flash response for demonstration
        flash(f"Thank you, {name}! Your message has been sent successfully. We will get back to you soon.", "success")
        return redirect(url_for('contact'))
    return render_template('contact.html')

# ----------------- AUTHENTICATION ROUTES -----------------

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard_home'))
        
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        
        # Check existing
        if User.query.filter_by(username=username).first():
            flash("Username already exists. Please choose a different one.", "error")
            return redirect(url_for('register'))
        if User.query.filter_by(email=email).first():
            flash("Email address already registered.", "error")
            return redirect(url_for('register'))
            
        user = User(username=username, email=email)
        user.set_password(password)
        
        db.session.add(user)
        db.session.commit()
        
        flash("Registration successful! You can now log in.", "success")
        return redirect(url_for('login'))
        
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard_home'))
        
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        # Match by username or email
        user = User.query.filter((User.username == username) | (User.email == username)).first()
        
        if user and user.check_password(password):
            login_user(user)
            flash(f"Welcome back, {user.username}!", "success")
            return redirect(url_for('dashboard_home'))
        else:
            flash("Invalid credentials. Please verify username and password.", "error")
            return redirect(url_for('login'))
            
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash("You have been logged out of your workspace.", "success")
    return redirect(url_for('index'))

@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile_page():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        new_password = request.form.get('new_password')
        
        # Verify uniques
        exist_user = User.query.filter(User.username == username, User.id != current_user.id).first()
        if exist_user:
            flash("Username already taken.", "error")
            return redirect(url_for('profile_page'))
            
        current_user.username = username
        current_user.email = email
        
        if new_password:
            current_user.set_password(new_password)
            
        db.session.commit()
        flash("Profile settings updated successfully!", "success")
        return redirect(url_for('profile_page'))
        
    datasets = Dataset.query.filter_by(user_id=current_user.id).all()
    return render_template('profile.html', datasets=datasets)

# ----------------- UPLOAD & SAMPLE LOADING -----------------

@app.route('/upload')
@login_required
def upload_page():
    return render_template('upload.html')

@app.route('/upload/submit', methods=['POST'])
@login_required
def upload_dataset_route():
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file part in upload.'}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected.'}), 400
        
    if file and allowed_file(file.filename):
        try:
            filename = get_safe_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            
            # Save file to disk
            file.save(filepath)
            
            # Calculate metadata using pandas
            df = load_dataset(filepath)
            
            # Detect row/col size
            rows = len(df)
            cols = len(df.columns)
            size_bytes = os.path.getsize(filepath)
            
            # Generate initial column types metadata
            col_types = get_column_types(df)
            summary_stats = calculate_summary_stats(df)
            
            columns_meta = []
            for col in df.columns:
                columns_meta.append({
                    'name': col,
                    'type': summary_stats[col].get('type', 'unknown'),
                    'null_count': summary_stats[col].get('null_count', 0),
                    'null_percentage': summary_stats[col].get('null_percentage', 0.0),
                    'unique_count': summary_stats[col].get('unique_count', 0)
                })
                
            # Create Database object
            dataset = Dataset(
                user_id=current_user.id,
                filename=filename,
                original_name=file.filename,
                row_count=rows,
                col_count=cols,
                file_size=size_bytes
            )
            dataset.set_columns_info(columns_meta)
            
            db.session.add(dataset)
            
            # Log Activity
            log = ActivityLog(user_id=current_user.id, action="Uploaded Dataset", details=f"File: {file.filename}")
            db.session.add(log)
            
            db.session.commit()
            
            return jsonify({
                'success': True,
                'dataset_id': dataset.id,
                'filename': file.filename
            })
            
        except Exception as e:
            logger.error(f"Upload error: {str(e)}")
            return jsonify({'success': False, 'error': f"Failed to read dataset: {str(e)}"}), 500
            
    return jsonify({'success': False, 'error': 'Allowed file types are CSV, XLSX, XLS.'}), 400

@app.route('/upload/sample/<sample_name>', methods=['POST'])
@login_required
def load_sample_dataset(sample_name):
    # Check if file exists in dataset/ folder
    sample_path = os.path.join(app.config['DATASET_FOLDER'], sample_name)
    if not os.path.exists(sample_path):
        flash(f"Sample dataset '{sample_name}' not found.", "error")
        return redirect(url_for('upload_page'))
        
    try:
        # Generate unique filename in upload directory
        unique_name = get_safe_filename(sample_name)
        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)
        
        # Copy file
        shutil.copy(sample_path, upload_path)
        
        # Read properties
        df = load_dataset(upload_path)
        
        # Generate column profiles
        summary_stats = calculate_summary_stats(df)
        columns_meta = []
        for col in df.columns:
            columns_meta.append({
                'name': col,
                'type': summary_stats[col].get('type', 'unknown'),
                'null_count': summary_stats[col].get('null_count', 0),
                'null_percentage': summary_stats[col].get('null_percentage', 0.0),
                'unique_count': summary_stats[col].get('unique_count', 0)
            })
            
        # Create database entry
        dataset = Dataset(
            user_id=current_user.id,
            filename=unique_name,
            original_name=sample_name.replace(".csv", "").title() + " Dataset",
            row_count=len(df),
            col_count=len(df.columns),
            file_size=os.path.getsize(upload_path)
        )
        dataset.set_columns_info(columns_meta)
        
        db.session.add(dataset)
        
        # Log Activity
        log = ActivityLog(user_id=current_user.id, action="Imported Demo Dataset", details=f"Sample: {sample_name}")
        db.session.add(log)
        
        db.session.commit()
        
        flash(f"Successfully loaded '{dataset.original_name}'!", "success")
        return redirect(url_for('dashboard_detail', dataset_id=dataset.id))
        
    except Exception as e:
        logger.error(f"Sample clone error: {str(e)}")
        flash(f"Failed to clone demo dataset: {str(e)}", "error")
        return redirect(url_for('upload_page'))

# ----------------- COCKPIT / ANALYTICS DASHBOARD -----------------

@app.route('/dashboard')
@login_required
def dashboard_home():
    datasets = Dataset.query.filter_by(user_id=current_user.id).order_by(Dataset.created_at.desc()).all()
    models = TrainedModel.query.filter_by(user_id=current_user.id).order_by(TrainedModel.created_at.desc()).all()
    activities = ActivityLog.query.filter_by(user_id=current_user.id).order_by(ActivityLog.created_at.desc()).all()
    
    models_count = len(models)
    predictions_count = Prediction.query.filter_by(user_id=current_user.id).count()
    
    total_bytes = sum(ds.file_size for ds in datasets)
    total_size = format_size(total_bytes)
    
    return render_template(
        'dashboard_home.html',
        datasets=datasets,
        models=models,
        models_count=models_count,
        predictions_count=predictions_count,
        total_size=total_size,
        activities=activities
    )

@app.route('/dashboard/dataset/<int:dataset_id>')
@login_required
def dashboard_detail(dataset_id):
    dataset = Dataset.query.get_or_400(dataset_id)
    
    # Security: user ownership check
    if dataset.user_id != current_user.id:
        flash("Unauthorized access to workspace.", "error")
        return redirect(url_for('index'))
        
    # Read dataset dataframe
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    if not os.path.exists(filepath):
        # Database cleanup in case file was deleted on disk
        db.session.delete(dataset)
        db.session.commit()
        flash("The requested dataset file is missing from local storage.", "error")
        return redirect(url_for('upload_page'))
        
    try:
        df = load_dataset(filepath)
        
        # Create summary metrics
        metrics = {
            'missing_cells': int(df.isna().sum().sum()),
            'duplicate_rows': int(df.duplicated().sum())
        }
        
        # Generate Plotly Missing heatmap
        missing_map_json = get_missing_values_heatmap(df)
        
        return render_template(
            'dashboard.html',
            dataset=dataset,
            columns_info=dataset.get_columns_info(),
            summary_metrics=metrics,
            missing_map_json=missing_map_json
        )
    except Exception as e:
        logger.error(f"Dashboard load error: {str(e)}")
        flash(f"Error reading dataset values: {str(e)}", "error")
        return redirect(url_for('upload_page'))

# ----------------- DATA CLEANING MODULE -----------------

@app.route('/dashboard/dataset/<int:dataset_id>/clean')
@login_required
def cleaning_page(dataset_id):
    dataset = Dataset.query.get_or_400(dataset_id)
    if dataset.user_id != current_user.id:
        flash("Access Denied.", "error")
        return redirect(url_for('index'))
        
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    try:
        df = load_dataset(filepath)
        
        # Descriptive Statistics
        stats_summary = calculate_summary_stats(df)
        
        # Search & pagination of row preview
        search_query = request.args.get('search', '')
        page = request.args.get('page', 1, type=int)
        per_page = 15
        
        # Apply simple string filters
        df_filtered = df.copy()
        if search_query:
            # Combine all string filters
            mask = df_filtered.astype(str).apply(lambda x: x.str.contains(search_query, case=False)).any(axis=1)
            df_filtered = df_filtered[mask]
            
        total_rows = len(df_filtered)
        total_pages = max(1, (total_rows + per_page - 1) // per_page)
        
        # Paginate
        start_idx = (page - 1) * per_page
        end_idx = start_idx + per_page
        df_slice = df_filtered.iloc[start_idx:end_idx]
        
        # Format table preview elements
        headers = list(df.columns)
        rows_list = df_slice.fillna("NaN").astype(str).values.tolist()
        
        # Track duplicate rows count for red warnings
        dataset.duplicated_rows_count = int(df.duplicated().sum())
        
        return render_template(
            'analysis.html',
            dataset=dataset,
            columns_info=dataset.get_columns_info(),
            stats_summary=stats_summary,
            df_headers=headers,
            df_rows=rows_list,
            page=page,
            total_pages=total_pages,
            search_query=search_query
        )
    except Exception as e:
        logger.error(f"Analysis page error: {str(e)}")
        flash("Error loading cleaning workspace.", "error")
        return redirect(url_for('dashboard_detail', dataset_id=dataset.id))

# Cleaning Actions API endpoints

@app.route('/clean/impute', methods=['POST'])
@login_required
def clean_impute():
    data = request.json
    dataset_id = data.get('dataset_id')
    column = data.get('column')
    strategy = data.get('strategy')
    fill_value = data.get('fill_value')
    
    dataset = Dataset.query.get_or_400(dataset_id)
    if dataset.user_id != current_user.id:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 403
        
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    try:
        df = load_dataset(filepath)
        df_clean = fill_missing_value(df, column, strategy, fill_value)
        save_dataset(df_clean, filepath)
        
        # Recalculate columns meta
        recalculate_dataset_meta(dataset, df_clean)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/clean/duplicates', methods=['POST'])
@login_required
def clean_duplicates():
    data = request.json
    dataset_id = data.get('dataset_id')
    
    dataset = Dataset.query.get_or_400(dataset_id)
    if dataset.user_id != current_user.id:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 403
        
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    try:
        df = load_dataset(filepath)
        df_clean = remove_duplicate_rows(df)
        save_dataset(df_clean, filepath)
        
        recalculate_dataset_meta(dataset, df_clean)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/clean/outliers', methods=['POST'])
@login_required
def clean_outliers():
    data = request.json
    dataset_id = data.get('dataset_id')
    column = data.get('column')
    strategy = data.get('strategy')
    
    dataset = Dataset.query.get_or_400(dataset_id)
    if dataset.user_id != current_user.id:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 403
        
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    try:
        df = load_dataset(filepath)
        df_clean = handle_column_outliers(df, column, strategy)
        save_dataset(df_clean, filepath)
        
        recalculate_dataset_meta(dataset, df_clean)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/clean/convert-type', methods=['POST'])
@login_required
def clean_convert_type():
    data = request.json
    dataset_id = data.get('dataset_id')
    column = data.get('column')
    target_type = data.get('target_type')
    
    dataset = Dataset.query.get_or_400(dataset_id)
    if dataset.user_id != current_user.id:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 403
        
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    try:
        df = load_dataset(filepath)
        df_clean = convert_column_type(df, column, target_type)
        save_dataset(df_clean, filepath)
        
        recalculate_dataset_meta(dataset, df_clean)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

def recalculate_dataset_meta(dataset, df):
    """Utility to run profiles on cleaned dataframe and write to database."""
    stats_summary = calculate_summary_stats(df)
    columns_meta = []
    for col in df.columns:
        columns_meta.append({
            'name': col,
            'type': stats_summary[col].get('type', 'unknown'),
            'null_count': stats_summary[col].get('null_count', 0),
            'null_percentage': stats_summary[col].get('null_percentage', 0.0),
            'unique_count': stats_summary[col].get('unique_count', 0)
        })
    dataset.set_columns_info(columns_meta)
    dataset.row_count = len(df)
    dataset.col_count = len(df.columns)
    dataset.is_cleaned = True
    
    # Save file size
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    dataset.file_size = os.path.getsize(filepath)
    
    db.session.commit()

# ----------------- VISUALIZATIONS & CUSTOM CHARTS -----------------

@app.route('/dashboard/dataset/<int:dataset_id>/charts')
@login_required
def charts_page(dataset_id):
    dataset = Dataset.query.get_or_400(dataset_id)
    if dataset.user_id != current_user.id:
        flash("Access Denied.", "error")
        return redirect(url_for('index'))
        
    col_info = dataset.get_columns_info()
    
    # ----------------- AUTOMATIC CHART RECOMMENDATIONS Heuristic -----------------
    recs = []
    
    # Locate columns by types
    num_cols = [c['name'] for c in col_info if c['type'] == 'numeric']
    cat_cols = [c['name'] for c in col_info if c['type'] == 'categorical' or c['type'] == 'boolean']
    
    if num_cols:
        # Univariate distribution of first numeric
        recs.append({
            'title': f"Distribution of {num_cols[0]}",
            'type': 'distribution', 'x': num_cols[0], 'icon': 'fas fa-chart-bar',
            'reason': 'Primary continuous column distribution profile'
        })
        
        if len(num_cols) >= 2:
            # Scatter plot of first two numeric columns
            recs.append({
                'title': f"{num_cols[0]} vs {num_cols[1]}",
                'type': 'scatter', 'x': num_cols[0], 'y': num_cols[1], 'icon': 'fas fa-chart-line',
                'reason': 'Identify linear relationships or cluster distributions'
            })
            
    if cat_cols:
        # Category proportions
        recs.append({
            'title': f"Proportions of {cat_cols[0]}",
            'type': 'pie', 'x': cat_cols[0], 'icon': 'fas fa-chart-pie',
            'reason': 'Proportional representations of discrete values'
        })
        
        if num_cols:
            # Grouped Box Plot comparison
            recs.append({
                'title': f"{num_cols[0]} by {cat_cols[0]}",
                'type': 'box', 'x': cat_cols[0], 'y': num_cols[0], 'icon': 'fas fa-box',
                'reason': 'Continuous values range across distinct groups'
            })
            
    # Always recommend correlation matrix heatmap
    if len(num_cols) >= 2:
        recs.append({
            'title': "Feature Correlation Heatmap",
            'type': 'heatmap', 'x': '', 'icon': 'fas fa-th',
            'reason': 'Full correlation index among numeric columns'
        })
        
    return render_template(
        'charts.html',
        dataset=dataset,
        columns_info=col_info,
        recommendations=recs
    )

@app.route('/charts/render', methods=['POST'])
@login_required
def charts_render_json():
    data = request.json
    dataset_id = data.get('dataset_id')
    chart_type = data.get('type')
    x = data.get('x')
    y = data.get('y')
    color = data.get('color')
    
    dataset = Dataset.query.get_or_400(dataset_id)
    if dataset.user_id != current_user.id:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 403
        
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    try:
        df = load_dataset(filepath)
        
        plotly_json = ""
        
        if chart_type == 'distribution':
            plotly_json = get_distribution_plot(df, x)
        elif chart_type == 'bar':
            plotly_json = get_count_plot(df, x)
        elif chart_type == 'pie':
            plotly_json = get_pie_chart(df, x)
        elif chart_type == 'scatter':
            plotly_json = get_scatter_plot(df, x, y, color)
        elif chart_type == 'box':
            plotly_json = get_box_plot(df, x, y)
        elif chart_type == 'violin':
            plotly_json = get_violin_plot(df, x, y)
        elif chart_type == 'line':
            plotly_json = get_line_plot(df, x, y)
        elif chart_type == 'heatmap':
            correlations = calculate_correlations(df)
            plotly_json = get_correlation_heatmap(df, correlations['pearson'])
            
        return jsonify({
            'success': True,
            'plotly_json': plotly_json
        })
        
    except Exception as e:
        logger.error(f"Plotting error: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

# ----------------- INSIGHTS ENGINE & REPORTS -----------------

@app.route('/dashboard/dataset/<int:dataset_id>/report')
@login_required
def reports_page(dataset_id):
    dataset = Dataset.query.get_or_400(dataset_id)
    if dataset.user_id != current_user.id:
        flash("Access Denied.", "error")
        return redirect(url_for('index'))
        
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    try:
        df = load_dataset(filepath)
        
        # Run automatic business insights heuristic
        insights = generate_insights(df)
        
        return render_template(
            'report.html',
            dataset=dataset,
            insights=insights
        )
    except Exception as e:
        logger.error(f"Insights audit error: {str(e)}")
        flash("Failed to run insight auditors.", "error")
        return redirect(url_for('dashboard_detail', dataset_id=dataset.id))

@app.route('/export/dataset/<int:dataset_id>')
@login_required
def export_dataset(dataset_id):
    dataset = Dataset.query.get_or_400(dataset_id)
    if dataset.user_id != current_user.id:
        flash("Access Denied.", "error")
        return redirect(url_for('index'))
        
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    if os.path.exists(filepath):
        return send_file(
            filepath,
            as_attachment=True,
            download_name=f"clean_{dataset.original_name.lower().replace(' ', '_')}.csv"
        )
    else:
        flash("Dataset file not found.", "error")
        return redirect(url_for('dashboard_detail', dataset_id=dataset.id))

@app.route('/export/report/<int:dataset_id>/<string:report_type>')
@login_required
def export_report(dataset_id, report_type):
    dataset = Dataset.query.get_or_400(dataset_id)
    if dataset.user_id != current_user.id:
        flash("Access Denied.", "error")
        return redirect(url_for('index'))
        
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    try:
        df = load_dataset(filepath)
        
        # Build components
        stats = calculate_summary_stats(df)
        insights = generate_insights(df)
        correlations = calculate_correlations(df)
        
        # Format filename
        slug = dataset.original_name.lower().replace(" ", "_")
        
        if report_type == 'pdf':
            report_name = f"report_{slug}.pdf"
            report_path = os.path.join(app.config['REPORTS_FOLDER'], report_name)
            generate_pdf_report(df, dataset.original_name, stats, insights, correlations, report_path)
            mimetype = "application/pdf"
            
        elif report_type == 'excel':
            report_name = f"datasheet_{slug}.xlsx"
            report_path = os.path.join(app.config['REPORTS_FOLDER'], report_name)
            generate_excel_report(df, stats, correlations, report_path)
            mimetype = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            
        elif report_type == 'pptx':
            report_name = f"slides_{slug}.pptx"
            report_path = os.path.join(app.config['REPORTS_FOLDER'], report_name)
            generate_pptx_report(df, dataset.original_name, stats, insights, report_path)
            mimetype = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
            
        else:
            flash("Invalid report format requested.", "error")
            return redirect(url_for('reports_page', dataset_id=dataset.id))
            
        # Log activity
        log = ActivityLog(user_id=current_user.id, action=f"Generated {report_type.upper()} Report", details=f"Dataset: {dataset.original_name}")
        db.session.add(log)
        db.session.commit()
        
        return send_file(
            report_path,
            as_attachment=True,
            download_name=report_name,
            mimetype=mimetype
        )
        
    except Exception as e:
        logger.error(f"Report export error: {str(e)}")
        flash(f"Failed to generate {report_type.upper()} report file: {str(e)}", "error")
        return redirect(url_for('reports_page', dataset_id=dataset.id))

# ----------------- NATURAL LANGUAGE QUERY ENGINE API -----------------

@app.route('/nlq', methods=['POST'])
@login_required
def run_nlq_query():
    data = request.json
    dataset_id = data.get('dataset_id')
    query = data.get('query')
    
    dataset = Dataset.query.get_or_400(dataset_id)
    if dataset.user_id != current_user.id:
        return jsonify({'success': False, 'answer': 'Unauthorized'}), 403
        
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    try:
        df = load_dataset(filepath)
        
        # Execute query parser
        res_data = query_dataset(df, query)
        
        return jsonify(res_data)
    except Exception as e:
        logger.error(f"NLQ error: {str(e)}")
        return jsonify({'success': False, 'answer': f"Query error: {str(e)}"}), 500

# ----------------- CLEANUP / DELETION -----------------

@app.route('/delete-dataset/<int:dataset_id>', methods=['POST'])
@login_required
def delete_dataset_route(dataset_id):
    dataset = Dataset.query.get_or_400(dataset_id)
    if dataset.user_id != current_user.id:
        flash("Unauthorized deletion attempt.", "error")
        return redirect(url_for('index'))
        
    try:
        # Delete file from disk
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
        if os.path.exists(filepath):
            os.remove(filepath)
            
        # Delete database record
        db.session.delete(dataset)
        
        log = ActivityLog(user_id=current_user.id, action="Deleted Dataset", details=f"Name: {dataset.original_name}")
        db.session.add(log)
        
        db.session.commit()
        flash(f"Dataset '{dataset.original_name}' deleted successfully.", "success")
    except Exception as e:
        logger.error(f"Delete dataset error: {str(e)}")
        flash(f"Failed to delete dataset: {str(e)}", "error")
        
    return redirect(url_for('profile_page'))

# ----------------- DATA CLEANING: AUTO CLEAN -----------------

@app.route('/clean/auto', methods=['POST'])
@login_required
def clean_auto_route():
    data = request.json
    dataset_id = data.get('dataset_id')
    
    dataset = Dataset.query.get_or_400(dataset_id)
    if dataset.user_id != current_user.id:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 403
        
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    try:
        df = load_dataset(filepath)
        df_clean, summary = auto_clean_dataset(df)
        save_dataset(df_clean, filepath)
        
        recalculate_dataset_meta(dataset, df_clean)
        
        log = ActivityLog(user_id=current_user.id, action="Auto Cleaned Dataset", details=f"Dataset: {dataset.original_name}")
        db.session.add(log)
        db.session.commit()
        
        return jsonify({'success': True, 'summary': summary})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ----------------- AUTO ML TRAINING & COMPARISON -----------------

@app.route('/dashboard/dataset/<int:dataset_id>/automl')
@login_required
def automl_config_page(dataset_id):
    dataset = Dataset.query.get_or_400(dataset_id)
    if dataset.user_id != current_user.id:
        flash("Access Denied.", "error")
        return redirect(url_for('index'))
        
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    try:
        df = load_dataset(filepath)
        suggested_target, suggested_task = suggest_target_and_task(df)
        
        return render_template(
            'automl.html',
            dataset=dataset,
            columns_info=dataset.get_columns_info(),
            suggested_target=suggested_target,
            suggested_task=suggested_task
        )
    except Exception as e:
        logger.error(f"AutoML setup load error: {str(e)}")
        flash("Failed to read dataset columns.", "error")
        return redirect(url_for('dashboard_detail', dataset_id=dataset.id))

@app.route('/automl/detect-task')
@login_required
def automl_detect_task():
    column = request.args.get('column')
    dataset_id = request.args.get('dataset_id', type=int)
    dataset = Dataset.query.get_or_400(dataset_id)
    if dataset.user_id != current_user.id:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 403
        
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    try:
        df = load_dataset(filepath)
        task_type = detect_task_type(df, column)
        return jsonify({'success': True, 'task_type': task_type})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/automl/train', methods=['POST'])
@login_required
def automl_train_route():
    data = request.json
    dataset_id = data.get('dataset_id')
    target_column = data.get('target_column')
    task_type = data.get('task_type')
    features = data.get('features')
    search_strategy = data.get('search_strategy', 'quick')
    cv_folds = int(data.get('cv_folds', 5))
    algorithms = data.get('algorithms')
    
    dataset = Dataset.query.get_or_400(dataset_id)
    if dataset.user_id != current_user.id:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 403
        
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    try:
        df = load_dataset(filepath)
        
        # Train and select best model
        leaderboard, best_name, best_pipeline, best_params, feat_imp = train_and_evaluate(
            df=df,
            target_column=target_column,
            features=features,
            task_type=task_type,
            search_strategy=search_strategy,
            selected_algorithms=algorithms,
            cv_folds=cv_folds
        )
        
        # Save pipeline to file
        model_filename = f"model_{dataset_id}_{leaderboard[0]['id']}_{pd.Timestamp.now().strftime('%Y%m%d%H%M%S')}.pkl"
        models_dir = os.path.join(app.config['BASE_DIR'], 'models')
        os.makedirs(models_dir, exist_ok=True)
        model_filepath = os.path.join(models_dir, model_filename)
        
        with open(model_filepath, 'wb') as f:
            pickle.dump(best_pipeline, f)
            
        # Get comparison plot JSON
        comparison_results = [{'name': r['name'], 'score': r['score']} for r in leaderboard]
        metric_name = 'F1-Score' if task_type == 'classification' else 'R² Score'
        comparison_plot_json = get_model_comparison_plot(comparison_results, metric_name)
        
        # Save record
        metrics_summary = leaderboard[0]['metrics']
        model_record = TrainedModel(
            user_id=current_user.id,
            dataset_id=dataset.id,
            name=f"{best_name} on {target_column}",
            algorithm=leaderboard[0]['id'],
            task_type=task_type,
            target_column=target_column,
            features=json.dumps(features),
            metrics=json.dumps(metrics_summary),
            hyperparameters=json.dumps(best_params),
            filepath=model_filepath
        )
        db.session.add(model_record)
        
        log = ActivityLog(user_id=current_user.id, action="Trained AutoML Model", details=f"Target: {target_column}, Best: {best_name}")
        db.session.add(log)
        db.session.commit()
        
        return jsonify({
            'success': True,
            'model_id': model_record.id,
            'best_model_name': best_name,
            'best_params': best_params,
            'leaderboard': leaderboard,
            'comparison_plot_json': comparison_plot_json
        })
    except Exception as e:
        logger.error(f"AutoML Training Error: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

# ----------------- MODELS LIST & DETAIL -----------------

@app.route('/models')
@login_required
def models_list_page():
    return redirect(url_for('dashboard_home'))

@app.route('/model/<int:model_id>')
@login_required
def model_detail_page(model_id):
    model = TrainedModel.query.get_or_400(model_id)
    if model.user_id != current_user.id:
        flash("Access Denied.", "error")
        return redirect(url_for('index'))
        
    dataset = Dataset.query.get(model.dataset_id)
    metrics = model.get_metrics()
    features = model.get_features()
    
    importances = []
    cm_plot_json = ""
    roc_plot_json = ""
    pr_plot_json = ""
    res_plot_json = ""
    act_plot_json = ""
    
    if os.path.exists(model.filepath):
        try:
            with open(model.filepath, 'rb') as f:
                pipeline = pickle.load(f)
                
            preprocessor = pipeline.steps[0][1]
            clf_model = pipeline.steps[1][1]
            
            try:
                feature_names = preprocessor.get_feature_names_out()
            except Exception:
                feature_names = features
                
            clf_importances = None
            if hasattr(clf_model, 'feature_importances_'):
                clf_importances = clf_model.feature_importances_
            elif hasattr(clf_model, 'coef_'):
                clf_importances = np.abs(clf_model.coef_)
                if len(clf_importances.shape) > 1:
                    clf_importances = np.mean(clf_importances, axis=0)
                    
            if clf_importances is not None and len(clf_importances) == len(feature_names):
                for name, imp in zip(feature_names, clf_importances):
                    clean_name = name.split('__')[-1] if '__' in name else name
                    importances.append({'feature': clean_name, 'importance': float(imp)})
                importances = sorted(importances, key=lambda x: x['importance'], reverse=True)
        except Exception:
            pass
            
    if not importances:
        importances = [{'feature': f, 'importance': 1.0/len(features)} for f in features]
        
    fi_plot_json = get_feature_importance_plot(importances)
    
    if model.task_type == 'classification':
        cm = metrics.get('confusion_matrix', [])
        classes = metrics.get('classes', [])
        cm_plot_json = get_confusion_matrix_plot(cm, classes)
        
        # ROC / PR curves
        try:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
            df = load_dataset(filepath)
            df_clean = df.dropna(subset=[model.target_column]).copy()
            X = df_clean[features]
            y = df_clean[model.target_column]
            if y.dtype == 'bool':
                y = y.astype(int)
                
            from sklearn.model_selection import train_test_split
            _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            with open(model.filepath, 'rb') as f:
                pipeline = pickle.load(f)
                
            if hasattr(pipeline, 'predict_proba'):
                probs = pipeline.predict_proba(X_test)
                num_classes = len(np.unique(y))
                if num_classes <= 2:
                    from sklearn.metrics import roc_curve, precision_recall_curve
                    fpr, tpr, _ = roc_curve(y_test, probs[:, 1])
                    precision_vals, recall_vals, _ = precision_recall_curve(y_test, probs[:, 1])
                    roc_plot_json = get_roc_curve_plot(fpr.tolist(), tpr.tolist(), metrics.get('roc_auc', 0.5))
                    pr_plot_json = get_precision_recall_plot(recall_vals.tolist(), precision_vals.tolist())
        except Exception:
            pass
    else:
        residuals = metrics.get('residuals', [])
        preds_val = metrics.get('predictions', [])
        actuals_val = metrics.get('actuals', [])
        res_plot_json = get_residual_plot(preds_val, residuals)
        act_plot_json = get_prediction_vs_actual_plot(actuals_val, preds_val)
        
    return render_template(
        'model_detail.html',
        model=model,
        dataset=dataset,
        metrics=metrics,
        features=features,
        columns_info=dataset.get_columns_info() if dataset else [],
        fi_plot_json=fi_plot_json,
        cm_plot_json=cm_plot_json,
        roc_plot_json=roc_plot_json,
        pr_plot_json=pr_plot_json,
        res_plot_json=res_plot_json,
        act_plot_json=act_plot_json
    )

# ----------------- PREDICTIONS MODULE -----------------

@app.route('/model/<int:model_id>/predict', methods=['POST'])
@login_required
def model_predict_single(model_id):
    model_record = TrainedModel.query.get_or_400(model_id)
    if model_record.user_id != current_user.id:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 403
        
    data = request.json
    features = model_record.get_features()
    
    df_input = pd.DataFrame([data])
    missing_features = [f for f in features if f not in df_input.columns]
    if missing_features:
        return jsonify({'success': False, 'error': f"Missing feature values for: {', '.join(missing_features)}"}), 400
        
    if not os.path.exists(model_record.filepath):
        return jsonify({'success': False, 'error': "Model file not found on disk."}), 404
        
    try:
        with open(model_record.filepath, 'rb') as f:
            pipeline = pickle.load(f)
            
        prediction = pipeline.predict(df_input)[0]
        
        confidence = None
        if model_record.task_type == 'classification' and hasattr(pipeline, 'predict_proba'):
            probs = pipeline.predict_proba(df_input)[0]
            try:
                class_idx = list(pipeline.classes_).index(prediction)
                confidence = float(probs[class_idx])
            except Exception:
                confidence = float(np.max(probs))
                
        prediction_val = str(prediction) if model_record.task_type == 'classification' else float(prediction)
        
        pred_log = Prediction(
            user_id=current_user.id,
            model_id=model_record.id,
            prediction_type='single',
            input_data=json.dumps(data),
            output_data=json.dumps({'prediction': prediction_val, 'confidence': confidence})
        )
        db.session.add(pred_log)
        db.session.commit()
        
        return jsonify({
            'success': True,
            'prediction': prediction_val,
            'confidence': confidence
        })
    except Exception as e:
        logger.error(f"Single Prediction Error: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/model/<int:model_id>/predict/batch', methods=['POST'])
@login_required
def model_predict_batch(model_id):
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file part.'}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected.'}), 400
        
    model_record = TrainedModel.query.get_or_400(model_id)
    if model_record.user_id != current_user.id:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 403
        
    if file and allowed_file(file.filename):
        try:
            filename = get_safe_filename(file.filename)
            filepath = os.path.join(app.config['EXPORTS_FOLDER'], filename)
            file.save(filepath)
            
            df = load_dataset(filepath)
            features = model_record.get_features()
            
            missing_features = [f for f in features if f not in df.columns]
            if missing_features:
                return jsonify({'success': False, 'error': f"Uploaded dataset is missing columns: {', '.join(missing_features)}"}), 400
                
            with open(model_record.filepath, 'rb') as f:
                pipeline = pickle.load(f)
                
            preds = pipeline.predict(df[features])
            
            pred_col_name = f"predicted_{model_record.target_column}"
            df[pred_col_name] = preds
            
            if model_record.task_type == 'classification' and hasattr(pipeline, 'predict_proba'):
                probs = pipeline.predict_proba(df[features])
                df[f"{pred_col_name}_probability"] = np.max(probs, axis=1)
                
            save_dataset(df, filepath)
            
            pred_log = Prediction(
                user_id=current_user.id,
                model_id=model_record.id,
                prediction_type='bulk',
                input_data=None,
                output_data=filepath
            )
            db.session.add(pred_log)
            db.session.commit()
            
            return jsonify({
                'success': True,
                'prediction_id': pred_log.id
            })
        except Exception as e:
            logger.error(f"Batch prediction error: {str(e)}")
            return jsonify({'success': False, 'error': str(e)}), 500
    return jsonify({'success': False, 'error': 'Invalid file format.'}), 400

@app.route('/export/prediction_results/<int:pred_id>')
@login_required
def export_prediction_results(pred_id):
    pred_record = Prediction.query.get_or_400(pred_id)
    if pred_record.user_id != current_user.id:
        flash("Unauthorized access.", "error")
        return redirect(url_for('index'))
        
    filepath = pred_record.output_data
    if os.path.exists(filepath):
        return send_file(
            filepath,
            as_attachment=True,
            download_name=f"predicted_{os.path.basename(filepath)}"
        )
    else:
        flash("Prediction result file not found.", "error")
        return redirect(url_for('dashboard_home'))

# ----------------- REPORTS: MACHINE LEARNING REPORTS -----------------

@app.route('/export/model_report/<int:model_id>/<string:report_format>')
@login_required
def export_model_report(model_id, report_format):
    model = TrainedModel.query.get_or_400(model_id)
    if model.user_id != current_user.id:
        flash("Access Denied.", "error")
        return redirect(url_for('index'))
        
    try:
        metrics = model.get_metrics()
        features = model.get_features()
        
        importances = []
        if os.path.exists(model.filepath):
            try:
                with open(model.filepath, 'rb') as f:
                    pipeline = pickle.load(f)
                preprocessor = pipeline.steps[0][1]
                clf_model = pipeline.steps[1][1]
                try:
                    feature_names = preprocessor.get_feature_names_out()
                except Exception:
                    feature_names = features
                    
                clf_importances = None
                if hasattr(clf_model, 'feature_importances_'):
                    clf_importances = clf_model.feature_importances_
                elif hasattr(clf_model, 'coef_'):
                    clf_importances = np.abs(clf_model.coef_)
                    if len(clf_importances.shape) > 1:
                        clf_importances = np.mean(clf_importances, axis=0)
                        
                if clf_importances is not None and len(clf_importances) == len(feature_names):
                    for name, imp in zip(feature_names, clf_importances):
                        clean_name = name.split('__')[-1] if '__' in name else name
                        importances.append({'feature': clean_name, 'importance': float(imp)})
                    importances = sorted(importances, key=lambda x: x['importance'], reverse=True)
            except Exception:
                pass
        
        if not importances:
            importances = [{'feature': f, 'importance': 1.0/len(features)} for f in features]
            
        slug = model.name.lower().replace(" ", "_")
        
        if report_format == 'pdf':
            report_name = f"ml_report_{slug}.pdf"
            report_path = os.path.join(app.config['REPORTS_FOLDER'], report_name)
            generate_ml_pdf_report(
                model_name=model.name,
                algorithm=model.algorithm.title().replace('_', ' '),
                task_type=model.task_type,
                target_column=model.target_column,
                features=features,
                metrics=metrics,
                importances=importances,
                created_at=model.created_at,
                output_path=report_path
            )
            mimetype = "application/pdf"
        elif report_format == 'excel':
            report_name = f"ml_sheet_{slug}.xlsx"
            report_path = os.path.join(app.config['REPORTS_FOLDER'], report_name)
            generate_ml_excel_report(
                model_name=model.name,
                algorithm=model.algorithm.title().replace('_', ' '),
                task_type=model.task_type,
                target_column=model.target_column,
                features=features,
                metrics=metrics,
                importances=importances,
                output_path=report_path
            )
            mimetype = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        else:
            flash("Invalid format requested.", "error")
            return redirect(url_for('model_detail_page', model_id=model.id))
            
        return send_file(
            report_path,
            as_attachment=True,
            download_name=report_name,
            mimetype=mimetype
        )
    except Exception as e:
        logger.error(f"ML report generation error: {str(e)}")
        flash(f"Failed to generate model report: {str(e)}", "error")
        return redirect(url_for('model_detail_page', model_id=model.id))

# ----------------- MANUAL FEATURE ENGINEERING -----------------

@app.route('/dashboard/dataset/<int:dataset_id>/feature-engineering')
@login_required
def feature_engineering_page(dataset_id):
    dataset = Dataset.query.get_or_400(dataset_id)
    if dataset.user_id != current_user.id:
        flash("Access Denied.", "error")
        return redirect(url_for('index'))
    return render_template('feature_engineering.html', dataset=dataset, columns_info=dataset.get_columns_info())

@app.route('/feature-engineering/<int:dataset_id>/apply', methods=['POST'])
@login_required
def feature_engineering_apply(dataset_id):
    dataset = Dataset.query.get_or_400(dataset_id)
    if dataset.user_id != current_user.id:
        flash("Access Denied.", "error")
        return redirect(url_for('index'))
        
    operation = request.form.get('operation')
    selected_columns = request.form.getlist('columns')
    
    if not selected_columns and operation not in ['pca']:
        flash("Please select at least one column to transform.", "error")
        return redirect(url_for('feature_engineering_page', dataset_id=dataset.id))
        
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    try:
        df = load_dataset(filepath)
        summary_msg = ""
        
        if operation == 'label_encode':
            df, summary_msg = apply_label_encoding(df, selected_columns)
        elif operation == 'one_hot':
            df, summary_msg = apply_one_hot_encoding(df, selected_columns)
        elif operation == 'standard_scale':
            df, summary_msg = apply_standard_scaling(df, selected_columns)
        elif operation == 'min_max_scale':
            df, summary_msg = apply_min_max_scaling(df, selected_columns)
        elif operation == 'pca':
            pca_components = int(request.form.get('pca_components', 2))
            if not selected_columns:
                selected_columns = [c['name'] for c in dataset.get_columns_info() if c['type'] == 'numeric']
            df, summary_msg = apply_pca(df, selected_columns, pca_components)
        elif operation == 'select_k_best':
            target_col = request.form.get('kbest_target')
            k_features = int(request.form.get('kbest_k', 2))
            df, summary_msg = apply_feature_selection(df, target_col, selected_columns, k_features)
            
        save_dataset(df, filepath)
        recalculate_dataset_meta(dataset, df)
        
        log = ActivityLog(user_id=current_user.id, action="Feature Engineering", details=summary_msg)
        db.session.add(log)
        db.session.commit()
        
        flash(summary_msg, "success")
    except Exception as e:
        logger.error(f"Feature Engineering Error: {str(e)}")
        flash(f"Failed to apply feature engineering: {str(e)}", "error")
        
    return redirect(url_for('feature_engineering_page', dataset_id=dataset.id))

# ----------------- UNSUPERVISED CLUSTERING -----------------

@app.route('/dashboard/dataset/<int:dataset_id>/clustering')
@login_required
def clustering_page(dataset_id):
    dataset = Dataset.query.get_or_400(dataset_id)
    if dataset.user_id != current_user.id:
        flash("Access Denied.", "error")
        return redirect(url_for('index'))
    return render_template('clustering.html', dataset=dataset, columns_info=dataset.get_columns_info())

@app.route('/clustering/elbow')
@login_required
def clustering_elbow():
    dataset_id = request.args.get('dataset_id', type=int)
    features = request.args.get('features', '').split(',')
    
    dataset = Dataset.query.get_or_400(dataset_id)
    if dataset.user_id != current_user.id:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 403
        
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    try:
        df = load_dataset(filepath)
        k_vals, inertias = compute_elbow_curve(df, features)
        plot_json = get_elbow_plot(k_vals, inertias)
        return jsonify({'success': True, 'plot_json': plot_json})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/clustering/train', methods=['POST'])
@login_required
def clustering_train():
    data = request.json
    dataset_id = data.get('dataset_id')
    features = data.get('features')
    algorithm = data.get('algorithm')
    
    dataset = Dataset.query.get_or_400(dataset_id)
    if dataset.user_id != current_user.id:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 403
        
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    try:
        df = load_dataset(filepath)
        
        if algorithm == 'kmeans':
            n_clusters = int(data.get('n_clusters', 3))
            df_res, summary = run_kmeans(df, features, n_clusters)
        else:
            eps = float(data.get('eps', 0.5))
            min_samples = int(data.get('min_samples', 5))
            df_res, summary = run_dbscan(df, features, eps, min_samples)
            
        save_dataset(df_res, filepath)
        recalculate_dataset_meta(dataset, df_res)
        
        plot_json = get_pca_cluster_plot(df_res, features)
        
        log = ActivityLog(user_id=current_user.id, action="Ran Clustering Model", details=f"Alg: {summary['algorithm']}, Clusters: {summary['n_clusters']}")
        db.session.add(log)
        db.session.commit()
        
        return jsonify({
            'success': True,
            'summary': summary,
            'plot_json': plot_json
        })
    except Exception as e:
        logger.error(f"Clustering Train Error: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

# ----------------- ADMIN CONTROL PANEL -----------------

@app.route('/admin')
@login_required
def admin_page():
    if not current_user.is_admin:
        flash("Access Denied. Administrator rights required.", "error")
        return redirect(url_for('dashboard_home'))
        
    users = User.query.all()
    datasets = Dataset.query.all()
    models_count = TrainedModel.query.count()
    logs = ActivityLog.query.order_by(ActivityLog.timestamp.desc()).all()
    
    return render_template(
        'admin.html',
        users=users,
        datasets=datasets,
        datasets_count=len(datasets),
        models_count=models_count,
        logs=logs
    )

@app.route('/admin/user/<int:user_id>/toggle-role', methods=['POST'])
@login_required
def admin_toggle_role(user_id):
    if not current_user.is_admin:
        flash("Access Denied.", "error")
        return redirect(url_for('dashboard_home'))
        
    user = User.query.get_or_400(user_id)
    if user.id == current_user.id:
        flash("You cannot toggle your own admin status.", "error")
        return redirect(url_for('admin_page'))
        
    user.is_admin = not user.is_admin
    db.session.commit()
    
    log = ActivityLog(user_id=current_user.id, action="Admin Role Toggle", details=f"User #{user.id} ({user.username}) Admin={user.is_admin}")
    db.session.add(log)
    db.session.commit()
    
    flash(f"Role updated successfully for {user.username}.", "success")
    return redirect(url_for('admin_page'))

@app.route('/admin/user/<int:user_id>/delete', methods=['POST'])
@login_required
def admin_delete_user(user_id):
    if not current_user.is_admin:
        flash("Access Denied.", "error")
        return redirect(url_for('dashboard_home'))
        
    user = User.query.get_or_400(user_id)
    if user.id == current_user.id:
        flash("You cannot delete your own logged-in admin account.", "error")
        return redirect(url_for('admin_page'))
        
    for dataset in user.datasets:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
            except Exception:
                pass
                
    db.session.delete(user)
    
    log = ActivityLog(user_id=current_user.id, action="Admin Deleted User", details=f"User #{user_id} ({user.username})")
    db.session.add(log)
    db.session.commit()
    
    flash(f"User account '{user.username}' deleted successfully.", "success")
    return redirect(url_for('admin_page'))

@app.route('/admin/dataset/<int:dataset_id>/delete', methods=['POST'])
@login_required
def admin_delete_dataset(dataset_id):
    if not current_user.is_admin:
        flash("Access Denied.", "error")
        return redirect(url_for('dashboard_home'))
        
    dataset = Dataset.query.get_or_400(dataset_id)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    if os.path.exists(filepath):
        try:
            os.remove(filepath)
        except Exception:
            pass
            
    db.session.delete(dataset)
    
    log = ActivityLog(user_id=current_user.id, action="Admin Force Deleted Dataset", details=f"Dataset #{dataset_id} ({dataset.original_name})")
    db.session.add(log)
    db.session.commit()
    
    flash(f"Dataset '{dataset.original_name}' force deleted.", "success")
    return redirect(url_for('admin_page'))

@app.route('/admin/clear-logs', methods=['POST'])
@login_required
def admin_clear_logs():
    if not current_user.is_admin:
        flash("Access Denied.", "error")
        return redirect(url_for('dashboard_home'))
        
    ActivityLog.query.delete()
    
    log = ActivityLog(user_id=current_user.id, action="Cleared System Logs", details="Cleared all event history.")
    db.session.add(log)
    db.session.commit()
    
    flash("Activity log console cleared.", "success")
    return redirect(url_for('admin_page'))

@app.route('/admin/logs')
@login_required
def admin_logs_page():
    if not current_user.is_admin:
        flash("Access Denied.", "error")
        return redirect(url_for('dashboard_home'))
    logs = ActivityLog.query.order_by(ActivityLog.timestamp.desc()).all()
    return render_template('admin_logs.html', logs=logs)

# ----------------- JWT TOKEN GENERATOR & FORGOT PASSWORD -----------------

import jwt
import datetime

@app.route('/api/auth/token', methods=['POST'])
def api_auth_token():
    auth_data = request.json
    if not auth_data or 'username' not in auth_data or 'password' not in auth_data:
        return jsonify({'error': 'Missing credentials'}), 400
        
    user = User.query.filter_by(username=auth_data['username']).first()
    if user and user.check_password(auth_data['password']):
        token = jwt.encode({
            'user_id': user.id,
            'exp': datetime.datetime.utcnow() + datetime.timedelta(hours=24)
        }, app.config['SECRET_KEY'], algorithm='HS256')
        
        return jsonify({'token': token})
        
    return jsonify({'error': 'Invalid credentials'}), 401

@app.route('/api/docs')
def api_docs():
    return render_template('api_docs.html')

@app.route('/forgot-password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        email = request.form.get('email')
        flash(f"A password reset link has been dispatched to {email}. (Simulation: check your terminal logs for the link)", "success")
        logger.info(f"RESET LINK SIMULATOR: http://localhost:5000/reset-password/simulation-token-12345")
        return redirect(url_for('login'))
    return render_template('forgot_password.html')

# ----------------- RUN SCRIPT -----------------

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
