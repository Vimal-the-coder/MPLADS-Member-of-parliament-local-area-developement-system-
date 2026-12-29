import os
from flask import Flask, redirect, url_for
from flask_login import LoginManager
from config import Config
from database.models import db, User, District, Constituency, ImplementingAgency, Project, RiskScore
from database.database import init_db
from ml.train_model import train_from_csv
from ml.predict import predict_anomalies
from ml.preprocessing import preprocess_pipeline
from datetime import datetime


def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)

    # Initialize Flask-SQLAlchemy DB
    db.init_app(app)

    # Initialize Flask-Login Manager
    login_manager = LoginManager()
    login_manager.login_view = 'auth.login'
    login_manager.login_message_category = 'warning'
    login_manager.init_app(app)

    @login_manager.user_loader
    def load_user(user_id):
        return User.query.get(int(user_id))

    with app.app_context():
        # Create database tables if not existing
        db.create_all()

        # Seed default admin/analyst user if empty
        seed_default_user()

        # Seed sample data from CSV if database has no projects
        seed_initial_data()

        # Train model if model file doesn't exist
        model_path = os.path.join(app.config['MODELS_FOLDER'], 'isolation_forest.pkl')
        sample_csv = os.path.join(app.root_path, 'data', 'sample_mplads.csv')
        if not os.path.exists(model_path) and os.path.exists(sample_csv):
            print("[APP] Model file not found. Auto-training initial Isolation Forest model...")
            try:
                train_result = train_from_csv(sample_csv, app.config['MODELS_FOLDER'])
                print(f"[APP] Initial model trained successfully: {train_result}")
            except Exception as e:
                print(f"[APP] Error auto-training initial model: {e}")

    # Register Blueprints
    from routes.auth import auth_bp
    from routes.dashboard import dashboard_bp
    from routes.projects import projects_bp
    from routes.analytics import analytics_bp
    from routes.upload import upload_bp
    from routes.reports import reports_bp
    from routes.api import api_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(projects_bp, url_prefix='/projects')
    app.register_blueprint(analytics_bp, url_prefix='/analytics')
    app.register_blueprint(upload_bp, url_prefix='/upload')
    app.register_blueprint(reports_bp, url_prefix='/reports')
    app.register_blueprint(api_bp, url_prefix='/api')

    @app.errorhandler(404)
    def page_not_found(e):
        return redirect(url_for('dashboard.index'))

    return app


def seed_default_user():
    """Create default analyst account if no users exist."""
    if User.query.count() == 0:
        admin = User(
            name='Senior Financial Analyst',
            email='admin@mpladguard.gov.in',
            role='analyst',
            department='MoSPI / Fund Audit Cell'
        )
        admin.set_password('admin123')
        db.session.add(admin)
        db.session.commit()
        print("[APP] Default admin user created (admin@mpladguard.gov.in / admin123)")


def seed_initial_data():
    """Seed sample projects from data/sample_mplads.csv if database is empty."""
    if Project.query.count() > 0:
        return

    csv_path = os.path.join(os.path.dirname(__file__), 'data', 'sample_mplads.csv')
    if not os.path.exists(csv_path):
        print(f"[APP] Sample CSV not found at {csv_path}")
        return

    print("[APP] Seeding initial dataset into database...")
    success, pre_result = preprocess_pipeline(csv_path)
    if not success:
        print(f"[APP] Data preprocessing failed during seeding: {pre_result.get('error')}")
        return

    df = pre_result['dataframe']

    # First train model if needed so we can compute predictions
    models_dir = os.path.join(os.path.dirname(__file__), 'models')
    train_from_csv(csv_path, models_dir)
    pred_result = predict_anomalies(df, models_dir)

    if not pred_result['success']:
        print(f"[APP] Prediction failed during seeding: {pred_result.get('error')}")
        return

    df = pred_result['dataframe']

    # Insert into database
    district_cache = {}
    constituency_cache = {}
    agency_cache = {}

    for _, row in df.iterrows():
        # Get or create District
        dist_name = str(row.get('district', 'Unknown')).strip()
        state_name = str(row.get('state', 'Unknown')).strip()
        dist_key = (dist_name, state_name)
        if dist_key not in district_cache:
            dist = District.query.filter_by(district_name=dist_name, state=state_name).first()
            if not dist:
                dist = District(district_name=dist_name, state=state_name)
                db.session.add(dist)
                db.session.flush()
            district_cache[dist_key] = dist.district_id
        district_id = district_cache[dist_key]

        # Get or create Constituency
        const_name = str(row.get('constituency', 'Unknown')).strip()
        const_key = (const_name, state_name)
        if const_key not in constituency_cache:
            const = Constituency.query.filter_by(constituency_name=const_name, state=state_name).first()
            if not const:
                const = Constituency(constituency_name=const_name, state=state_name, district_id=district_id)
                db.session.add(const)
                db.session.flush()
            constituency_cache[const_key] = const.constituency_id
        constituency_id = constituency_cache[const_key]

        # Get or create Agency
        agency_name = str(row.get('agency', 'Unknown')).strip()
        if agency_name not in agency_cache:
            agency = ImplementingAgency.query.filter_by(agency_name=agency_name).first()
            if not agency:
                agency = ImplementingAgency(agency_name=agency_name)
                db.session.add(agency)
                db.session.flush()
            agency_cache[agency_name] = agency.agency_id
        agency_id = agency_cache[agency_name]

        # Dates
        start_date = row.get('start_date') if pd_not_null(row.get('start_date')) else None
        completion_date = row.get('completion_date') if pd_not_null(row.get('completion_date')) else None
        
        # Project Code
        p_code = str(row.get('project_id')).strip()

        project = Project(
            project_code=p_code,
            project_name=f"{row.get('project_type', 'Project')} in {dist_name}",
            project_type=str(row.get('project_type', 'Other')),
            district_id=district_id,
            constituency_id=constituency_id,
            implementing_agency_id=agency_id,
            sanctioned_amount=float(row.get('sanctioned_amount', 0)),
            released_amount=float(row.get('released_amount', 0)),
            expenditure=float(row.get('expenditure', 0)),
            expenditure_ratio=float(row.get('expenditure_ratio', 0)),
            remaining_amount=float(row.get('remaining_amount', 0)),
            start_date=start_date.date() if hasattr(start_date, 'date') else None,
            end_date=completion_date.date() if hasattr(completion_date, 'date') else None,
            completion_delay_days=int(row.get('completion_delay_days', 0)),
            status=str(row.get('status', 'In Progress'))
        )
        db.session.add(project)
        db.session.flush()

        # Risk score
        risk = RiskScore(
            project_id=project.project_id,
            risk_score=float(row.get('risk_score', 0.0)),
            risk_category=str(row.get('risk_category', 'LOW')),
            prediction=int(row.get('prediction', 1)),
            anomaly_details=str(row.get('anomaly_details', '')),
            model_version=str(row.get('model_version', 'IF-v1.0'))
        )
        db.session.add(risk)

    db.session.commit()
    print(f"[APP] Initial seeding complete. Added {len(df)} projects to database.")


def pd_not_null(val):
    if val is None:
        return False
    try:
        import pandas as pd
        return not pd.isna(val)
    except Exception:
        return True


if __name__ == '__main__':
    app = create_app()
    app.run(debug=True, port=5000)
