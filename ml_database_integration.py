"""
MPLAD-Guard: ML -> Database Integration
Run from the project root:
    python ml_database_integration.py
"""

from datetime import datetime

from app import create_app
from database.database import db
from database.models import District, Constituency, ImplementingAgency, Project, RiskScore
from ml.preprocessing import preprocess_pipeline
from ml.predict import predict_anomalies


def get_or_create_district(state, name):
    obj = District.query.filter_by(state=state, district_name=name).first()
    if obj is None:
        obj = District(state=state, district_name=name)
        db.session.add(obj)
        db.session.flush()
    return obj


def get_or_create_constituency(state, name, district_id):
    obj = Constituency.query.filter_by(
        state=state, constituency_name=name
    ).first()
    if obj is None:
        obj = Constituency(
            state=state,
            constituency_name=name,
            district_id=district_id,
        )
        db.session.add(obj)
        db.session.flush()
    return obj


def get_or_create_agency(name):
    obj = ImplementingAgency.query.filter_by(agency_name=name).first()
    if obj is None:
        obj = ImplementingAgency(agency_name=name)
        db.session.add(obj)
        db.session.flush()
    return obj


def parse_date(value):
    try:
        if hasattr(value, "to_pydatetime"):
            return value.to_pydatetime()
        return datetime.fromisoformat(str(value))
    except (ValueError, TypeError):
        return None


def save_predictions(df):
    created_projects = 0

    for _, row in df.iterrows():
        district = get_or_create_district(
            str(row["state"]), str(row["district"])
        )
        constituency = get_or_create_constituency(
            str(row["state"]),
            str(row["constituency"]),
            district.district_id,
        )
        agency = get_or_create_agency(str(row["agency"]))

        project = Project.query.filter_by(
            project_code=str(row["project_id"])
        ).first()

        if project is None:
            project = Project(project_code=str(row["project_id"]))
            db.session.add(project)
            db.session.flush()
            created_projects += 1

        project.project_name = f"Project {row['project_id']}"
        project.project_type = str(row["project_type"])
        project.district_id = district.district_id
        project.constituency_id = constituency.constituency_id
        project.implementing_agency_id = agency.agency_id
        project.sanctioned_amount = float(row["sanctioned_amount"])
        project.released_amount = float(row["released_amount"])
        project.expenditure = float(row["expenditure"])
        project.expenditure_ratio = float(row["expenditure_ratio"])
        project.remaining_amount = float(row["remaining_amount"])
        project.start_date = parse_date(row["start_date"])
        project.end_date = parse_date(row["completion_date"])
        project.completion_delay_days = int(row["completion_delay_days"])
        project.status = str(row["status"])

        risk = RiskScore.query.filter_by(project_id=project.project_id).first()
        if risk is None:
            risk = RiskScore(project_id=project.project_id)
            db.session.add(risk)

        risk.risk_score = float(row["risk_score"])
        risk.risk_category = str(row["risk_category"])
        risk.prediction = int(row["prediction"])
        risk.anomaly_details = str(row["anomaly_details"])
        risk.model_version = str(row["model_version"])

    db.session.commit()

    return {
        "projects_created": created_projects,
        "risk_scores_saved": len(df),
        "total_processed": len(df),
    }


def run_integration(csv_path="data/sample_mplads.csv"):
    app = create_app()

    with app.app_context():
        ok, result = preprocess_pipeline(csv_path)
        if not ok:
            return {"success": False, "stage": "preprocessing",
                    "error": result.get("error")}

        prediction = predict_anomalies(result["dataframe"])
        if not prediction.get("success"):
            return {"success": False, "stage": "prediction",
                    "error": prediction.get("error")}

        saved = save_predictions(prediction["dataframe"])

        return {
            "success": True,
            "total_projects": prediction["total_projects"],
            "anomalies": prediction["anomalies"],
            "normal": prediction["normal"],
            "high_risk": prediction["high_risk"],
            "model_version": prediction["model_version"],
            "database": saved,
        }


if __name__ == "__main__":
    print(run_integration())
