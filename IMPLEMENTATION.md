# MPLAD-Guard — Implementation Document

**AI/ML-Based Public Fund Monitoring System for MPLADS Project Expenditure**

Unsupervised anomaly detection over MPLADS (Members of Parliament Local Area Development Scheme) project expenditure and timeline data using an Isolation Forest model, served through a Flask web application.

| Field | Value |
|---|---|
| Document type | Implementation / As-Built Specification |
| System | MPLAD-Guard |
| Entry points | `run.py` (primary), `app.py` (module + `python app.py`) |
| Application server | Flask 3.1.1, host `127.0.0.1`, port `5000` |
| Persistence | SQLite via Flask-SQLAlchemy 3.1.1 (`instance/mplad_guard.db`) |
| ML model version | `IF-v1.0` (retrain writes `IF-v1.1`) |
| Default account | `admin@mpladguard.gov.in` / `admin123` (role: `analyst`) |
| Verified dataset | 200 projects, 200 risk scores, 103 districts, 198 constituencies, 7 agencies |

> This document is the **as-built** description of the system. It is grounded in a full read of every source file in the repository plus runtime verification of installed packages, on-disk folders, and the live SQLite database. Section 12 reconciles this as-built state against the original proposed plan and lists the deltas.

---

## 1. Executive Summary

MPLAD-Guard ingests MPLADS project records (CSV upload, or seeded from a bundled sample dataset), runs them through a preprocessing → feature-engineering → Isolation Forest pipeline, converts the model's `decision_function` output into a normalized **0–100 risk score**, classifies each record into **LOW / MEDIUM / HIGH / CRITICAL**, generates a human-readable anomaly rationale, and persists the results in a relational schema. A dark-themed, glassmorphic web UI provides an executive dashboard, a filterable project directory, per-project risk detail, an ML engine control centre (with retraining), dataset ingestion, and an audit/report export.

### 1.1 Core capabilities

| Capability | Where implemented |
|---|---|
| CSV validation, cleaning, imputation | `ml/preprocessing.py` |
| Financial / time / categorical feature generation | `ml/feature_engineering.py` |
| Model training + artifact persistence | `ml/train_model.py` |
| Inference, 0–100 risk scoring, explainability text | `ml/predict.py` |
| App factory, auto-seed, auto-train on first boot | `app.py` |
| 8-table relational schema | `database/models.py` |
| Auth (login/logout/profile) | `routes/auth.py` |
| Dashboard aggregation + HTML render | `routes/dashboard.py` |
| Project list / detail / create (with live scoring) | `routes/projects.py` |
| CSV bulk ingestion + DB upsert | `routes/upload.py` |
| JSON stats/chart endpoints | `routes/api.py` |
| Model retraining from DB records | `routes/analytics.py` |
| CSV audit export + audit log view | `routes/reports.py` |
| Premium dark UI + Chart.js + drag-drop upload | `templates/*`, `static/*` |

### 1.2 High-level architecture

```mermaid
graph TD
    A["Browser (analyst)"] -->|HTTP / session cookie| B["Flask app factory (app.py)"]

    B --> C["auth_bp  /login /logout /profile"]
    B --> D["dashboard_bp  /"]
    B --> E["projects_bp  /projects/*"]
    B --> F["upload_bp  /upload/"]
    B --> G["analytics_bp  /analytics/*"]
    B --> H["reports_bp  /reports/*"]
    B --> I["api_bp  /api/stats/*"]

    F --> J["ml.preprocessing.preprocess_pipeline"]
    J --> K["ml.predict.predict_anomalies"]
    K --> L["Feature engineering + IsolationForest + risk scoring"]
    L --> M["SQLAlchemy models"]

    E --> M
    D --> M
    G --> M
    H --> M
    I --> M

    M --> N["Jinja2 templates + Chart.js / static assets"]
    N --> A
```

### 1.3 Runtime state (verified)

```
instance/mplad_guard.db
  constituencies          : 198
  districts               : 103
  documents               : 0
  implementing_agencies   : 7
  logs                    : 4
  projects                : 200
  risk_scores             : 200
  users                   : 1
models/isolation_forest.pkl   (present)
data/sample_mplads.csv        (present, 200 records)
uploads/                      (does not exist — created on first upload)
reports/                      (does not exist — not used by current code)
```

---

## 2. Technology Stack

### 2.1 Installed / declared dependencies (`requirements.txt`, verified importable)

| Package | Declared version | Purpose |
|---|---|---|
| Flask | 3.1.1 | Web framework, routing, templating host |
| Flask-SQLAlchemy | 3.1.1 | ORM + session management over SQLite |
| Flask-Login | 0.6.3 | Session-based authentication, `current_user`, `@login_required` |
| pandas | 2.2.3 | CSV parsing, dataframe cleaning, feature transforms |
| numpy | 2.1.3 | Vectorized numeric ops (ratios, clipping, normalization) |
| scikit-learn | 1.6.1 | `IsolationForest`, `LabelEncoder`, `StandardScaler` |
| joblib | 1.4.2 | Serializing the fitted model bundle to `.pkl` |
| python-dotenv | 1.1.0 | Loads `.env` into `os.environ` |
| Werkzeug | 3.1.3 | Password hashing (`generate_password_hash`), `secure_filename` |
| openpyxl | 3.1.5 | Installed for Excel support — **not currently used** by any route |

**Not present:** `reportlab` (named in the original plan for PDF export, but it is neither declared nor imported anywhere). No PDF generation exists in the codebase.

### 2.2 Front-end

| Asset | Source | Notes |
|---|---|---|
| Bootstrap 5.3.2 CSS/JS | jsDelivr CDN | Grid, utilities, dismissible alerts, accordion-less layout |
| Bootstrap Icons 1.11.1 | jsDelivr CDN | All UI iconography (no emoji used as UI affordance) |
| Chart.js 4.4.1 | jsDelivr CDN | Doughnut (risk distribution) + bar (state risk) |
| Outfit / Plus Jakarta Sans | Google Fonts | Heading + body typefaces |
| `static/css/style.css` | Local | Complete custom design system (dark glassmorphism) |
| `static/js/main.js` | Local | Chart bootstrap, alert auto-dismiss, drag-drop upload |

---

## 3. Repository Structure (as-built)

```
SIH/                                  # project root == Flask root_path
├── app.py                            # App factory, seeding, auto-train, blueprint registration
├── run.py                            # Thin server launcher (imports create_app)
├── config.py                         # Config class loaded from .env
├── requirements.txt                  # Pinned Python dependencies
├── .env                              # SECRET_KEY, DATABASE_URL, DEBUG, UPLOAD_FOLDER, MAX_CONTENT_LENGTH
│
├── database/
│   ├── __init__.py                   # package marker
│   ├── models.py                     # SQLAlchemy db + 8 models
│   └── database.py                   # init_db(), add_log(), safe_commit()
│
├── ml/
│   ├── __init__.py                   # package marker
│   ├── preprocessing.py              # validate_csv, validate_data_quality, clean_data, preprocess_pipeline
│   ├── feature_engineering.py        # financial/time/categorical features, scaler, select features
│   ├── train_model.py                # train_isolation_forest, save_model, train_from_csv
│   └── predict.py                    # load_model, normalize_anomaly_score, classify_risk,
│                                     # generate_anomaly_details, predict_anomalies
│
├── routes/
│   ├── __init__.py                   # package marker
│   ├── auth.py                       # auth_bp      (no url_prefix)
│   ├── dashboard.py                  # dashboard_bp (no url_prefix, route '/')
│   ├── projects.py                   # projects_bp  (/projects)
│   ├── upload.py                     # upload_bp    (/upload)
│   ├── analytics.py                  # analytics_bp (/analytics)
│   ├── reports.py                    # reports_bp   (/reports)
│   └── api.py                        # api_bp       (/api)
│
├── templates/
│   ├── base.html                     # Master layout: sidebar, topbar, flashes, asset includes
│   ├── dashboard.html                # KPI grid + 2 charts + critical projects table
│   ├── upload.html                   # Drag-drop zone + required CSV schema table
│   ├── analytics.html                # Model status, retrain action, feature-space table
│   ├── reports.html                  # Risk summary + audit log + CSV export
│   ├── auth/
│   │   ├── login.html                # Login form + quick demo credential fill
│   │   └── profile.html              # User card + personal activity log
│   └── projects/
│       ├── list.html                 # Filter/search/sort + paginated table
│       ├── detail.html               # Financials, risk gauge, anomaly rationale, metadata
│       └── form.html                 # New-project registration form
│
├── static/
│   ├── css/style.css                  # Full custom design system
│   └── js/main.js                     # Chart.js wiring, dropzone, alert dismissal
│
├── data/
│   └── sample_mplads.csv              # 200-record demo dataset (incl. deliberate anomalies)
│
├── models/
│   └── isolation_forest.pkl           # joblib bundle: model + scaler + encoders + feature_names + version
│
├── instance/
│   └── mplad_guard.db                 # SQLite database (Flask-SQLAlchemy instance path)
│
├── uploads/                           # Created at runtime by routes/upload.py (os.makedirs)
└── reports/                           # Configured in config.py; not created/used by code
```

> **Note on path resolution:** `config.py` computes `UPLOAD_FOLDER`, `MODELS_FOLDER`, and `REPORTS_FOLDER` as absolute paths anchored to the directory of `config.py` (the project root). `DATABASE_URL=sqlite:///mplad_guard.db` is a *relative* SQLite URI, so Flask-SQLAlchemy resolves it under the **instance folder** (`instance/mplad_guard.db`) rather than the project root.
---

## 4. Configuration & Environment

### 4.1 `config.py`

Loads environment variables via `python-dotenv` (`load_dotenv()` at import time) and exposes a single `Config` class consumed by the app factory via `app.config.from_object(Config)`.

| Attribute | Source | Default (if env missing) | Effective value |
|---|---|---|---|
| `SECRET_KEY` | `SECRET_KEY` | `'fallback-secret-key'` | `mplad-guard-secret-key-change-in-production-2026` |
| `SQLALCHEMY_DATABASE_URI` | `DATABASE_URL` | `sqlite:///mplad_guard.db` | `sqlite:///mplad_guard.db` → `instance/mplad_guard.db` |
| `SQLALCHEMY_TRACK_MODIFICATIONS` | — | `False` | `False` |
| `UPLOAD_FOLDER` | `UPLOAD_FOLDER` | `uploads` | `<root>/uploads` (absolute) |
| `MAX_CONTENT_LENGTH` | `MAX_CONTENT_LENGTH` | `16 * 1024 * 1024` | `16777216` (16 MB) |
| `ALLOWED_EXTENSIONS` | — | — | `{'csv'}` |
| `MODELS_FOLDER` | — | — | `<root>/models` (absolute) |
| `REPORTS_FOLDER` | — | — | `<root>/reports` (absolute) |
| `MODEL_VERSION` | — | — | `'IF-v1.0'` |
| `DEBUG` | `DEBUG` | `False` | `True` |

`UPLOAD_FOLDER`, `MODELS_FOLDER`, and `REPORTS_FOLDER` are built as
`os.path.join(os.path.abspath(os.path.dirname(__file__)), <subdir>)`, i.e. anchored to the directory containing `config.py` — the project root — regardless of the process working directory.

### 4.2 `.env`

```
SECRET_KEY=mplad-guard-secret-key-change-in-production-2026
DATABASE_URL=sqlite:///mplad_guard.db
DEBUG=True
UPLOAD_FOLDER=uploads
MAX_CONTENT_LENGTH=16777216
```

> `SECRET_KEY` is committed in plaintext and used for session signing/CSRF context. Acceptable for a demo; must be replaced with a secret-managed value before any real deployment.

---

## 5. Application Factory & Startup Sequence

### 5.1 `app.py` — `create_app(config_class=Config)`

Executed steps, in order:

1. **Instantiate Flask app**, load `Config` (`app = Flask(__name__)`, `app.config.from_object(...)`).
2. **Initialise the ORM**: `db.init_app(app)` (the `db` singleton is defined in `database/models.py`).
3. **Initialise Flask-Login**: sets `login_view='auth.login'`, flash category `warning`, `login_manager.init_app(app)`, and registers the `user_loader` callback that returns `User.query.get(int(user_id))`.
4. **Within an app context** (`with app.app_context()`):
   - `db.create_all()` — creates any missing tables (idempotent; does **not** migrate existing schema).
   - `seed_default_user()` — if `User.query.count() == 0`, inserts a default analyst account:
     - name `Senior Financial Analyst`, email `admin@mpladguard.gov.in`, role `analyst`, department `MoSPI / Fund Audit Cell`, password `admin123` (hashed with Werkzeug).
   - `seed_initial_data()` — if `Project.query.count() == 0`:
     - Runs `preprocess_pipeline('data/sample_mplads.csv')`.
     - Runs `train_from_csv(...)` to (re)build `models/isolation_forest.pkl`.
     - Runs `predict_anomalies(df, models_dir)`.
     - Upserts Districts, Constituencies and Agencies with in-memory caches, then inserts each `Project` and its `RiskScore`.
   - **Auto-train guard**: if `models/isolation_forest.pkl` is absent *and* the sample CSV exists, calls `train_from_csv(...)` so a loadable model always exists on first boot.
5. **Register blueprints**:

   | Blueprint | Module | URL prefix |
   |---|---|---|
   | `auth_bp` | `routes.auth` | *(none)* |
   | `dashboard_bp` | `routes.dashboard` | *(none)* |
   | `projects_bp` | `routes.projects` | `/projects` |
   | `analytics_bp` | `routes.analytics` | `/analytics` |
   | `upload_bp` | `routes.upload` | `/upload` |
   | `reports_bp` | `routes.reports` | `/reports` |
   | `api_bp` | `routes.api` | `/api` |

6. **404 handler**: `@app.errorhandler(404)` redirects to `dashboard.index` (so unknown URLs do not show Flask's default page).

Helpers defined at module scope in `app.py`:

| Helper | Responsibility |
|---|---|
| `seed_default_user()` | Creates the default analyst if the users table is empty |
| `seed_initial_data()` | Bootstraps projects + risk scores from the sample CSV when the DB is empty |
| `pd_not_null(val)` | NaN-safe null check used while reading dataframe cells |

### 5.2 `run.py`

```python
from app import create_app
app = create_app()
if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)
```

Prints two `[SERVER]` banner lines and starts the dev server. `app.py` additionally supports `python app.py` (`app.run(debug=True, port=5000)`), so **either entry point works**.

### 5.3 `database/database.py`

| Function | Behaviour |
|---|---|
| `init_db(app)` | `db.init_app(app)` + `db.create_all()` inside an app context. Exported but **not called** by `app.py` (the factory performs these steps inline). |
| `add_log(user_id, action, description)` | Inserts a `Log` row with `datetime.utcnow()` and commits; rolls back and prints on exception. Used by auth, upload, projects, analytics. |
| `safe_commit()` | Commits the session, returning `True`/`False`; rolls back and logs on error. Available helper; not currently referenced by the routes. |

---

## 6. Database Layer (SQLAlchemy / SQLite)

`database/models.py` defines the `db = SQLAlchemy()` singleton and **8** ORM models. Every table name is explicit via `__tablename__`; primary keys are integer autoincrement; timestamps default to `datetime.utcnow`.

### 6.1 Entity–Relationship overview

```mermaid
erDiagram
    DISTRICTS ||--o{ CONSTITUENCIES : contains
    DISTRICTS ||--o{ PROJECTS : located_in
    CONSTITUENCIES ||--o{ PROJECTS : represents
    IMPLEMENTING_AGENCIES ||--o{ PROJECTS : executes
    PROJECTS ||--o{ RISK_SCORES : scored_by
    PROJECTS ||--o{ DOCUMENTS : attaches
    USERS ||--o{ LOGS : performs

    DISTRICTS {
        int district_id PK
        string district_name
        string state
        string region
    }
    CONSTITUENCIES {
        int constituency_id PK
        string constituency_name
        string state
        int district_id FK
    }
    IMPLEMENTING_AGENCIES {
        int agency_id PK
        string agency_name
        string agency_type
        string contact_info
    }
    PROJECTS {
        int project_id PK
        string project_code
        int district_id FK
        int constituency_id FK
        int implementing_agency_id FK
        float sanctioned_amount
        float released_amount
        float expenditure
        float expenditure_ratio
        float remaining_amount
        date start_date
        date end_date
        int completion_delay_days
        string status
    }
    RISK_SCORES {
        int risk_id PK
        int project_id FK
        float risk_score
        string risk_category
        int prediction
        text anomaly_details
        string model_version
    }
    DOCUMENTS {
        int document_id PK
        int project_id FK
        string document_type
        string file_path
    }
    LOGS {
        int log_id PK
        int user_id FK
        string action
        text description
    }
    USERS {
        int user_id PK
        string email
        string password_hash
        string role
        string department
    }
```

### 6.2 Model reference

#### `User` (`users`) — `UserMixin` for Flask-Login
| Column | Type | Constraints |
|---|---|---|
| `user_id` | Integer | PK, autoincrement |
| `name` | String(100) | NOT NULL |
| `email` | String(100) | UNIQUE, NOT NULL |
| `password_hash` | String(255) | NOT NULL |
| `role` | String(50) | NOT NULL, default `analyst` |
| `department` | String(100) | nullable |
| `last_login` | DateTime | nullable |
| `created_at` | DateTime | default `utcnow` |

Methods: `get_id()` → `str(self.user_id)` (required override for Flask-Login), `set_password(pw)` / `check_password(pw)` via Werkzeug. Relationship: `logs` (dynamic).

#### `District` (`districts`)
`district_id` (PK), `district_name` (NOT NULL), `state` (NOT NULL), `region` (nullable). Relationships: `projects`, `constituencies` (both dynamic).

#### `Constituency` (`constituencies`)
`constituency_id` (PK), `constituency_name` (NOT NULL), `state` (NOT NULL), `district_id` (FK → `districts`, nullable). Relationship: `projects`.

#### `ImplementingAgency` (`implementing_agencies`)
`agency_id` (PK), `agency_name` (NOT NULL), `agency_type` (nullable), `contact_info` (nullable). Relationship: `projects`.

#### `Project` (`projects`)
| Column | Type | Notes |
|---|---|---|
| `project_id` | Integer | PK |
| `project_code` | String(50) | UNIQUE, NOT NULL (natural key from CSV `project_id`) |
| `district_id` | FK → districts | nullable |
| `constituency_id` | FK → constituencies | nullable |
| `implementing_agency_id` | FK → implementing_agencies | nullable |
| `project_name` | String(255) | synthesised as `"{project_type} in {district}"` |
| `project_type` | String(100) | |
| `sanctioned_amount` | Float | default 0.0 |
| `released_amount` | Float | default 0.0 |
| `expenditure` | Float | default 0.0 |
| `expenditure_ratio` | Float | default 0.0 |
| `remaining_amount` | Float | default 0.0 |
| `start_date` | Date | |
| `end_date` | Date | (from CSV `completion_date`) |
| `completion_delay_days` | Integer | default 0 |
| `status` | String(50) | default `In Progress` |
| `created_at` | DateTime | default `utcnow` |

Relationships: `risk_scores`, `documents` (dynamic). Method `to_dict()` returns a flat API-ready dict including the **latest** risk score (`risk_scores.order_by(RiskScore.detected_at.desc()).first()`), joining district/constituency/agency names.

#### `RiskScore` (`risk_scores`)
`risk_id` (PK), `project_id` (FK, NOT NULL), `risk_score` (Float, NOT NULL, default 0.0), `risk_category` (String(20), NOT NULL, default `LOW`), `prediction` (Integer; `1` = normal, `-1` = anomaly), `anomaly_details` (Text), `model_version` (String(20), default `IF-v1.0`), `detected_at` (DateTime, default `utcnow`). Has `to_dict()`.

#### `Document` (`documents`)
`document_id` (PK), `project_id` (FK, NOT NULL), `document_type` (String(50)), `file_path` (String(255), NOT NULL), `uploaded_at` (DateTime). **No route reads or writes this table** — schema exists, feature is not wired (0 rows).

#### `Log` (`logs`)
`log_id` (PK), `user_id` (FK → users, nullable), `action` (String(100), NOT NULL), `description` (Text), `timestamp` (DateTime, default `utcnow`). Back-referenced by `User.logs`.

### 6.3 Recurring query patterns

- **Latest-risk lookup:** `RiskScore.query.filter_by(project_id=...).order_by(RiskScore.detected_at.desc()).first()` (used in `Project.to_dict`, `projects.detail`).
- **Risk counts:** `db.session.query(RiskScore.risk_category, func.count(RiskScore.risk_id)).group_by(...)` normalised into a `{LOW, MEDIUM, HIGH, CRITICAL}` dict.
- **Project listing join:** `Project` ⟕ `RiskScore` (outer) ⟕ `District` (outer), then filter/sort/paginate.
- **State aggregation:** `District.state` grouped with `count`, `sum(sanctioned)`, `sum(expenditure)`.
---

## 7. ML Pipeline

The pipeline is a linear chain of four modules. `preprocess_pipeline` → `feature_engineering_pipeline` → (`train_isolation_forest` OR the loaded model) → `predict_anomalies`. All stages operate on a pandas `DataFrame` and are shared between training, batch upload, single-project creation, and DB-backed retraining.

### 7.1 Stage 1 — Preprocessing (`ml/preprocessing.py`)

**Canonical CSV schema** (`REQUIRED_COLUMNS`):

```
project_id, state, district, constituency, project_type,
sanctioned_amount, released_amount, expenditure, status,
start_date, completion_date, agency
```

**`validate_csv(file_path)` → `(is_valid, message, df|None)`**
1. `pd.read_csv` (returns a friendly error string on parse failure).
2. Rejects empty files.
3. Normalises headers: `strip()` → `lower()` → spaces→underscores. (So `"Sanctioned Amount"` and `sanctioned_amount` both map to `sanctioned_amount`.)
4. Rejects the file if any `REQUIRED_COLUMNS` are missing (lists them).
5. Rejects duplicate `project_id` values (lists up to 10).
6. Rejects datasets with fewer than **5** rows (the ML minimum).

**`validate_data_quality(df)` → `(df, report)`**
- Reports missing values in `project_id`, `sanctioned_amount`, `expenditure`.
- Coerces the three `NUMERIC_COLUMNS` with `pd.to_numeric(errors='coerce')`; counts negatives, warns, and clamps them to `0`.
- Parses `DATE_COLUMNS` (`start_date`, `completion_date`) with `errors='coerce'`; warns on invalid/missing.
- Returns a report dict: `total_records`, `issues[]`, `warnings[]`, `invalid_rows[]`, `records_after_cleaning`.

**`clean_data(df)` → `(df, duplicates_removed)`**
- Strips whitespace on all object columns.
- Median-imputes missing numeric values.
- Parses dates.
- Fills missing categoricals with `'Unknown'` (also replaces literal `'nan'`).
- Drops duplicate `project_id` rows (keeps first); returns the number removed.

**`preprocess_pipeline(file_path)` → `(success, result)`**
Composes the three steps and returns a `result` dict containing `dataframe`, `total_records`, `records_after_cleaning`, `duplicates_removed`, `issues`, `warnings`, `message`. On failure returns `(False, {'error': message})`.

### 7.2 Stage 2 — Feature Engineering (`ml/feature_engineering.py`)

**`create_financial_features(df)`**
| Feature | Formula | Guard |
|---|---|---|
| `remaining_amount` | `sanctioned_amount - expenditure` | — |
| `expenditure_ratio` | `expenditure / sanctioned_amount` | `sanctioned>0` else `0.0`; clipped to `≤ 5.0` |
| `released_to_sanctioned_ratio` | `released_amount / sanctioned_amount` | `sanctioned>0` else `0.0`; clipped `≤ 5.0` |
| `cost_deviation` | `|expenditure − sanctioned| / sanctioned` | `sanctioned>0` else `0.0` |

**`create_time_features(df)`**
| Feature | Derivation |
|---|---|
| `project_duration_days` | `completion_date − start_date` in days; `NaN→0`; clipped `≥ 0` |
| `completion_delay_days` | `project_duration_days − median(duration per project_type)` (falls back to overall median); `NaN→0` |
| `start_year` | year of `start_date` (fallback 2024) |
| `start_month` | month of `start_date` (fallback 1) |

**`encode_categorical_features(df)` → `(df, encoders)`**
Fits a `sklearn.preprocessing.LabelEncoder` for each of
`state, district, constituency, project_type, agency, status` and writes `<col>_encoded` columns. Returns the fitted encoders as a dict.

**`select_ml_features(df)` → `(X, feature_names)`**
The 14-column feature vector (only those present are used):

```
sanctioned_amount, released_amount, expenditure, expenditure_ratio,
remaining_amount, cost_deviation, released_to_sanctioned_ratio,
project_duration_days, completion_delay_days, start_month,
state_encoded, district_encoded, project_type_encoded, agency_encoded
```

**`scale_features(X, scaler=None)` → `(X_scaled, scaler)`**
`StandardScaler` fit on the training matrix when `scaler is None`, otherwise `transform` (inference path).

**`feature_engineering_pipeline(df)`**
Creates financial → time features, encodes categoricals, selects + `fillna(0)` the feature matrix, scales it, and returns `{dataframe, feature_matrix, feature_names, raw_features, scaler, encoders}`.

> **Important load-order note:** `predict_anomalies` re-runs `create_financial_features` / `create_time_features` / `encode_categorical_features` on the incoming frame and then applies the **persisted** scaler. Encoders are refit per call, but because scaled encoded columns feed the model, feature *ordering and count* remain consistent with training.

### 7.3 Stage 3 — Training (`ml/train_model.py`)

**`train_isolation_forest(X, n_estimators=200, contamination='auto', random_state=42)`**
```python
IsolationForest(n_estimators=200, contamination='auto',
                random_state=42, n_jobs=-1, verbose=0).fit(X)
```
Returns the fitted estimator and prints a one-line training summary.

**`save_model(model, scaler, encoders, feature_names, models_dir, version)`**
Serialises a single joblib **bundle** to `<models_dir>/isolation_forest.pkl`:
```python
{'model': ..., 'scaler': ..., 'encoders': ...,
 'feature_names': [...], 'version': 'IF-v1.0'}
```

**`train_from_csv(csv_path, models_dir, version)`**
End-to-end: preprocess → feature-engineer → fit → save → compute in-sample predictions and `decision_function` scores. Returns `{success, model_path, version, total_samples, n_features, n_anomalies, n_normal, anomaly_percentage, feature_names}`.

### 7.4 Stage 4 — Inference & Risk Scoring (`ml/predict.py`)

**`load_model(models_dir)`** — loads the `.pkl` bundle, or returns `None` if it is missing.

**`normalize_anomaly_score(raw_scores)`** — converts `decision_function` output (higher = more normal, lower/negative = more anomalous) to a 0–100 scale:
1. Invert: `inverted = -raw_scores`.
2. Min–max normalise to `[0, 100]`; if the range is zero, return `50.0` for every record.
3. Round to 2 decimals.

The score is therefore **relative to the uploaded batch**, not an absolute probability.

**`classify_risk(score)`** — thresholds:

| Category | Score range |
|---|---|
| `LOW` | 0–25 |
| `MEDIUM` | 26–50 |
| `HIGH` | 51–75 |
| `CRITICAL` | 76–100 |

**`generate_anomaly_details(row, feature_names, raw_features_row, df_stats)`** — rule-based explainability. Emits a `; `-joined rationale from whichever hold true:

- `expenditure_ratio > 1.1` → "over-expenditure"; `< 0.1` → "under-utilization".
- `cost_deviation > 0.5` → cost deviation percentage.
- `released_to_sanctioned_ratio > 1.5` → releases exceed sanction; `< 0.3` → low release.
- `project_duration_days > 500` → unusually long; `< 30` **and** `sanctioned_amount > 2,000,000` → short duration for a high-value project.
- `completion_delay_days > 120` → significant delay.
- `sanctioned_amount > 10,000,000` → unusually high sanction.
- Fallback: "Multiple minor deviations from normal patterns detected by ML model".

**`predict_anomalies(df, models_dir)` → result dict**
1. `load_model` (error if absent).
2. Re-engineer features and `scaler.transform`.
3. `model.predict` → `prediction` (`1` normal / `-1` anomaly); `model.decision_function` → scores.
4. `normalize_anomaly_score` → `risk_score`; `classify_risk` → `risk_category`; per-row `anomaly_details`; stamp `model_version`.
5. Returns `{success, dataframe, total_projects, anomalies, normal, high_risk, model_version, total_expenditure, feature_names}` where `high_risk = count(HIGH) + count(CRITICAL)`.

### 7.5 Model artifact

`models/isolation_forest.pkl` is a dict-bundle (not a bare estimator). Any code that needs to score must use `ml.predict.load_model` / `predict_anomalies` — the `scaler` and `model` must be loaded together to stay consistent.

### 7.6 Where the pipeline is invoked

| Trigger | Path | Model used |
|---|---|---|
| First boot (empty DB) | `app.seed_initial_data` | Trains fresh from sample CSV, then predicts |
| First boot (no `.pkl`) | `app.create_app` auto-train guard | Trains from sample CSV |
| CSV upload | `routes/upload.py` | Loads existing `.pkl`, batch-predicts |
| New single project | `routes/projects.new_project` | Loads `.pkl`, predicts on a 1-row frame |
| Manual retrain | `routes/analytics.retrain_model` | Trains `IF-v1.1` from DB records, then re-predicts |
---

## 8. Routing & API Layer

Seven blueprints are registered. All routes below are authenticated except the login route. Endpoints returning JSON are consumed by `static/js/main.js`.

### 8.1 Endpoint map

| Blueprint | Method | URL | Function | Auth | Returns |
|---|---|---|---|---|---|
| `auth` | GET, POST | `/login` | `auth.login` | no | `auth/login.html` (or redirect to dashboard) |
| `auth` | GET | `/logout` | `auth.logout` | yes | redirect to `/login` |
| `auth` | GET | `/profile` | `auth.profile` | yes | `auth/profile.html` |
| `dashboard` | GET | `/` | `dashboard.index` | yes | `dashboard.html` |
| `projects` | GET | `/projects/` | `projects.list_projects` | yes | `projects/list.html` |
| `projects` | GET | `/projects/<int:project_id>` | `projects.detail` | yes | `projects/detail.html` |
| `projects` | GET, POST | `/projects/new` | `projects.new_project` | yes | `projects/form.html` (or redirect to detail) |
| `upload` | GET, POST | `/upload/` | `upload.index` | yes | `upload.html` (or redirect to `/projects/`) |
| `analytics` | GET | `/analytics/` | `analytics.index` | yes | `analytics.html` |
| `analytics` | POST | `/analytics/retrain` | `analytics.retrain_model` | yes | redirect to `/analytics/` |
| `reports` | GET | `/reports/` | `reports.index` | yes | `reports.html` |
| `reports` | GET | `/reports/export/csv` | `reports.export_csv` | yes | `text/csv` attachment |
| `api` | GET | `/api/stats/summary` | `api.stats_summary` | yes | JSON |
| `api` | GET | `/api/stats/risk-distribution` | `api.risk_distribution` | yes | JSON |
| `api` | GET | `/api/stats/state-risk` | `api.state_risk` | yes | JSON |
| `api` | GET | `/api/stats/expenditure-vs-sanctioned` | `api.expenditure_vs_sanctioned` | yes | JSON |
| *(app)* | — | any 404 | `page_not_found` | — | redirect to `/` |

### 8.2 `routes/auth.py`

- **`login` (GET/POST)** — redirects already-authenticated users to the dashboard. On POST reads `email`, `password`, `remember`; looks up the user by email; on failure flashes `danger` and re-renders; on success calls `login_user(user, remember=...)`, updates `last_login = datetime.utcnow()`, writes a `USER_LOGIN` audit log, flashes success, and redirects to `next` (if provided) or the dashboard.
- **`logout` (GET)** — writes a `USER_LOGOUT` log, calls `logout_user()`, flashes info, redirects to login.
- **`profile` (GET)** — loads the current user's last 20 `Log` rows, renders `auth/profile.html`.

> There is **no registration route**. Accounts are created only by the boot seeder. (The original plan listed an admin-only `/register`; it is not implemented.)

### 8.3 `routes/dashboard.py`

`index` computes, then renders `dashboard.html`:

| Context variable | Computation |
|---|---|
| `total_projects` | `Project.query.count()` |
| `total_sanctioned` | `SUM(Project.sanctioned_amount)` |
| `total_expenditure` | `SUM(Project.expenditure)` |
| `utilization_rate` | `round(expenditure / sanctioned * 100, 1)`, 0 if sanctioned = 0 |
| `risk_counts` | dict `{LOW, MEDIUM, HIGH, CRITICAL}` of risk-score counts |
| `high_risk_total` | `HIGH + CRITICAL` counts |
| `critical_projects` | up to 6 `(Project, RiskScore)` pairs where category ∈ {HIGH, CRITICAL}, ordered by score desc |
| `state_summary` | per-state `(count, SUM(sanctioned), SUM(expenditure))` |
| `recent_logs` | latest 5 `Log` rows |

> The handler also builds a `risk_subquery` (latest risk per project) that is not subsequently used — dead code.

### 8.4 `routes/projects.py`

- **`list_projects` (GET)** — query params:
  | Param | Behaviour |
  |---|---|
  | `page` | page number (default 1, 12 per page) |
  | `search` | ILIKE across `project_code`, `project_name`, `project_type`, district name, state |
  | `risk` | exact `RiskScore.risk_category` match |
  | `state` | exact `District.state` match |
  | `status` | exact `Project.status` match |
  | `sort` | one of `risk_desc` (default), `risk_asc`, `amount_desc`, `delay_desc`, else newest first |

  Base query = `Project` ⟕ `RiskScore` (outer) ⟕ `District` (outer), paginated (`error_out=False`). Also supplies distinct states and statuses for the dropdowns. Renders `projects/list.html`.

- **`detail` (GET)** — `Project.query.get_or_404(project_id)`; loads the latest `RiskScore`; splits `anomaly_details` on `;` into `anomaly_items`; renders `projects/detail.html`.

- **`new_project` (GET/POST)** — on POST: parses form fields, validates numeric amounts (`ValueError` → flash `danger`), rejects duplicate `project_code`, get-or-creates District / Constituency / Agency, computes `expenditure_ratio` and `remaining_amount`, inserts the `Project`, then scores it via `predict_anomalies` on a single-row DataFrame whose `start_date`/`completion_date` are **hard-coded** (`2024-01-01` / `2024-06-01`), inserts the resulting `RiskScore`, commits, writes a `PROJECT_CREATED` log, and redirects to the detail page. On GET renders `projects/form.html` with distinct states and agencies for the datalists.

### 8.5 `routes/upload.py`

- **`index` (GET/POST)** — GET renders `upload.html`.
- POST flow:
  1. Guard `'file'` present and non-empty filename.
  2. `allowed_file()` checks the extension against `ALLOWED_EXTENSIONS` (`{'csv'}`).
  3. `secure_filename`, `os.makedirs(UPLOAD_FOLDER, exist_ok=True)`, save file.
  4. `preprocess_pipeline(file_path)` → on failure flash the specific error.
  5. `predict_anomalies(df, models_dir)` → on failure flash the ML error.
  6. **Upsert loop** over result rows with District/Constituency/Agency caches:
     - If `Project.query.filter_by(project_code=p_code)` exists → **update** financial fields + status (counted as `updated`);
     - Else → **insert** a new Project (counted as `imported`).
     - In both cases a **new** `RiskScore` row is appended (risk history accumulates).
  7. Commit; write a `DATASET_UPLOADED` log; flash a summary (`N new, M updated, K flagged High/Critical`); redirect to `/projects/`.

> There is **no per-row validation report surfaced to the UI** — the quality `warnings` produced by preprocessing are not displayed; only hard validation failures are flashed.

### 8.6 `routes/analytics.py`

- **`index` (GET)** — loads the model bundle; gathers `model_exists`, `version`, `feature_names`, `total_projects`, `anomalies_count` (HIGH+CRITICAL risk rows), and `avg_risk` (`AVG(RiskScore.risk_score)`); renders `analytics.html`.
- **`retrain_model` (POST)**
  1. Reads all `Project` ⟕ `District` ⟕ `Agency` rows; requires ≥ 5.
  2. Builds a DataFrame (constituency defaulted to `'Unknown'`; dates defaulted to `2024-01-01`/`2024-06-01`).
  3. Writes a temporary CSV (`tempfile.NamedTemporaryFile`), calls `train_from_csv(..., version='IF-v1.1')`.
  4. Re-predicts on the same frame and **appends** new `RiskScore` rows (version `IF-v1.1`) for every project.
  5. Commits, writes a `MODEL_RETRAINED` log, flashes the anomaly count, removes the temp file.
  6. Any exception → flash `danger`.

> Retraining appends risk history rather than replacing it; dashboards/detail always use the **latest** row per project.

### 8.7 `routes/reports.py`

- **`index` (GET)** — counts of each risk category plus the latest 30 `Log` rows; renders `reports.html`.
- **`export_csv` (GET)** — streams (via `csv.writer` + `io.StringIO` + `make_response`) all `Project ⟕ RiskScore ⟕ District` rows ordered by risk desc, with headers:
  `Project Code, Project Name, State, District, Project Type, Sanctioned Amount (INR), Released Amount (INR), Expenditure (INR), Expenditure Ratio, Risk Score (0-100), Risk Category, Anomaly Details, Status`.
  Response headers set `Content-Disposition: attachment; filename=mplad_risk_report.csv` and `Content-type: text/csv`.

> Export is CSV-only (in-memory stream). The `REPORTS_FOLDER` config value and the `openpyxl` dependency are not used — no Excel/PDF export exists.
> Because the query uses an **inner** join on `RiskScore`, projects without a risk row are excluded from the report.

### 8.8 `routes/api.py` (all `@login_required`, JSON)

| Endpoint | Payload |
|---|---|
| `/api/stats/summary` | `total_projects`, `total_sanctioned`, `total_expenditure`, `risk_counts{LOW,MEDIUM,HIGH,CRITICAL}` |
| `/api/stats/risk-distribution` | `labels: ['LOW','MEDIUM','HIGH','CRITICAL']`, `data: [counts]` — drives the dashboard doughnut |
| `/api/stats/state-risk` | `states[]`, `avg_risks[]`, `project_counts[]` — top 10 states by `AVG(RiskScore.risk_score)` desc; drives the bar chart |
| `/api/stats/expenditure-vs-sanctioned` | `points: [{code, x=sanctioned, y=expenditure, category, score}]` (first 100 projects) — scatter-ready, currently unconsumed by the UI |

`risk-distribution` and `state-risk` are fetched by `static/js/main.js` on the dashboard; the other two are available but not wired into a chart.
---

## 9. Frontend (Templates & Static Assets)

### 9.1 Design system (`static/css/style.css`)

A dark "glassmorphism" theme driven by CSS custom properties on `:root`:

| Token group | Values |
|---|---|
| Backgrounds | `--bg-main #0a0e17`, `--bg-card rgba(19,27,46,.7)`, `--bg-sidebar #070a11` |
| Borders/glow | `--border-color rgba(255,255,255,.08)`, `--border-glow rgba(59,130,246,.3)` |
| Text | `--text-primary #f8fafc`, `--text-secondary #94a3b8`, `--text-muted #64748b` |
| Accents | `--accent-blue #3b82f6`, `--accent-cyan #06b6d4`, `--accent-indigo #6366f1` |
| Risk colours | `--risk-low #10b981`, `--risk-medium #f59e0b`, `--risk-high #f97316`, `--risk-critical #ef4444` (+ `*-bg` fills, `--risk-critical-glow` box-shadow) |
| Type faces | `--font-heading 'Outfit'`, `--font-body 'Plus Jakarta Sans'` |
| Effects | `--glass-shadow`, `--backdrop-blur blur(12px)`, radii `8/14/20px`, `--transition-fast` |

Key component classes: `.app-container` (flex shell), `.sidebar` + `.nav-menu` + `.nav-item.active`, `.main-wrapper` + `.topbar` (sticky) + `.content-body`, `.glass-card`, `.kpi-grid`/`.kpi-card` (with gradient top-border variants `.kpi-warning`/`.kpi-danger`), `.badge-risk` with `.badge-low|medium|high|critical`, `.custom-table`, `.btn-primary|secondary|danger`, `.form-control`, `.alert-*`, `.progress-bar-bg`/`.progress-bar-fill`, `.grid-2` (2fr/1fr) and `.grid-equal-2`, both collapsing to one column at `≤1024px`.

> Responsive coverage in CSS is limited to the two grid classes collapsing under 1024px. The fixed 260px sidebar has **no mobile collapse** (no hamburger/off-canvas rule), so on narrow viewports the layout will overflow horizontally.

### 9.2 `static/js/main.js`

Runs on `DOMContentLoaded`:
1. **Alert auto-dismiss** — every `.alert` fades out and is removed after 5 s.
2. **`initDashboardCharts()`** — if `#riskDistributionChart`/`#stateRiskChart` exist, `fetch`es `/api/stats/risk-distribution` and `/api/stats/state-risk` and renders a Chart.js **doughnut** (cutout 70%) and **bar** chart (y-axis 0–100), themed to the risk palette. Errors are logged to console.
3. **`initDropzone()`** — binds drag/drop events on `#uploadDropzone`, adds a `.drag-active` class during drag, assigns dropped files to the hidden `#fileInput`, and shows the selected filename in `#selectedFileName` via an icon + bold name. File-input change events mirror the label.

> `initDashboardCharts` and `initDropzone` are no-ops on pages where their elements are absent, so the single script is safe to include globally (it is, via `base.html`).

### 9.3 `templates/base.html` (master layout)

- `<head>` loads Google Fonts, Bootstrap 5.3.2 CSS, Bootstrap Icons, the local stylesheet, and a `{% block extra_css %}` hook.
- **When authenticated:** renders the fixed `.sidebar` (brand block, "MAIN NAVIGATION": Executive Dashboard, Project Directory, ML Risk Engine, Dataset Ingestion, Audit & Reports; "ACCOUNT": User Profile, Sign Out; footer user badge) and the `.topbar` (page title from `{% block page_title %}`, a static "Isolation Forest v1.0 Active" status pill, and an "Add Project" button linking to `projects.new_project`).
- **Always:** flash-message rendering (`get_flashed_messages`), `{% block content %}`, Chart.js + Bootstrap JS bundles, `static/js/main.js`, and `{% block extra_js %}`.
- Active-nav highlighting uses `request.endpoint` comparisons (`'projects' in request.endpoint`, etc.).

> The status pill text "Isolation Forest v1.0 Active" is **hard-coded** and does not reflect the actual loaded model version (which may be `IF-v1.1` after a retrain).

### 9.4 Page templates

| Template | Content summary |
|---|---|
| `dashboard.html` | 4 KPI cards (projects, sanctioned ₹Cr, expenditure ₹Cr + utilisation %, high/critical count); 2 charts (`#riskDistributionChart`, `#stateRiskChart`); a table of the top 6 high/critical `(Project, RiskScore)` rows with risk badge + score bar + "Inspect" link. |
| `upload.html` | Drag-drop zone bound to the upload form (`enctype="multipart/form-data"`) + a "Required CSV Schema Format" reference table (12 columns) and a note pointing at `data/sample_mplads.csv`. |
| `projects/list.html` | Filter bar (search, risk, state, sort) + reset; results table (code, details, state/district, agency, financials, delay, risk badge, score, detail link); server-side pagination controls (12/page) preserving query params. |
| `projects/detail.html` | Back link; project summary card (amounts, utilisation bar); ML assessment card (colour-bordered by category, big score, rationale bullet list from `anomaly_items`); administrative metadata grid (state/district/constituency/agency/timeline). |
| `projects/form.html` | New-project form: code, name, type, status, state (datalist), district, constituency, agency (datalist), sanctioned/released/expenditure amounts. |
| `analytics.html` | Model status card (name, ACTIVE badge, trained records / flagged anomalies / mean risk); retrain card posting to `analytics.retrain_model`; a static "Engineered ML Feature Space" reference table. |
| `reports.html` | Category count tiles (critical/high/medium/low); CSV export action card; system audit-log table (latest 30 logs). |
| `auth/login.html` | Centred glass card, email/password form (demo credentials pre-filled), remember-me checkbox, "Quick Demo Login" button, and an inline `fillDemoCredentials()` script. |
| `auth/profile.html` | User identity card (avatar, role badge, department) + account metadata + the user's recent activity log table. |

> `auth/login.html` pre-fills `admin@mpladguard.gov.in` / `admin123` directly in the markup. Convenient for a demo; remove before any real deployment.

---

## 10. Data Flow

### 10.1 First-boot bootstrap

```mermaid
sequenceDiagram
    participant S as Server
    participant DB as SQLite
    participant ML as ML pipeline
    S->>DB: create_all()
    S->>DB: count(users) == 0 ?
    S->>DB: insert default analyst
    S->>DB: count(projects) == 0 ?
    S->>ML: preprocess_pipeline(sample_mplads.csv)
    S->>ML: train_from_csv(...) -> models/isolation_forest.pkl
    S->>ML: predict_anomalies(df)
    S->>DB: insert districts/constituencies/agencies/projects/risk_scores
```

### 10.2 CSV upload and scoring

```mermaid
sequenceDiagram
    participant U as Analyst (browser)
    participant R as upload.index
    participant P as ml.preprocessing
    participant M as ml.predict
    participant DB as SQLite
    U->>R: POST /upload/ (multipart CSV)
    R->>R: allowed_file + secure_filename + save to uploads/
    R->>P: preprocess_pipeline(path)
    P-->>R: cleaned dataframe (or error)
    R->>M: predict_anomalies(df)
    M-->>R: df + risk_score + risk_category + anomaly_details
    loop each row
        R->>DB: get-or-create district / constituency / agency
        R->>DB: insert or update project
        R->>DB: append risk_score row
    end
    R->>DB: commit + DATASET_UPLOADED log
    R-->>U: flash summary, redirect to /projects/
```

### 10.3 Dashboard rendering

`GET /` → `dashboard.index` aggregates KPIs and risk counts from the DB → renders `dashboard.html`. On load, `main.js` calls `/api/stats/risk-distribution` and `/api/stats/state-risk` (both `@login_required`, session cookie sent) → Chart.js renders the doughnut and bar charts.

### 10.4 Field mapping — CSV → DB

| CSV column | Project / RiskScore field | Transform |
|---|---|---|
| `project_id` | `projects.project_code` | string, unique |
| `state` / `district` | `districts.state` / `districts.district_name` | get-or-create |
| `constituency` | `constituencies.constituency_name` | get-or-create (linked to district) |
| `agency` | `implementing_agencies.agency_name` | get-or-create |
| `project_type` | `projects.project_type` (+ `project_name` synthesised) | string |
| `sanctioned_amount` | `projects.sanctioned_amount` | float |
| `released_amount` | `projects.released_amount` | float |
| `expenditure` | `projects.expenditure` | float |
| `expenditure` / `sanctioned` | `projects.expenditure_ratio` | ratio |
| `sanctioned − expenditure` | `projects.remaining_amount` | derived |
| `start_date` / `completion_date` | `projects.start_date` / `projects.end_date` | parsed to `date` |
| *(computed)* | `projects.completion_delay_days` | from median duration |
| `status` | `projects.status` | string |
| *(model)* | `risk_scores.risk_score` / `risk_category` / `prediction` / `anomaly_details` / `model_version` | ML output |

---

## 11. Setup & Run

### 11.1 Install

```bash
python -m venv .venv
# Windows (cmd)
.venv\Scripts\activate
pip install -r requirements.txt
```

### 11.2 Configure

`.env` is already present with working demo values. Change `SECRET_KEY` and set `DEBUG=False` for anything non-local.

### 11.3 Run

```bash
python run.py
# or
python app.py
```

First start performs, automatically: table creation → default-user seeding → sample-data seeding (200 projects) → model training if `models/isolation_forest.pkl` is missing.

### 11.4 Access

- URL: `http://127.0.0.1:5000`
- Login: `admin@mpladguard.gov.in` / `admin123`

### 11.5 Reset

Delete `instance/mplad_guard.db` (and optionally `models/isolation_forest.pkl`) to force a clean re-seed and retrain on next boot.

### 11.6 Sample dataset

`data/sample_mplads.csv` — 200 rows (`MPLAD-1001` … `MPLAD-1200`), 12 columns matching `REQUIRED_COLUMNS`. Rows 1001–1050 are normal "control" records (~95–100 % utilisation); rows 1051–1145 include **deliberate anomalies** (over-/under-expenditure, releases exceeding sanction, very short or very long durations, extreme high-value sanctions) that the model should flag HIGH/CRITICAL; rows 1146–1200 return to normal. This makes the demo self-demonstrating: the dashboard and project directory contain genuine outliers out of the box.

---

## 12. Proposed Plan vs. As-Built — Reconciliation

The original plan was a design proposal; the codebase implements it with several concrete deviations. This section records every meaningful delta so the document and the code agree.

### 12.1 File inventory — planned vs. actual

| Planned file | Actual state | Note |
|---|---|---|
| `requirements.txt` | ✅ present | Declared deps match installed, **except `reportlab` is absent** |
| `.env` | ✅ present | Values as documented |
| `config.py` | ✅ present | Matches plan |
| `app.py` | ✅ present | Factory + **inline seeding** (no separate seed module) |
| `database/models.py` | ✅ present | **8** models (plan said "7 tables" but listed 8) |
| `database/database.py` | ✅ present | Helpers as planned (some unused) |
| `database/seed.py` | ❌ not created | Seeding lives in `app.py` (`seed_default_user`, `seed_initial_data`) |
| `ml/preprocessing.py` | ✅ present | As planned |
| `ml/feature_engineering.py` | ✅ present | As planned |
| `ml/train_model.py` | ✅ present | As planned |
| `ml/predict.py` | ✅ present | As planned |
| `ml/model_utils.py` | ❌ not created | Model I/O folded into `train_model.save_model` / `predict.load_model` |
| `routes/auth.py` | ✅ present | Login/logout/profile — **no `/register` route** |
| `routes/upload.py` | ✅ present | Route is `/upload/` (HTML), **not** `POST /api/upload` |
| `routes/projects.py` | ✅ present | HTML list/detail/create, **not** `GET /api/projects` |
| `routes/dashboard.py` | ✅ present | HTML page only, **not** `GET /api/dashboard` |
| `routes/reports.py` | ✅ present | `GET /reports/export/csv` — **CSV only** (no Excel/`/api/report`) |
| `routes/api.py` | ➕ added | JSON chart/stats endpoints (`/api/stats/*`) — not in plan |
| `routes/analytics.py` | ➕ added | ML engine page + retrain action — not in plan |
| `templates/base.html` | ✅ present | As planned |
| `templates/login.html` | 🔀 moved | Now `templates/auth/login.html` |
| `templates/dashboard.html` | ✅ present | As planned |
| `templates/upload.html` | ✅ present | As planned |
| `templates/projects.html` | 🔀 moved | Now `templates/projects/list.html` |
| `templates/project_detail.html` | 🔀 moved | Now `templates/projects/detail.html` |
| `templates/reports.html` | ✅ present | As planned |
| `templates/analytics.html` | ➕ added | ML engine page — not in plan |
| `templates/auth/profile.html` | ➕ added | User profile page — not in plan |
| `templates/projects/form.html` | ➕ added | New-project form — not in plan |
| `static/css/style.css` | ✅ present | Full design system |
| `static/js/main.js` | ✅ present | Charts + dropzone + alerts |
| `data/sample_mplads.csv` | ✅ present | 200 records (plan said ~200) |
| `models/isolation_forest.pkl` | ✅ present | Generated at runtime (also committed) |
| `reports/` output dir | ⚠️ configured, unused | Export streams in-memory instead |
| `uploads/` dir | ⚠️ not present | Created on first upload via `os.makedirs` |

### 12.2 Architectural deltas

1. **Server-rendered HTML, not a JSON API.** The plan proposed a JSON API (`/api/projects`, `/api/dashboard`, `/api/upload`, `/api/report`). The built system is a classic Flask + Jinja server-rendered app; JSON is used only for two chart-data endpoints under `/api/stats/*` (plus two extra unused ones). This is the single biggest deviation.
2. **Two extra blueprints.** `routes/api.py` and `routes/analytics.py` were added beyond the plan; `analytics` adds a model control-centre with DB-driven retraining.
3. **Blueprint URL prefixes.** `projects`, `analytics`, `upload`, `reports`, and `api` are registered under `/projects`, `/analytics`, `/upload`, `/reports`, `/api`; `auth` and `dashboard` sit at the root.
4. **Seeding is inline, not modular.** No `database/seed.py`; the factory seeds the default user and the 200-project dataset on first boot.
5. **No `ml/model_utils.py`.** Version strings (`IF-v1.0`, `IF-v1.1`) are passed through `train_from_csv`/`save_model` and stored in the `.pkl` bundle, not centralised in a util module.
6. **Explainability is heuristic, not SHAP.** The plan's "risk factors / explainability" is implemented as rule-based text in `generate_anomaly_details`, not model-attribution (e.g., SHAP).
7. **No PDF/Excel export.** CSV only; `reportlab` was never added and `openpyxl` is unused.
8. **`documents` table is unused.** It exists in the schema but no upload/view flow is implemented (matches the plan's table list but with no feature behind it).

---

## 13. Known Gaps, Risks & Deviations

Ordered from most to least impactful. These are factual observations from the code; none affect the core pipeline's correctness for the demo dataset, but each is a real limitation.

### 13.1 Functional gaps

| # | Gap | Detail |
|---|---|---|
| G1 | No user registration | Only the boot-seeded analyst can log in; no way to create accounts via the UI. |
| G2 | `documents` table unused | Schema present, zero rows, no route. |
| G3 | Excel/PDF export missing | CSV only; `openpyxl`/`reportlab` unused. |
| G4 | Upload validation report not shown | Preprocessing `warnings`/`issues` are computed but never surfaced to the user; only fatal errors are flashed. |
| G5 | `/api/stats/summary` and `/api/stats/expenditure-vs-sanctioned` unused by the UI | Available but not rendered. |
| G6 | Fixed sidebar, no mobile nav | 260 px sidebar has no collapse; narrow viewports overflow. |
| G7 | Hard-coded model-status text | Top bar always says "Isolation Forest v1.0 Active". |

### 13.2 Correctness / design risks

| # | Risk | Detail |
|---|---|---|
| R1 | Risk scores are batch-relative | `normalize_anomaly_score` min–max scales per batch. The same project can score differently depending on the other rows uploaded alongside it. A single-row upload (new project, retrain) degenerates to `50.0`. |
| R2 | Encoders refit per inference | `encode_categorical_features` is called inside `predict_anomalies`, refitting `LabelEncoder`s per call rather than reusing the persisted `encoders`. Encoded integer values can therefore differ between training and inference, weakening the signal of the categorical features. (Numeric features are unaffected.) |
| R3 | Model retrain appends, never replaces | Every upload/retrain inserts new `RiskScore` rows; history grows unbounded and dashboards rely on "latest per project". |
| R4 | Single-project scoring uses hard-coded dates | `new_project` scores with `start_date=2024-01-01`, `completion_date=2024-06-01`, so `project_duration_days`/`completion_delay_days` are synthetic for manually-created projects. |
| R5 | Compute-at-boot cost | First boot trains synchronously inside the app factory — a slow start on large datasets and it re-runs on every process start until the DB is seeded. |
| R6 | Plaintext secret committed | `.env` holds `SECRET_KEY`; `DEBUG=True`. Fine for local demo, unsafe for deployment. |
| R7 | Demo credentials hard-coded in login template | `admin@mpladguard.gov.in` / `admin123` pre-filled in markup. |
| R8 | Reports inner-join excludes unscored projects | A project with no `RiskScore` row is dropped from the CSV export (but shown in the directory with an "UNANALYZED" badge). |
| R9 | Dead code | `dashboard.index` builds an unused `risk_subquery`; `database.init_db`/`safe_commit` are exported but unreferenced. |
| R10 | No CSRF protection | No Flask-WTF/CSRF tokens on the login or upload/retrain POST forms. |
| R11 | SQLite under the instance folder | Correct for Flask-SQLAlchemy, but the URI is relative — running from a different CWD could create a second DB file. Pin an absolute path before deployment. |

### 13.3 Hardening recommendations (non-blocking)

1. Persist and **reuse** the training `encoders` at inference time (close R2).
2. Switch risk normalization to a fixed, model-derived scale (e.g., map `decision_function` through the training-score distribution) so scores are comparable across uploads (close R1).
3. Add Flask-WTF CSRF protection to all POST forms (close R10).
4. Move secrets to environment/secret manager and set `DEBUG=False` (close R6).
5. Add a `/register` route or an admin user-management screen (close G1).
6. Surface the preprocessing quality report in `upload.html` (close G4).
7. Add a `documents` upload/download flow or drop the table (close G2).
8. Add a responsive sidebar (off-canvas/hamburger) for mobile (close G6).
9. Replace the append-only risk history with an upsert or a "current risk" view (close R3).

---

## 14. Verification & Test Plan

### 14.1 Automated / CLI verification

```bash
# 1. Dependencies import cleanly
python -c "import flask, flask_sqlalchemy, flask_login, pandas, numpy, sklearn, joblib, dotenv, openpyxl; print('deps ok')"

# 2. App boots and the factory creates the app
python -c "from app import create_app; app=create_app(); print(sorted(r.rule for r in app.url_map.iter_rules()))"

# 3. Database table presence and row counts
python -c "import sqlite3; c=sqlite3.connect('instance/mplad_guard.db'); print([r[0] for r in c.execute(\"select name from sqlite_master where type='table'\")])"
```

Expected: all deps import; the factory prints the seed/train banners once (or nothing if already seeded); the table list is the 8-table set.

### 14.2 Manual verification checklist

| # | Step | Expected result |
|---|---|---|
| 1 | `python run.py` | Server starts on `127.0.0.1:5000` |
| 2 | Open `http://127.0.0.1:5000` | Redirects to `/login` |
| 3 | Log in as `admin@mpladguard.gov.in` / `admin123` (or "Quick Demo Login") | Redirect to dashboard; success flash; a `USER_LOGIN` log entry |
| 4 | Dashboard | 4 KPI cards populated; doughnut + bar charts render; critical-projects table lists flagged rows |
| 5 | Project Directory | Filter by `risk=CRITICAL`, by state, search a code; pagination works and preserves filters |
| 6 | Open a project detail | Financials, utilisation bar, risk score, and rationale bullets render |
| 7 | Add Project (`/projects/new`) | New project created, scored, appears in the directory |
| 8 | Upload `data/sample_mplads.csv` (`/upload/`) | Success flash with `N new, M updated, K flagged`; redirect to directory |
| 9 | ML Risk Engine (`/analytics/`) | Model status card + feature table render; "Retrain" runs and flashes the anomaly count |
| 10 | Audit & Reports (`/reports/`) | Category tiles + audit log render |
| 11 | Export CSV (`/reports/export/csv`) | Browser downloads `mplad_risk_report.csv` with 13 columns |
| 12 | Logout | Returns to login with an info flash; `USER_LOGOUT` logged |

### 14.3 Edge cases to exercise

- **Upload a CSV missing a required column** → flash `Missing required columns: …`, no DB writes.
- **Upload a duplicate `project_id` CSV** → flash `Duplicate project IDs found: …`.
- **Upload a < 5-row CSV** → flash `Dataset must contain at least 5 records…`.
- **Upload a non-`.csv`** → flash `Allowed file types: CSV only.`
- **Upload a > 16 MB file** → Flask raises `413` (request too large) before the handler.
- **Create a project with a duplicate `project_code`** → flash `Project code … already exists`.
- **Create a project with non-numeric amounts** → flash `Invalid financial amounts provided.`
- **Retrain with < 5 projects in the DB** → flash the "at least 5 projects" warning.
- **Visit an unknown URL while logged out** → 404 handler redirects toward `/` → login.

### 14.4 Acceptance criteria (as-built)

- The app starts and serves on port 5000 with all pages reachable after login.
- The sample dataset yields 200 projects and 200 risk scores, with some HIGH/CRITICAL flags.
- Charts render from the `/api/stats/*` endpoints.
- CSV upload updates existing projects and inserts new ones with fresh risk rows.
- The CSV export downloads a well-formed report.

---

## 15. Appendix

### 15.1 Module responsibility summary

| Module | Notional size | Primary responsibility |
|---|---|---|
| `app.py` | ~250 lines | App factory, auth wiring, first-boot seeding, blueprint registration, 404 handler |
| `config.py` | ~25 lines | Config from `.env`; folder paths; allowed extensions; model version |
| `run.py` | ~8 lines | Dev-server launcher |
| `database/models.py` | ~260 lines | `db` + 8 models with relationships and `to_dict` helpers |
| `database/database.py` | ~30 lines | `init_db`, `add_log`, `safe_commit` |
| `ml/preprocessing.py` | ~190 lines | CSV validation, quality checks, cleaning |
| `ml/feature_engineering.py` | ~190 lines | Financial/time features, label encoding, feature selection, scaling |
| `ml/train_model.py` | ~120 lines | Isolation Forest training, model bundle save, CSV training pipeline |
| `ml/predict.py` | ~190 lines | Model load, score normalization, risk classification, rationale generation |
| `routes/auth.py` | ~60 lines | Login/logout/profile |
| `routes/dashboard.py` | ~80 lines | KPI + risk aggregation for dashboard |
| `routes/projects.py` | ~200 lines | List/detail/create with live scoring |
| `routes/upload.py` | ~180 lines | CSV ingestion, validation, ML, DB upsert |
| `routes/analytics.py` | ~120 lines | ML engine page + retrain from DB |
| `routes/reports.py` | ~90 lines | Risk summary + CSV export |
| `routes/api.py` | ~110 lines | JSON stats/chart endpoints |
| `static/css/style.css` | ~560 lines | Full dark glassmorphism design system |
| `static/js/main.js` | ~150 lines | Charts, dropzone, alert handling |
| `templates/*` | 10 files | base, dashboard, upload, analytics, reports, auth/*, projects/* |

> Line counts are indicative (measured from the source as read) and meant to communicate relative scope, not exact figures.

### 15.2 Naming & jargon

| Term | Meaning in this system |
|---|---|
| Risk score | 0–100 number derived from the Isolation Forest `decision_function` (higher = more anomalous) |
| Risk category | `LOW`/`MEDIUM`/`HIGH`/`CRITICAL`, mapped from the risk score by fixed bands |
| Prediction | `-1` (anomaly) or `1` (normal) from `IsolationForest.predict` |
| Anomaly details | `; `-separated human-readable rationale from `generate_anomaly_details` |
| Model version | `IF-v1.0` (initial) or `IF-v1.1` (after a manual retrain) |
| MPLADS | Members of Parliament Local Area Development Scheme |

### 15.3 End-to-end runtime contract

1. Flask starts via `run.py`/`app.py` → factory builds the app, seeds the user and 200 projects, ensures a model exists.
2. An analyst logs in (session cookie) and lands on the dashboard.
3. KPIs and risk counts are aggregated; Chart.js pulls risk distribution and state risk.
4. Uploading a CSV runs validate → clean → feature-engineer → predict → upsert, producing risk rows.
5. The directory and detail pages read those rows (latest per project).
6. The ML engine page can retrain from the current DB records (`IF-v1.1`), re-scoring every project.
7. The reports page exports the full scored dataset as CSV and shows the audit trail.

---

*End of implementation document.*
