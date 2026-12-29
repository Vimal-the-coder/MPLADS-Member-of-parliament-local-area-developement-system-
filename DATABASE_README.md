# MPLAD-Guard Database System

## Tables

### users
Stores application users and authentication information.

### districts
Stores district and state information.

### constituencies
Stores constituency information and connects it to a district.

### implementing_agencies
Stores agencies responsible for projects.

### projects
Stores the main MPLADS project and financial information.

### risk_scores
Stores the Isolation Forest prediction and risk score for each project.

### documents
Stores uploaded-document metadata linked to a project.

### audit_logs
Stores important user/application actions for traceability.

## Relationship diagram

```text
users
  |
  +----< audit_logs


districts
  |
  +----< constituencies
  |
  +----< projects >---- implementing_agencies
             |
             +---- risk_scores
             |
             +---- documents
```

## Integration with current app.py

The current `app.py` imports:

```python
from database.models import (
    db,
    User,
    District,
    Constituency,
    ImplementingAgency,
    Project,
    RiskScore,
)
```

These names are provided by `database/models.py`.

The application can therefore continue using:

```python
db.init_app(app)
db.create_all()
```

without changing the database initialization logic.

## Run the database test

From the MPLAD-Guard project root:

```bash
python database/test_database.py
```

Expected output:

```text
Database test passed successfully.
```

## Important

Do not commit the generated SQLite database to GitHub.

Your `.gitignore` should contain:

```text
*.db
*.sqlite
*.sqlite3
```
