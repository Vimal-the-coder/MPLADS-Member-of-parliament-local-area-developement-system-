MPLAD-Guard Risk Fix
=======================

Problem:
New projects were always showing MEDIUM because risk normalization used
the min/max of the CURRENT request. A request containing one project has
the same min and max, so the code returned exactly 50.

Fix:
1. Risk scores are now calibrated against the training score distribution.
2. The same categorical encoders from training are reused for new projects.
3. The trained feature order is enforced during prediction.

IMPORTANT:
After replacing the project files, retrain the model once:

    python retrain_model.py

Do NOT include your .env file when sharing the project.
