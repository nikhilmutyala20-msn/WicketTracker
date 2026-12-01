WICKET TRACKER — LOCAL PROJECT

This archive contains the supplied FastAPI + MySQL project with the interactive hover emblem added to the landing page.

Frontend interaction:
- Default emblem: three cricket stumps.
- Hover/focus: smoothly switches to a cricket ball.
- Pointer movement: subtle tilt; pointer leave returns the emblem to its normal state.
- Files: frontend/index.html, frontend/style.css, frontend/js/hero-emblem.js.

Run locally (Windows PowerShell):
1. Extract this folder.
2. Open PowerShell in wicket_tracker_fullstack.
3. Create/activate your virtual environment.
4. Install dependencies: pip install -r requirements.txt
5. Copy .env.example to .env and set your own MySQL credentials and a strong JWT secret. Never share the .env file.
6. Ensure MySQL is running and the database configured in .env exists.
7. Start: uvicorn backend.main:app --reload
8. Open: http://127.0.0.1:8000

The OCR page currently accepts video uploads; the OCR analysis pipeline is not implemented in this starter.
