# AI Workbench — Phase 4 Overlay

Extract and copy the contents of this archive directly into your existing `ai-workbench/` folder.

## Files Included
- `backend/app/engine/merger.py` — N-way merging (`linear`, `soup`, `slerp`, `task_arithmetic`, `ties`, `dare`) + compatibility check
- `backend/app/engine/bridge.py` — Pairwise Strategy Cards recommender, `LatentProjectionAdapter` micro-benchmark, and `LRUDeviceManager` offloading
- `backend/app/phase4_schemas.py` — Pydantic request schemas for Phase 4 endpoints
- `backend/app/phase4_routes.py` — Drop-in FastAPI router (`POST /bridge/recommend`, `POST /bridge/benchmark`, `POST /graphs/{graph_id}/merge`)
- `backend/verify_phase4.py` — Automated verification script for Phase 4
- `frontend/src/components/BridgePane.tsx` — React UI component for Strategy Cards & merging

## Quick Wire-Up (2 lines in `backend/app/main.py`)
```python
from app.phase4_routes import mount_phase4_routes
mount_phase4_routes(app, SESSIONS)
```

## Verify (in your active `.venv`)
```powershell
cd backend
python verify_phase4.py
```
