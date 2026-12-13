# Agent ownership and handoffs

Contracts: `backend/app/domain/models.py` and `interfaces.py`. Lead-owned and FROZEN. Agents must not change existing fields. If an additive change is unavoidable, the Domain agent may add an optional field with a default and must record it below. Every other agent records requests below and works around them.

| Area | Owner | Files |
|---|---|---|
| Contracts, config loader, ride YAML, architecture docs | Lead | `backend/app/domain/models.py`, `interfaces.py`, `backend/app/config/`, `config/rides/demo_coaster.yaml`, `docs/ARCHITECTURE.md`, `docs/DECISIONS.md` |
| Domain & safety logic | Domain agent | `backend/app/domain/{checks,policies,stability,ranking,evaluator,state_machine}.py`, `backend/tests/domain/` |
| Loose-article subsystem | Loose-article agent | `backend/app/loose_articles/`, `backend/tests/loose_articles/` |
| Simulator & scenarios | Simulator agent | `backend/app/simulator/`, `config/scenarios/`, `backend/tests/simulator/` |
| API, runtime, audit, storage | Backend agent | `backend/app/{main.py,api/,runtime/,audit/,storage/}`, `backend/tests/api/` |
| Computer vision | CV agent | `backend/app/vision/`, `scripts/download_models.py`, `models/README.md`, `sample_data/`, `backend/tests/vision/`, `docs/CV_PIPELINE.md`, `docs/DATA_LABELING_GUIDE.md` |
| Frontend | Frontend agent | `frontend/` |
| Eval & QA | QA agent (wave 2) | `eval/`, `backend/tests/adversarial/`, `backend/tests/scenarios/`, `frontend/e2e/` |
| Docs & demo | Docs agent (wave 2) | `README.md`, `docs/{DEMO_SCRIPT,SAFETY_AND_LIMITATIONS,EVALUATION}.md` |
| DevOps | DevOps agent (wave 2) | `Makefile`, `scripts/` (except download_models/gen_demo_geometry), `docker-compose.yml`, `Dockerfile*` |

## Handoff log
(append: date — agent — note)
- 2026-12-13 — Lead — Contracts v1 frozen. Added `LooseArticleTrack.source_object_id`.
