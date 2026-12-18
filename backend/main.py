from fastapi import FastAPI

from backend.routes.system import router as system_router
from backend.routes.crop_health import router as crop_health_router
from backend.routes.advisory import router as advisory_router
from backend.routes.reports import router as reports_router
from backend.database import Base, engine
from config.settings import get_settings

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    debug=settings.debug,
    description="Phase 1 foundation for the BHOOMI AI crop health platform.",
)
app.include_router(system_router)
app.include_router(crop_health_router)
app.include_router(advisory_router)
app.include_router(reports_router)

Base.metadata.create_all(bind=engine)