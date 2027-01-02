from __future__ import annotations

from fastapi import APIRouter

from ..core.catalog_scope import GroundedResponse
from ..core.deliberation_schema import DeliberationRequest, DeliberationResponse
from ..deps import get_settings
from ..middleware import charge_model_call
from ..services import grounding
from ..services.deliberation_service import DeliberationService

router = APIRouter()


@router.post("/deliberate", response_model=GroundedResponse | DeliberationResponse)
async def deliberate(req: DeliberationRequest) -> DeliberationResponse:
    charge_model_call()
    settings = get_settings()
    if settings.matrixhub.read_profiles is not None:
        return await grounding.deliberate(req, settings)
    return await DeliberationService().deliberate(req)
