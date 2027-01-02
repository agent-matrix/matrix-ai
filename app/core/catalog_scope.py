"""Server-owned proof requirements and the separate PlanIR evidence index."""

from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from .deliberation_schema import DeliberationResponse


class Release(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    publisher: str = Field(pattern=r"^[a-zA-Z0-9._-]{1,255}$")
    product_id: str = Field(pattern=r"^[a-zA-Z0-9._-]{1,255}$")
    version: str = Field(pattern=r"^[a-zA-Z0-9._+-]{1,128}$")
    transport: str = Field(pattern=r"^[a-zA-Z0-9._-]{1,64}$")
    artifact_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class ReadProfile(BaseModel):
    """One reviewed read capability with a known proof and no unresolved inputs."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    term: str = Field(pattern=r"^[a-z0-9_-]{1,48}$")
    capability: str = Field(pattern=r"^[a-z0-9._-]{1,100}\.read$")
    release: Release
    runtime: str = Field(min_length=1, max_length=80)
    proof_ref: str = Field(pattern=r"^proof:[a-zA-Z0-9._:-]{1,128}$")
    verifier: str = Field(min_length=1, max_length=120)
    criterion: str = Field(min_length=1, max_length=300)


class EvidenceLink(BaseModel):
    entity_id: str = Field(pattern=r"^[a-zA-Z0-9_:@.+-]{1,255}$")
    release: Release
    revision: str
    runtime: str
    proof_ref: str
    checked_at: AwareDatetime
    expires_at: AwareDatetime


class GroundedResponse(DeliberationResponse):
    evidence_by_plan: dict[str, dict[str, EvidenceLink]]


class Proposal(BaseModel):
    """The model may only choose an offered pair and estimate uncertainty."""

    model_config = ConfigDict(extra="forbid", strict=True)
    entity_id: str
    capability: str
    uncertainty: float = Field(ge=0, le=1, allow_inf_nan=False)
    risk: Literal["low"] = "low"
