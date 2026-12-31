"""An opt-in, read-only catalog path for chat and single-step deliberation."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from datetime import UTC, datetime
from urllib.parse import quote, urlencode

import httpx
from fastapi import HTTPException
from pydantic import ValidationError

from ..core.catalog_scope import EvidenceLink, GroundedResponse, Proposal, ReadProfile
from ..core.config import Settings
from ..core.deliberation_schema import DeliberationRequest, PlanIRV2, PlanStepV2
from ..core.hub_client import MatrixHubClient
from .matrixllm_client import MatrixLLMClient

CATALOG = re.compile(r"\b(mcp|servers?|catalog|tools?|capabilities|connector[s]?)\b", re.I)


def _error(code: str, status: int = 422) -> HTTPException:
    return HTTPException(status, detail={"code": code})


def _profiles(text: str, settings: Settings) -> list[ReadProfile]:
    words = set(re.findall(r"[a-z0-9_-]+", text.lower()))
    profiles = [p for p in settings.matrixhub.read_profiles or [] if p.term in words]
    if len({p.capability for p in profiles}) > 1 or len({p.term for p in profiles}) > 1:
        raise _error("ambiguous_capability")
    if not profiles:
        raise _error("unsupported_capability")
    return profiles


def _match(row: dict, profile: ReadProfile) -> EvidenceLink | None:
    evidence = row.get("evidence")
    if not isinstance(evidence, dict) or evidence.get("status") != "verified":
        return None
    caps = row.get("capabilities")
    if (
        row.get("type") != "mcp_server"
        or not isinstance(caps, list)
        or profile.capability not in caps
        or row.get("version") != profile.release.version
        or evidence.get("release") != profile.release.model_dump()
        or evidence.get("proof_ref") != profile.proof_ref
        or evidence.get("runtime") != profile.runtime
        or row.get("prerequisites")
        or evidence.get("prerequisites")
    ):
        return None
    try:
        link = EvidenceLink(
            entity_id=row["id"],
            release=profile.release,
            revision=profile.release.artifact_digest,
            runtime=profile.runtime,
            proof_ref=profile.proof_ref,
            checked_at=evidence["checked_at"],
            expires_at=evidence["expires_at"],
        )
    except (ValidationError, KeyError):
        return None
    if not link.checked_at <= datetime.now(UTC) < link.expires_at:
        return None
    return link


async def _lookup(profiles: list[ReadProfile], settings: Settings):
    # Only the operator's search term crosses the Hub boundary. No user text or history.
    query = urlencode({"mode": "keyword", "type": "mcp_server", "limit": 5, "q": profiles[0].term})
    try:
        async with asyncio.timeout(4):
            payload = await MatrixHubClient(settings).get("/catalog/search?" + query)
    except (TimeoutError, httpx.HTTPError, HTTPException, ValueError) as exc:
        raise _error("catalog_unavailable", 503) from exc
    rows = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or len(rows) > 5 or any(not isinstance(r, dict) for r in rows):
        raise _error("catalog_unavailable", 503)
    if not rows:
        raise _error("no_result")
    choices = {}
    seen = set()
    for row in rows:
        uid = row.get("id")
        if not isinstance(uid, str) or uid in seen:
            raise _error("catalog_unavailable", 503)
        seen.add(uid)
        for profile in profiles:
            if link := _match(row, profile):
                if uid in choices:
                    raise _error("ambiguous_capability")
                choices[uid] = (profile, link)
    if not choices:
        if any(
            isinstance(r.get("evidence"), dict) and r["evidence"].get("status") == "unavailable"
            for r in rows
        ):
            raise _error("catalog_unavailable", 503)
        raise _error("no_current_proof")
    return choices


async def catalog_answer(text: str, settings: Settings) -> tuple[str, list[str]] | None:
    if settings.matrixhub.read_profiles is None:
        return None
    try:
        profiles = _profiles(text, settings)
    except HTTPException as exc:
        if exc.detail["code"] == "unsupported_capability" and not CATALOG.search(text):
            return None
        return "Which single capability should I check in the catalog?", []
    try:
        choices = await _lookup(profiles, settings)
    except HTTPException as exc:
        if exc.status_code == 503:
            return "The catalog is unavailable. I can't verify a recommendation right now.", []
        return "I couldn't find a current verified release for that capability.", []
    if len(choices) > 1:
        return "Several releases qualify. Which publisher or version do you need?", []
    profile, link = next(iter(choices.values()))
    release = link.release
    base = str(settings.matrixhub.base_url).rstrip("/")
    return (
        f"{release.publisher}/{release.product_id} {release.version} has a current "
        f"{profile.capability} check over {release.transport} on {link.runtime}. "
        f"The check expires at {link.expires_at.isoformat()}.",
        [f"{base}/catalog/entities/{quote(link.entity_id, safe='')}"],
    )


async def deliberate(req: DeliberationRequest, settings: Settings) -> GroundedResponse:
    profiles = _profiles(req.goal, settings)
    if profiles[0].capability not in req.capabilities:
        raise _error("unsupported_capability")
    if any(set(c) != {"note"} or not isinstance(c["note"], str) for c in req.context):
        raise _error("unresolved_prerequisites")
    choices = await _lookup(profiles, settings)
    offered = [{"entity_id": uid, "capability": p.capability} for uid, (p, _) in choices.items()]
    prompt = {
        "goal": req.goal,
        "context": req.context,
        "offered": offered,
        "limit": req.max_candidates,
    }
    try:
        raw = await MatrixLLMClient().chat(
            [
                {
                    "role": "system",
                    "content": 'Return only JSON {"candidates":[{"entity_id":"...",'
                    '"capability":"...","uncertainty":0.5}]}. Choose offered pairs only. '
                    "Return an empty list if no single read suffices or prerequisites are unknown.",
                },
                {"role": "user", "content": json.dumps(prompt)},
            ]
        )
    except Exception as exc:
        raise _error("model_unavailable", 503) from exc
    try:
        data = json.loads(raw)
        if not isinstance(data, dict) or set(data) != {"candidates"}:
            raise ValueError
        candidates = data["candidates"]
        if not isinstance(candidates, list) or len(candidates) > req.max_candidates:
            raise ValueError
        proposals = [Proposal.model_validate(c) for c in candidates]
    except (TypeError, ValueError) as exc:
        raise _error("invalid_proposal") from exc

    valid = [
        p
        for p in proposals
        if p.entity_id in choices and p.capability == choices[p.entity_id][0].capability
    ]
    if not valid:
        raise _error("unsupported_proposal")
    selected = min(valid, key=lambda p: p.uncertainty)
    profile, link = choices[selected.entity_id]
    # Re-read after inference. Withdrawal or expiry during the call invalidates the plan.
    current = await _lookup(profiles, settings)
    if current.get(selected.entity_id) != (profile, link):
        raise _error("evidence_changed")
    step = PlanStepV2(
        step_id="s1",
        objective=f"Check {profile.capability}",
        capability=profile.capability,
        success_criteria=[profile.criterion],
        verifiers=[profile.verifier],
        risk="low",
    )
    key = json.dumps(
        [req.goal, step.model_dump(), link.model_dump(mode="json"), selected.uncertainty],
        sort_keys=True,
        separators=(",", ":"),
    )
    plan_id = hashlib.sha256(key.encode()).hexdigest()
    plan = PlanIRV2(
        plan_id=plan_id,
        goal=req.goal,
        strategy="verified-catalog-read",
        uncertainty=selected.uncertainty,
        steps=[step],
    )
    return GroundedResponse(
        selected=plan,
        candidates=[plan],
        selection_reason="Current proof for one requested read.",
        evidence_by_plan={plan_id: {step.step_id: link}},
    )
