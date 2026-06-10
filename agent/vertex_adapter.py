"""Vertex AI (Google Cloud) adapter for Hermes Agent.

Routes Claude models through Vertex AI Model Garden using the Anthropic SDK's
``AnthropicVertex`` client. ADC (Application Default Credentials) are handled
internally by the SDK — no manual OAuth2 token management needed.

Project ID resolution priority:
  1. ANTHROPIC_VERTEX_PROJECT_ID (Anthropic SDK convention)
  2. GOOGLE_CLOUD_PROJECT / GCP_PROJECT / GCLOUD_PROJECT (standard GCP aliases)
  3. project_id embedded in a service account JSON at GOOGLE_APPLICATION_CREDENTIALS

Region resolution priority:
  1. CLOUD_ML_REGION (what ``AnthropicVertex`` reads natively)
  2. KATHODE_VERTEX_LOCATION (local tooling convention)
  3. GOOGLE_CLOUD_LOCATION / VERTEX_LOCATION / GOOGLE_VERTEX_LOCATION

Architecture mirrors ``agent/bedrock_adapter.py``:
  - All Vertex-specific logic isolated here.
  - Fast credential detection (no network calls) for provider auto-detection.
  - ``build_anthropic_vertex_client()`` is the primary entry point.

Requires: ``anthropic[vertex]`` (``google-auth`` pulled in as a transitive dep).
"""

import json
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)


def _resolve_credentials_path() -> Optional[str]:
    """Return the path to a service account JSON file, or None."""
    for env_var in ("VERTEX_CREDENTIALS_PATH", "GOOGLE_APPLICATION_CREDENTIALS"):
        path = os.environ.get(env_var, "").strip()
        if path and os.path.exists(path):
            return path
    return None


def _resolve_project_id_from_sa(path: str) -> Optional[str]:
    """Read project_id from a service account JSON file."""
    try:
        with open(path) as f:
            return json.load(f).get("project_id")
    except (OSError, json.JSONDecodeError):
        return None


def _resolve_project_id() -> Optional[str]:
    """Resolve the GCP project ID for Vertex AI.

    Priority: ANTHROPIC_VERTEX_PROJECT_ID > GOOGLE_VERTEX_PROJECT
              > GOOGLE_CLOUD_PROJECT > GCP_PROJECT > GCLOUD_PROJECT
              > SA JSON project_id.
    """
    for env_var in (
        "ANTHROPIC_VERTEX_PROJECT_ID",
        "GOOGLE_VERTEX_PROJECT",
        "GOOGLE_CLOUD_PROJECT",
        "GCP_PROJECT",
        "GCLOUD_PROJECT",
    ):
        pid = os.environ.get(env_var, "").strip()
        if pid:
            return pid
    creds_path = _resolve_credentials_path()
    if creds_path:
        return _resolve_project_id_from_sa(creds_path)
    return None


def resolve_vertex_region() -> str:
    """Return the Vertex AI region.

    Priority: CLOUD_ML_REGION (AnthropicVertex native) > KATHODE_VERTEX_LOCATION
              > GOOGLE_VERTEX_LOCATION > GOOGLE_CLOUD_LOCATION > VERTEX_LOCATION.
    Raises ValueError if no region can be resolved — AnthropicVertex requires one.
    """
    for env_var in (
        "CLOUD_ML_REGION",
        "KATHODE_VERTEX_LOCATION",
        "GOOGLE_VERTEX_LOCATION",
        "GOOGLE_CLOUD_LOCATION",
        "VERTEX_LOCATION",
        "VERTEX_REGION",
    ):
        val = os.environ.get(env_var, "").strip()
        if val:
            return val
    raise ValueError(
        "No Vertex AI region configured. Set CLOUD_ML_REGION in ~/.hermes/.env "
        "or vertex.region in config.yaml."
    )


def has_vertex_credentials() -> bool:
    """Return True if Vertex AI credentials are detectable.

    Fast check — no network calls, no SDK imports. Used for provider
    auto-detection and the model picker credential gate.
    """
    if _resolve_credentials_path():
        return True
    if _resolve_project_id():
        return True
    return False


def resolve_vertex_auth_source() -> Optional[str]:
    """Return a human-readable label for the active credential source."""
    for env_var in (
        "ANTHROPIC_VERTEX_PROJECT_ID",
        "VERTEX_CREDENTIALS_PATH",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GOOGLE_VERTEX_PROJECT",
        "GOOGLE_CLOUD_PROJECT",
        "GCP_PROJECT",
        "GCLOUD_PROJECT",
    ):
        if os.environ.get(env_var, "").strip():
            return env_var
    return None


def get_vertex_anthropic_base_url(region: str) -> str:
    """Return the base URL AnthropicVertex uses for a given region.

    Mirrors the URL construction inside ``anthropic.AnthropicVertex.__init__``
    so hermes internals have a non-empty base_url to work with.
    """
    if region == "global":
        return "https://aiplatform.googleapis.com/v1"
    if region == "us":
        return "https://aiplatform.us.rep.googleapis.com/v1"
    if region == "eu":
        return "https://aiplatform.eu.rep.googleapis.com/v1"
    return f"https://{region}-aiplatform.googleapis.com/v1"


def build_anthropic_vertex_client(
    project_id: Optional[str] = None,
    region: Optional[str] = None,
):
    """Create an ``AnthropicVertex`` client using ADC.

    ``AnthropicVertex`` handles Application Default Credentials internally —
    no manual OAuth2 token management needed.

    Args:
        project_id: GCP project ID. Resolved from env vars if not provided.
        region: Vertex AI region (e.g. ``us-east5``). Resolved from env vars
            if not provided.

    Returns:
        An ``anthropic.AnthropicVertex`` instance.

    Raises:
        ImportError: if ``anthropic[vertex]`` is not installed.
        ValueError: if region cannot be resolved.
    """
    try:
        from anthropic import AnthropicVertex
    except ImportError as exc:
        raise ImportError(
            "The 'anthropic[vertex]' package is required for the Vertex AI provider. "
            "Install it with: pip install 'anthropic[vertex]'"
        ) from exc

    pid = project_id or _resolve_project_id()
    reg = region or resolve_vertex_region()

    kwargs: dict = {"region": reg}
    if pid:
        kwargs["project_id"] = pid

    return AnthropicVertex(**kwargs)
