"""Google Vertex AI provider profile.

Uses the Vertex AI OpenAI-compatible endpoint with OAuth2 Bearer token auth.
No API key required — credentials come from a GCP service account JSON or
gcloud ADC. Token refresh is handled by ``agent/vertex_adapter.py``.
"""

from providers import register_provider
from providers.base import ProviderProfile


class VertexProfile(ProviderProfile):
    """Vertex AI — GCP OAuth2 auth, no /v1/models REST endpoint."""

    def fetch_models(
        self,
        *,
        api_key: str | None = None,
        timeout: float = 8.0,
    ) -> list[str] | None:
        """Vertex model listing requires a live token + project — skip REST."""
        return None


vertex = VertexProfile(
    name="vertex",
    aliases=("vertex-ai", "google-vertex", "gcp-vertex", "google-vertex-ai"),
    api_mode="chat_completions",
    env_vars=(),  # GCP OAuth2 — no static API key
    base_url="https://aiplatform.googleapis.com",
    auth_type="gcp_sdk",
)

register_provider(vertex)
