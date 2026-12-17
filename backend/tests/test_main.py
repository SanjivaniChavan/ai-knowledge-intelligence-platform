
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.core.config import settings


client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"
    assert response.json()["application"] == settings.APP_NAME


def test_health_endpoint():
    response = client.get(f"{settings.API_PREFIX}/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_invalid_endpoint():
    response = client.get("/invalid-endpoint")

    assert response.status_code == 404
