from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    r = client.get("/")
    assert r.status_code == 200

def test_predict_endpoint():
    payload = {
        "data": {
            "idade": 12,
            "fase_num": 2,
            "inde": 6.5,
            "ipv": 5.8,
            "ian": 6.1,
            "defasagem_atraso_bin": 1,
            "media_indices": 6.0,
            "desvio_indices": 0.8,
            "ratio_ling_mat": 0.95
        }
    }

    r = client.post("/predict", json=payload)

    assert r.status_code == 200
    body = r.json()

    assert "probability" in body
    assert "prediction" in body