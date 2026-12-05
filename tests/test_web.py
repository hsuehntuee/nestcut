import time

import pytest

flask = pytest.importorskip("flask")


@pytest.fixture
def client(tmp_path, monkeypatch):
    from nestcut.web import app as web
    monkeypatch.setattr(web, "JOBS_DIR", tmp_path)
    return web.app.test_client()


def test_index_and_examples(client):
    assert b"nestcut" in client.get("/").data
    names = [e["name"] for e in client.get("/api/examples").get_json()]
    assert names == ["jigsaw", "tetromino", "box_panels", "mixed"]


def test_example_job_runs_to_a_verified_result(client):
    r = client.post("/api/jobs", data={"example": "tetromino", "height": "200", "tries": "1", "time": "0"})
    job = r.get_json()["id"]
    for _ in range(300):
        s = client.get(f"/api/jobs/{job}").get_json()
        if s["state"] in ("done", "error"):
            break
        time.sleep(0.2)
    assert s["state"] == "done", s["log"]
    assert s["result"]["sheets"][0]["ok"]
    winner = s["result"]["replay"][-1]
    events = client.get(f"/api/jobs/{job}/events/{winner}").get_json()["events"]
    shapes = {e["k"] for e in events if e["op"] == "shape"}
    assert all(e["k"] in shapes for e in events if e["op"] == "add")      # every placed shape was sent
    assert client.get(f"/api/jobs/{job}/file/result.dxf").status_code == 200


def test_rejects_upload_without_dxf(client):
    assert client.post("/api/jobs", data={}).status_code == 400
