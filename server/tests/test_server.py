"""Fast checks that need no GPU: .venv/bin/python -m pytest"""
import io
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from faceapp import app as app_module
from faceapp import catalog, engines, jobs
from faceapp.config import settings

FACE = {"box": [40, 40, 80, 90], "score": 0.9, "yaw": 0.0, "embedding": [1.0, 0.0]}


def picture(color="red"):
    buffer = io.BytesIO()
    Image.new("RGB", (200, 200), color).save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "min_free_disk_gb", 0)
    settings.__dict__.pop("token", None)
    with TestClient(app_module.app) as c:
        c.headers["Authorization"] = f"Bearer {settings.token}"
        yield c
    settings.__dict__.pop("token", None)


def submit(client, sources=1, **data):
    return client.post("/api/jobs", data={"model": "inswapper_128_fp16", "consent": "true", **data},
                       files=[("target", ("t", picture(), "image/png"))]
                       + [("sources", ("s", picture("blue"), "image/png"))] * sources)


def submit_i2v(client, **data):
    return client.post(
        "/api/jobs",
        data={"model": "wan_i2v_480p", "consent": "true",
              "params": '{"prompt":"A person waves hello"}', **data},
        files=[("target", ("t", picture(), "image/png"))],
    )


def finished(client, job_id):
    for _ in range(100):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_token_is_required(client):
    assert client.get("/api/ping").status_code == 200
    for header in ("", "Bearer wrong", "Bearer é".encode()):
        assert client.get("/api/jobs", headers={"Authorization": header}).status_code == 401


def test_consent_is_required(client):
    assert submit(client, consent="false").status_code == 400


def test_source_limits(client):
    assert submit(client, sources=9).status_code == 400
    assert submit(client, sources=2, model="blendswap_256").status_code == 400


def test_i2v_accepts_a_photo_without_source_photos(client, monkeypatch):
    monkeypatch.setattr(engines, "analyse", lambda paths, job=None, **_: [{"blocked": False} for _ in paths])

    def generate(job, *_):
        output = job.dir / "0.mp4"
        output.write_bytes(b"video")
        return output

    monkeypatch.setattr(engines, "image_to_video", generate)
    monkeypatch.setattr(engines, "mark", lambda *args: None)
    response = submit_i2v(client)
    assert response.status_code == 200
    job = finished(client, response.json()["id"])
    assert job["status"] == "done"
    assert job["mode"] == "i2v"
    assert job["results"][0]["kind"] == "video"


def test_i2v_requires_a_prompt_and_rejects_source_photos(client):
    empty_prompt = submit_i2v(client, params='{"prompt":"   "}')
    assert empty_prompt.status_code == 400

    with_source = client.post(
        "/api/jobs",
        data={"model": "wan_i2v_480p", "consent": "true",
              "params": '{"prompt":"A person waves hello"}'},
        files=[("target", ("t", picture(), "image/png")),
               ("sources", ("s", picture("blue"), "image/png"))],
    )
    assert with_source.status_code == 400


@pytest.mark.parametrize(("checked_count", "error"), [(3, "contains nudity"), (2, "Could not check every")])
def test_i2v_checks_every_generated_frame_before_encoding(tmp_path, monkeypatch, checked_count, error):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    job = jobs.Job(model="wan_i2v_480p", mode="i2v", params={})
    job.dir.mkdir(parents=True)
    checked = []

    def generate(_on_event, _cancelled, **request):
        frame_dir = Path(request["frames_dir"])
        frame_dir.mkdir()
        paths = []
        for index in range(1, 4):
            path = frame_dir / f"frame_{index:06d}.png"
            Image.new("RGB", (20, 20)).save(path)
            paths.append(str(path))
        return {"frames": paths, "fps": 16}

    def analyse(paths, job=None, **_):
        checked.extend(paths)
        return [{"blocked": i == 1} for i, _ in enumerate(paths[:checked_count])]

    monkeypatch.setattr(engines.diffusion, "call", generate)
    monkeypatch.setattr(engines, "analyse", analyse)
    monkeypatch.setattr(engines, "run", lambda *args, **kwargs: pytest.fail("encoded a blocked video"))

    params = catalog.validate(catalog.BY_ID["wan_i2v_480p"], {"prompt": "A person waves hello"})
    with pytest.raises(engines.JobError, match=error):
        engines.image_to_video(job, catalog.BY_ID["wan_i2v_480p"], params, tmp_path / "target.png")
    assert len(checked) == 3
    assert not (job.dir / "wan_frames").exists()


@pytest.mark.parametrize("blocked_index", [0, 1])
def test_blocked_pictures_stop_before_any_swap(client, monkeypatch, blocked_index):
    def analyse(paths, job=None, **_):
        return [{"blocked": i == blocked_index, "faces": [FACE]} for i, _ in enumerate(paths)]

    monkeypatch.setattr(engines, "analyse", analyse)
    monkeypatch.setattr(engines, "face_swap", lambda *a: pytest.fail("swapped a blocked picture"))
    job = finished(client, submit(client).json()["id"])
    assert job["status"] == "error" and job["error"] == engines.BLOCKED


def test_blocked_result_is_never_kept(client, monkeypatch):
    def swap(job, *_):
        Image.new("RGB", (50, 50)).save(job.dir / "0.png")
        return [job.dir / "0.png"]

    monkeypatch.setattr(engines, "analyse",
                        lambda paths, job=None, **_: [{"blocked": len(paths) == 1, "faces": [FACE]} for _ in paths])
    monkeypatch.setattr(engines, "face_swap", swap)
    job = finished(client, submit(client).json()["id"])
    assert job["status"] == "error" and job["results"] == []
    assert [p.name for p in (settings.jobs_dir / job["id"]).iterdir()] == ["job.json"]


def test_inputs_are_deleted_and_result_is_marked(client, monkeypatch):
    def swap(job, *_):
        Image.new("RGB", (50, 50)).save(job.dir / "0.png")
        return [job.dir / "0.png"]

    monkeypatch.setattr(engines, "analyse", lambda paths, job=None, **_: [{"blocked": False, "faces": [FACE]} for _ in paths])
    monkeypatch.setattr(engines, "face_swap", swap)
    job = finished(client, submit(client).json()["id"])
    assert job["status"] == "done" and job["results"][0]["likeness"] == 1.0
    assert sorted(p.name for p in (settings.jobs_dir / job["id"]).iterdir()) == ["0.png", "job.json"]
    image = Image.open(io.BytesIO(client.get(job["results"][0]["url"]).content))
    assert image.info["Comment"] == engines.MARK
    assert client.get(f"/api/jobs/{job['id']}/files/job.json").status_code == 404


@pytest.mark.parametrize("model", catalog.MODELS, ids=lambda m: m.id)
def test_defaults_are_valid(model):
    defaults = {o["id"]: o["default"] for o in model.options}
    if model.mode == "i2v":
        defaults["prompt"] = "A person waves hello"
    checked = catalog.validate(model, defaults)
    assert checked == defaults


def test_bad_options_are_refused():
    model = catalog.BY_ID["head_flux_v1.1"]
    assert catalog.validate(model, {"steps": 999, "lora_scale": 0.72}) | {} == {
        **catalog.validate(model, {}), "steps": 28, "lora_scale": 0.7}
    for bad in ({"target_face": "1; rm"}, {"steps": "many"}, {"steps": float("nan")}, {"seed": "-x"}, {"identity_lock": "yes"}):
        with pytest.raises(ValueError):
            catalog.validate(model, bad)


def test_head_region_avoids_the_neighbour():
    left, right = {"box": [400, 170, 600, 450]}, {"box": [880, 170, 1080, 450]}
    box = engines.head_region((1536, 1024), right, [left])
    assert box[0] >= 600 and box[2] > 1080 and box[1] == 0


def test_paste_changes_only_the_region():
    out = engines.paste_region(Image.new("RGB", (400, 400), "white"), Image.new("RGB", (64, 64), "black"), (100, 100, 300, 300))
    assert out.getpixel((200, 200)) == (0, 0, 0)
    assert out.getpixel((99, 200)) == out.getpixel((5, 5)) == (255, 255, 255)
    assert out.getpixel((101, 200))[0] > 200  # no hard seam


def test_best_match_prefers_the_same_angle():
    faces = [{"yaw": y, "score": 0.9, "box": [0, 0, 300, 300]} for y in (0.0, -0.5, 0.3)]
    assert engines.choose_references("best", ["a", "b", "c"], faces, {"yaw": -0.4}) == [["b"]]
    assert engines.choose_references("each", ["a", "b", "c"], faces, {"yaw": 0.3}) == [["c"], ["a"], ["b"]]
