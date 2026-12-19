import json
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from fusion_model_hub.catalog.schema import validate_dir, validate_entry
from fusion_model_hub.db.database import get_engine, init_db
from fusion_model_hub.server.app import create_app
from fusion_model_hub.server.config import Settings
from fusion_model_hub.server.deps import init_deps


def _entry(**kw):
    base = {
        "schemaVersion": 1,
        "name": "test-model",
        "contextWindowTokens": 32768,
        "maxOutputTokens": 8192,
        "modality": {"input": ["text"], "output": ["text"]},
    }
    base.update(kw)
    return base


class TestSchemaValidation:
    def test_valid_entry(self):
        e = validate_entry(_entry())
        assert e.name == "test-model"
        assert e.pricing.currency == "USD"

    def test_rejects_bad_schema_version(self):
        with pytest.raises(ValueError, match="schemaVersion"):
            validate_entry(_entry(schemaVersion=2))

    def test_rejects_unknown_modality(self):
        with pytest.raises(ValueError, match="unknown values"):
            validate_entry(_entry(modality={"input": ["text"], "output": ["smell"]}))

    def test_rejects_empty_modality(self):
        with pytest.raises(ValueError, match="at least one"):
            validate_entry(_entry(modality={"input": [], "output": ["text"]}))

    def test_rejects_output_exceeding_context(self):
        with pytest.raises(ValueError, match="exceeds contextWindowTokens"):
            validate_entry(_entry(maxOutputTokens=40000))

    def test_rejects_unknown_fields(self):
        # #102: extra fields rejected so schema drift fails loudly.
        with pytest.raises(ValueError):
            validate_entry(_entry(context_window_tokens=1))

    def test_rejects_nonpositive_tokens(self):
        with pytest.raises(ValueError):
            validate_entry(_entry(contextWindowTokens=0))


class TestCatalogDir:
    def test_seeded_catalog_valid(self):
        # The in-repo seed must always pass the gate it ships with.
        entries = validate_dir(Path(__file__).resolve().parents[1] / "catalog" / "models")
        assert len(entries) >= 1
        names = [e.name for e in entries]
        assert len(names) == len(set(names))

    def test_validate_dir_raises_on_bad_file(self, tmp_path):
        (tmp_path / "bad.json").write_text(json.dumps(_entry(schemaVersion=99)))
        with pytest.raises(ValueError, match="schemaVersion"):
            validate_dir(tmp_path)


class TestDefaultPromotion:
    # #113: default marker + uniqueness + exactly-one-default CI gate.
    def test_default_field_optional(self):
        assert validate_entry(_entry()).default is False
        assert validate_entry(_entry(default=True)).default is True

    def test_seeded_catalog_has_exactly_one_default(self):
        entries = validate_dir(Path(__file__).resolve().parents[1] / "catalog" / "models")
        defaults = [e.name for e in entries if e.default]
        assert defaults == ["mlx-community/Qwen3.5-4B-MLX-4bit"]

    def test_two_defaults_rejected(self, tmp_path):
        (tmp_path / "a.json").write_text(json.dumps(_entry(name="a", default=True)))
        (tmp_path / "b.json").write_text(json.dumps(_entry(name="b", default=True)))
        with pytest.raises(ValueError, match="multiple catalog entries marked default"):
            validate_dir(tmp_path)

    def test_ci_gate_rejects_missing_default(self, tmp_path):
        (tmp_path / "a.json").write_text(json.dumps(_entry(name="a")))
        import subprocess
        import sys

        r = subprocess.run(
            [sys.executable, "ci/validate_catalog.py", str(tmp_path)],
            capture_output=True,
            text=True,
            cwd=str(Path(__file__).resolve().parents[1]),
        )
        assert r.returncode == 1
        assert "expected exactly 1 default" in r.stdout


@pytest.fixture
def settings(tmp_path):
    return Settings(
        host="127.0.0.1",
        port=11444,
        data_dir=str(tmp_path / "data"),
        db_url="sqlite+aiosqlite:///:memory:",
        log_level="WARNING",
        models_dir=str(tmp_path / "models"),
        eval_runner_enabled=False,
        catalog_dir=str(tmp_path / "catalog"),
    )


@pytest.fixture
def app(settings):
    return create_app(settings)


@pytest.fixture
async def client(app, settings):
    from fusion_model_hub.server.auth import set_auth_enabled

    set_auth_enabled(False)
    engine = get_engine(settings.db_url)
    await init_db(engine)
    init_deps(settings, engine)
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


class TestCatalogApi:
    async def test_list_empty(self, client, settings):
        resp = await client.get("/api/v1/catalog")
        assert resp.status_code == 200
        assert resp.json() == {"models": [], "total": 0, "schemaVersion": 1}

    async def test_list_and_get(self, client, settings):
        Path(settings.catalog_dir).mkdir(parents=True)
        Path(settings.catalog_dir, "test-model.json").write_text(json.dumps(_entry()))
        resp = await client.get("/api/v1/catalog")
        assert resp.json()["total"] == 1
        resp = await client.get("/api/v1/catalog/test-model")
        assert resp.status_code == 200
        assert resp.json()["contextWindowTokens"] == 32768

    async def test_invalid_file_skipped(self, client, settings):
        Path(settings.catalog_dir).mkdir(parents=True)
        Path(settings.catalog_dir, "good.json").write_text(json.dumps(_entry(name="good")))
        Path(settings.catalog_dir, "bad.json").write_text("{not json")
        resp = await client.get("/api/v1/catalog")
        body = resp.json()
        assert body["total"] == 1
        assert body["models"][0]["name"] == "good"

    async def test_get_by_hf_name_and_legacy_slugs(self, client, settings):
        # #113: canonical org/model names reachable via raw path and legacy
        # seed slugs (org--model, org__model).
        Path(settings.catalog_dir).mkdir(parents=True)
        Path(settings.catalog_dir, "org__m.json").write_text(json.dumps(_entry(name="org/m")))
        for path in (
            "/api/v1/catalog/org/m",
            "/api/v1/catalog/org--m",
            "/api/v1/catalog/org__m",
            "/api/v1/catalog/org%2Fm",
        ):
            resp = await client.get(path)
            assert resp.status_code == 200, (path, resp.text)
            assert resp.json()["name"] == "org/m"

    async def test_get_missing_404(self, client):
        resp = await client.get("/api/v1/catalog/nope")
        assert resp.status_code == 404
