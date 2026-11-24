"""凭证模型列表自动刷新与按需自愈测试。"""

import asyncio
from unittest.mock import AsyncMock

import pytest

import config
from src.api import antigravity


@pytest.fixture(autouse=True)
def _reset_refresh_state():
    antigravity._reset_models_refresh_state()
    yield
    antigravity._reset_models_refresh_state()


class _FakeDatabase:
    def __init__(self, creds: dict[str, list[str]]):
        # email -> supported_models
        self.creds = {k: list(v) for k, v in creds.items()}

    async def get_enabled_credential_emails(self):
        return list(self.creds.keys())


async def test_on_demand_refresh_recovers_new_model_and_respects_cooldown(monkeypatch):
    """旧 supported_models 缺少新模型时，首次请求按需刷新后成功；对真不存在的模型受冷却保护。"""
    fake_db = _FakeDatabase({"a@example.com": ["gemini-4-argon-medium"]})
    refresh_calls: list[str] = []

    async def fake_get_db():
        return fake_db

    async def fake_refresh_cred(email: str, credential_data=None):
        refresh_calls.append(email)
        fake_db.creds[email] = [
            "gemini-4-argon-medium",
            "gemini-4-carbon-medium",
            "gemini-4-neon-medium",
        ]
        return fake_db.creds[email]

    async def fake_get_valid_cred(model_name=None, session_key=None, exclude_emails=None):
        for email, models in fake_db.creds.items():
            if model_name in models:
                return email, {"access_token": "tok", "project_id": "proj"}
        return None

    monkeypatch.setattr(antigravity, "get_database", fake_get_db)
    monkeypatch.setattr(antigravity, "refresh_credential_models", fake_refresh_cred)
    monkeypatch.setattr(antigravity, "get_valid_credential", fake_get_valid_cred)

    # 1. 新模型首次命中旧缓存 -> 触发按需刷新 -> 重试拿到凭证
    res = await antigravity._get_valid_credential_with_model_refresh("gemini-4-neon-medium", "sess-1")
    assert res is not None
    assert res[0] == "a@example.com"
    assert refresh_calls == ["a@example.com"]

    # 2. 冷却期内请求不存在的模型 -> 不再重复触发上游刷新
    res2 = await antigravity._get_valid_credential_with_model_refresh("nonexistent-model", "sess-2")
    assert res2 is None
    assert refresh_calls == ["a@example.com"]


async def test_concurrent_on_demand_refresh_single_flight_unblocks_all_waiters(monkeypatch):
    """两个并发请求同时遇到新模型时只刷一轮上游，且两个请求都能在刷新后拿到凭证。"""
    fake_db = _FakeDatabase({"a@example.com": ["gemini-4-argon-medium"]})
    refresh_calls: list[str] = []

    async def fake_get_db():
        return fake_db

    async def fake_refresh_cred(email: str, credential_data=None):
        refresh_calls.append(email)
        await asyncio.sleep(0.03)
        fake_db.creds[email] = ["gemini-4-argon-medium", "gemini-4-carbon-high"]
        return fake_db.creds[email]

    async def fake_get_valid_cred(model_name=None, session_key=None, exclude_emails=None):
        for email, models in fake_db.creds.items():
            if model_name in models:
                return email, {"access_token": "tok", "project_id": "proj"}
        return None

    monkeypatch.setattr(antigravity, "get_database", fake_get_db)
    monkeypatch.setattr(antigravity, "refresh_credential_models", fake_refresh_cred)
    monkeypatch.setattr(antigravity, "get_valid_credential", fake_get_valid_cred)

    r1, r2 = await asyncio.gather(
        antigravity._get_valid_credential_with_model_refresh("gemini-4-carbon-high", "s1"),
        antigravity._get_valid_credential_with_model_refresh("gemini-4-carbon-high", "s2"),
    )
    assert r1 is not None and r1[0] == "a@example.com"
    assert r2 is not None and r2[0] == "a@example.com"
    assert refresh_calls == ["a@example.com"]


async def test_background_refresh_loop_runs_startup_and_scheduled_with_jitter_and_stagger(monkeypatch):
    """后台任务启动即错峰刷新，随后按带 ±10% 抖动的周期继续刷新，并可干净停止。"""
    calls: list[tuple[str, tuple[float, float] | None]] = []
    sleep_durations: list[float] = []
    scheduled_event = asyncio.Event()

    async def fake_interval():
        return 100

    real_sleep = asyncio.sleep

    async def fake_sleep(seconds):
        sleep_durations.append(seconds)
        await real_sleep(0.01)

    async def fake_refresh_all(
        *, concurrency=5, min_interval=0.0, stagger_range=None, reason="manual"
    ):
        calls.append((reason, stagger_range))
        if reason == "scheduled":
            scheduled_event.set()
        return {"total": 1, "refreshed": 1, "failed": 0, "skipped": 0}

    monkeypatch.setattr(antigravity, "get_model_refresh_interval", fake_interval)
    monkeypatch.setattr(antigravity, "refresh_all_enabled_credentials_models", fake_refresh_all)
    monkeypatch.setattr(antigravity.asyncio, "sleep", fake_sleep)

    task = antigravity.start_models_refresh_loop()
    assert antigravity.start_models_refresh_loop() is task  # 幂等
    await asyncio.wait_for(scheduled_event.wait(), timeout=2.0)
    await antigravity.stop_models_refresh_loop()

    assert task.done()
    assert calls[0] == ("startup", antigravity._MODELS_REFRESH_STAGGER_RANGE)
    assert ("scheduled", antigravity._MODELS_REFRESH_STAGGER_RANGE) in calls
    assert sleep_durations and all(90.0 <= d <= 110.0 for d in sleep_durations)


async def test_staggered_refresh_spaces_credentials_serially(monkeypatch):
    """启用 stagger_range 时，多凭证串行探测并在相邻凭证之间随机休眠。"""
    fake_db = _FakeDatabase({
        "a@example.com": [],
        "b@example.com": [],
        "c@example.com": [],
    })
    refreshed_emails: list[str] = []
    stagger_sleeps: list[float] = []

    async def fake_get_db():
        return fake_db

    async def fake_refresh_cred(email: str, credential_data=None):
        refreshed_emails.append(email)
        return ["gemini-4-neon-medium"]

    async def fake_sleep(seconds):
        stagger_sleeps.append(seconds)

    monkeypatch.setattr(antigravity, "get_database", fake_get_db)
    monkeypatch.setattr(antigravity, "refresh_credential_models", fake_refresh_cred)
    monkeypatch.setattr(antigravity.asyncio, "sleep", fake_sleep)

    summary = await antigravity.refresh_all_enabled_credentials_models(
        stagger_range=(2.0, 8.0),
        reason="scheduled",
    )
    assert summary == {"total": 3, "refreshed": 3, "failed": 0, "skipped": 0}
    assert set(refreshed_emails) == {"a@example.com", "b@example.com", "c@example.com"}
    assert len(stagger_sleeps) == 2
    assert all(2.0 <= d <= 8.0 for d in stagger_sleeps)


async def test_background_refresh_loop_disabled_when_interval_zero(monkeypatch):
    """MODEL_REFRESH_INTERVAL=0 时不执行任何刷新。"""
    mock_refresh = AsyncMock()
    monkeypatch.setattr(antigravity, "get_model_refresh_interval", AsyncMock(return_value=0))
    monkeypatch.setattr(antigravity, "refresh_all_enabled_credentials_models", mock_refresh)

    task = antigravity.start_models_refresh_loop()
    await asyncio.wait_for(task, timeout=2.0)
    mock_refresh.assert_not_called()


async def test_get_model_refresh_interval_parsing(monkeypatch):
    """配置解析覆盖默认值(86400)、环境变量、禁用值(0)、负数钳制与非法值回退。"""
    monkeypatch.setattr(config, "_config_initialized", True)
    monkeypatch.setattr(config, "_config_cache", {})
    monkeypatch.delenv("MODEL_REFRESH_INTERVAL", raising=False)
    assert await config.get_model_refresh_interval() == 86400

    monkeypatch.setenv("MODEL_REFRESH_INTERVAL", "900")
    assert await config.get_model_refresh_interval() == 900

    monkeypatch.setenv("MODEL_REFRESH_INTERVAL", "0")
    assert await config.get_model_refresh_interval() == 0

    monkeypatch.setenv("MODEL_REFRESH_INTERVAL", "-10")
    assert await config.get_model_refresh_interval() == 0

    monkeypatch.setenv("MODEL_REFRESH_INTERVAL", "not-a-number")
    assert await config.get_model_refresh_interval() == 86400


async def test_get_enabled_credential_emails_filters_disabled(tmp_path, monkeypatch):
    """数据库 get_enabled_credential_emails 仅返回未禁用凭证。"""
    from src.storage import database as db_mod

    monkeypatch.setenv("CREDENTIALS_DIR", str(tmp_path))
    monkeypatch.delenv("POSTGRESQL_URI", raising=False)
    await db_mod.close_database()
    db = await db_mod.get_database()
    try:
        await db.store_credential("enabled1@example.com", {"access_token": "t1"})
        await db.store_credential("disabled1@example.com", {"access_token": "t2"})
        await db.store_credential("enabled2@example.com", {"access_token": "t3"})
        await db.update_credential_state("disabled1@example.com", {"disabled": True})

        emails = await db.get_enabled_credential_emails()
        assert emails == ["enabled1@example.com", "enabled2@example.com"]
    finally:
        await db_mod.close_database()
