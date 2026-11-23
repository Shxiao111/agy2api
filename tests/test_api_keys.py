"""API Key 分发管理、认证校验与按 Key 用量统计测试。"""
import importlib
import sys

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.panel import router as panel_router
from src.storage import database as db_mod
from src.usage_log import flush_usage_logs, record_usage_log
from src.utils import authenticate_flexible


async def _setup_temp_db(tmp_path, monkeypatch):
    monkeypatch.setenv("CREDENTIALS_DIR", str(tmp_path))
    monkeypatch.delenv("POSTGRESQL_URI", raising=False)
    await db_mod.close_database()
    db = await db_mod.get_database()
    return db


async def test_api_keys_crud_auth_and_usage_stats(tmp_path, monkeypatch):
    monkeypatch.setenv("API_PASSWORD", "env-key-1,env-key-2")
    monkeypatch.setenv("PANEL_PASSWORD", "panel-secret")
    db = await _setup_temp_db(tmp_path, monkeypatch)

    try:
        app = FastAPI()
        app.include_router(panel_router)

        from fastapi import Depends, Request

        @app.get("/test-auth")
        async def _test_auth(request: Request, token: str = Depends(authenticate_flexible)):
            return {
                "token": token,
                "api_key_id": getattr(request.state, "api_key_id", None),
                "api_key_name": getattr(request.state, "api_key_name", ""),
            }

        with TestClient(app) as client:
            headers = {"Authorization": "Bearer panel-secret"}

            # 1. 列出 Key：自动从 API_PASSWORD 同步两个历史 Key
            res = client.get("/api-keys/list", headers=headers)
            assert res.status_code == 200
            data = res.json()
            assert data["env_locked"] is True
            assert len(data["items"]) == 2
            assert all(it["from_env"] for it in data["items"])
            env_key_1_id = next(it["id"] for it in data["items"] if it["key_value"] == "env-key-1")

            # 2. 创建自动生成的 Key（热生效）
            res = client.post(
                "/api-keys/create",
                headers=headers,
                json={"name": "好友A", "note": "Claude Code"},
            )
            assert res.status_code == 200
            created = res.json()["item"]
            assert created["key_value"].startswith("sk-")
            assert created["enabled"] is True

            # 3. 使用新建 Key 调用 API 校验成功，并注入 request.state
            auth_res = client.get("/test-auth", headers={"Authorization": f"Bearer {created['key_value']}"})
            assert auth_res.status_code == 200
            assert auth_res.json()["api_key_id"] == created["id"]
            assert auth_res.json()["api_key_name"] == "好友A"

            # 4. 写入一条关联该 Key 的 usage_log，检查统计和日志筛选
            await record_usage_log({
                "api_format": "openai",
                "model_name": "gemini-2.5-flash",
                "upstream_model_name": "gemini-2.5-flash",
                "credential_email": "u@example.com",
                "api_key_id": created["id"],
                "api_key_name": created["name"],
                "is_stream": False,
                "status_code": 200,
                "success": True,
                "use_time": 0.5,
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
            })
            await flush_usage_logs()

            list_res = client.get("/api-keys/list", headers=headers)
            assert list_res.status_code == 200
            created_row = next(it for it in list_res.json()["items"] if it["id"] == created["id"])
            assert created_row["stats"]["total_requests"] == 1
            assert created_row["stats"]["total_tokens"] == 150

            logs_res = client.get(f"/usage-logs/list?api_key_id={created['id']}", headers=headers)
            assert logs_res.status_code == 200
            assert logs_res.json()["total"] == 1
            assert logs_res.json()["items"][0]["api_key_name"] == "好友A"

            # 5. 禁用环境变量 Key（env-key-1）应立即拦截，禁用新建 Key 同样拦截
            upd_env = client.post(
                f"/api-keys/{env_key_1_id}/update",
                headers=headers,
                json={"enabled": False},
            )
            assert upd_env.status_code == 200
            assert client.get("/test-auth", headers={"Authorization": "Bearer env-key-1"}).status_code == 403
            assert client.get("/test-auth", headers={"Authorization": "Bearer env-key-2"}).status_code == 200

            # 环境变量 Key 不允许直接删除（防止误以为删除后环境变量失效）
            del_env = client.delete(f"/api-keys/{env_key_1_id}", headers=headers)
            assert del_env.status_code == 400

            # 6. 删除新建 Key 后立即失效
            del_res = client.delete(f"/api-keys/{created['id']}", headers=headers)
            assert del_res.status_code == 200
            assert client.get("/test-auth", headers={"Authorization": f"Bearer {created['key_value']}"}).status_code == 403
    finally:
        await db_mod.close_database()
