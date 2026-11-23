"""
API Key 分发管理路由模块 - 处理 /api-keys/* 相关的 HTTP 请求
"""

import os

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse

from config import get_api_password
from log import log
from src.models import ApiKeyCreateRequest, ApiKeyUpdateRequest
from src.storage.database import get_database
from src.usage_log import flush_usage_logs
from src.utils import generate_api_key, verify_panel_token

router = APIRouter(prefix="/api-keys", tags=["api-keys"])


@router.get("/list")
async def list_api_keys(token: str = Depends(verify_panel_token)):
    """列出所有 API Key 及其统计信息"""
    try:
        database = await get_database()
        await flush_usage_logs()
        # 自动从 API_PASSWORD 迁移尚未入库的环境变量 Key，确保历史 Key 可见可管
        env_raw = await get_api_password()
        await database.sync_env_api_keys(env_raw)
        items = await database.list_api_keys_with_stats()

        env_keys = [k.strip() for k in str(env_raw or "").split(",") if k.strip()]
        env_key_set = set(env_keys)
        for item in items:
            item["from_env"] = item["key_value"] in env_key_set

        return JSONResponse(content={
            "items": items,
            "env_locked": bool(os.getenv("API_PASSWORD")),
            "env_key_count": len(env_keys),
        })
    except Exception as e:
        log.error(f"获取 API Key 列表失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/create")
async def create_api_key(
    request: ApiKeyCreateRequest,
    token: str = Depends(verify_panel_token),
):
    """创建或自动生成新的 API Key"""
    try:
        raw_key = (request.key_value or "").strip()
        if not raw_key:
            raw_key = generate_api_key()
        if "," in raw_key or any(ch.isspace() for ch in raw_key):
            raise HTTPException(status_code=400, detail="API Key 不能包含逗号或空白字符")
        if len(raw_key) < 8:
            raise HTTPException(status_code=400, detail="API Key 长度至少 8 位")

        name = request.name.strip() or f"Key-{raw_key[:10]}"
        note = request.note.strip()

        database = await get_database()
        created = await database.create_api_key(
            name=name,
            key_value=raw_key,
            note=note,
            enabled=request.enabled,
        )
        return JSONResponse(content={
            "message": "API Key 创建成功",
            "item": created,
        })
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        log.error(f"创建 API Key 失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/{key_id}/update")
async def update_api_key(
    key_id: int,
    request: ApiKeyUpdateRequest,
    token: str = Depends(verify_panel_token),
):
    """更新 API Key 名称、备注或启用状态"""
    try:
        database = await get_database()
        updated = await database.update_api_key(
            key_id,
            name=request.name.strip() if request.name is not None else None,
            note=request.note.strip() if request.note is not None else None,
            enabled=request.enabled,
        )
        if not updated:
            raise HTTPException(status_code=404, detail="API Key 不存在")
        return JSONResponse(content={
            "message": "API Key 更新成功",
            "item": updated,
        })
    except HTTPException:
        raise
    except Exception as e:
        log.error(f"更新 API Key 失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{key_id}")
async def delete_api_key(
    key_id: int,
    token: str = Depends(verify_panel_token),
):
    """删除 API Key"""
    try:
        database = await get_database()
        items = await database.list_api_keys_with_stats()
        target = next((item for item in items if item["id"] == key_id), None)
        if not target:
            raise HTTPException(status_code=404, detail="API Key 不存在")

        env_raw = await get_api_password()
        env_keys = {k.strip() for k in str(env_raw or "").split(",") if k.strip()}
        if os.getenv("API_PASSWORD") and target["key_value"] in env_keys:
            raise HTTPException(
                status_code=400,
                detail="该 Key 同时存在于环境变量 API_PASSWORD 中，删除后仍会由环境变量兜底生效；请先将其禁用，或在 .env 中移除后再删",
            )

        deleted = await database.delete_api_key(key_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="API Key 不存在")
        return JSONResponse(content={"message": "API Key 已删除"})
    except HTTPException:
        raise
    except Exception as e:
        log.error(f"删除 API Key 失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))
