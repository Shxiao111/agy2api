from typing import Optional
import asyncio
import secrets
import time

from config import get_api_password, get_panel_password
from fastapi import Depends, HTTPException, Header, Query, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from log import log

# HTTP Bearer security scheme
security = HTTPBearer()

# ====================== OAuth Configuration ======================

# Antigravity 官方语言服务枢纽 (Antigravity Hub) 指纹常量
# 出站 User-Agent 对齐官方 Hub 签名（版本号与 CL 为 Google Piper 内部构建点，
# 必须成对出现、全球正版客户端统一，切勿随机变动）：
#   antigravity/hub/{OFFICIAL_HUB_VERSION} (aidev_client; os_type=windows; arch=amd64; cl={OFFICIAL_HUB_CL})
OFFICIAL_HUB_VERSION = "2.28.0"
OFFICIAL_HUB_CL = "1008300195"
_HUB_FINGERPRINT_OS = "windows"
_HUB_FINGERPRINT_ARCH = "amd64"

ANTIGRAVITY_USER_AGENT = (
    f"antigravity/hub/{OFFICIAL_HUB_VERSION} "
    f"(aidev_client; os_type={_HUB_FINGERPRINT_OS}; "
    f"arch={_HUB_FINGERPRINT_ARCH}; cl={OFFICIAL_HUB_CL})"
)
# 兼容旧引用
ANTIGRAVITY_CLI_VERSION = OFFICIAL_HUB_VERSION
ANTIGRAVITY_CLI_PLATFORM = f"{_HUB_FINGERPRINT_OS}/{_HUB_FINGERPRINT_ARCH}"
log.info(f"当前 Antigravity Hub 出站指纹: {ANTIGRAVITY_USER_AGENT}")

# Antigravity OAuth Configuration
ANTIGRAVITY_CLIENT_ID = "1071006060591-tmhssin2h21lcre235vtolojh4g403ep.apps.googleusercontent.com"
ANTIGRAVITY_CLIENT_SECRET = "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"
ANTIGRAVITY_SCOPES = [
    'https://www.googleapis.com/auth/cloud-platform',
    'https://www.googleapis.com/auth/userinfo.email',
    'https://www.googleapis.com/auth/userinfo.profile',
    'https://www.googleapis.com/auth/cclog',
    'https://www.googleapis.com/auth/experimentsandconfigs'
]

# 统一的 Token URL（两种模式相同）
TOKEN_URL = "https://oauth2.googleapis.com/token"

# 回调服务器配置
CALLBACK_HOST = "localhost"

# ====================== Model Helper Functions ======================

# 抗截断模型前缀
_ANTI_TRUNCATION_PREFIX = "抗截断-"


def is_anti_truncation_model(model_name: str) -> bool:
    """Check if model name indicates anti-truncation should be used."""
    return model_name.startswith(_ANTI_TRUNCATION_PREFIX)


def get_base_model_from_feature_model(model_name: str) -> str:
    """Get base model name from feature model name."""
    if model_name.startswith(_ANTI_TRUNCATION_PREFIX):
        return model_name[len(_ANTI_TRUNCATION_PREFIX) :]
    return model_name


# ====================== Authentication Functions ======================

async def authenticate_flexible(
    request: Request,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None, alias="x-api-key"),
    access_token: Optional[str] = Header(None, alias="access_token"),
    x_goog_api_key: Optional[str] = Header(None, alias="x-goog-api-key"),
    x_anthropic_auth_token: Optional[str] = Header(None, alias="x-anthropic-auth-token"),
    anthropic_auth_token: Optional[str] = Header(None, alias="anthropic-auth-token"),
    key: Optional[str] = Query(None)
) -> str:
    """
    统一的灵活认证函数，支持多种认证方式

    此函数可以直接用作 FastAPI 的 Depends 依赖

    支持的认证方式:
        - URL 参数: key
        - HTTP 头部: Authorization (Bearer token)
        - HTTP 头部: x-api-key
        - HTTP 头部: access_token
        - HTTP 头部: x-goog-api-key
        - HTTP 头部: x-anthropic-auth-token
        - HTTP 头部: anthropic-auth-token

    Args:
        request: FastAPI Request 对象
        authorization: Authorization 头部值（自动注入）
        x_api_key: x-api-key 头部值（自动注入）
        access_token: access_token 头部值（自动注入）
        x_goog_api_key: x-goog-api-key 头部值（自动注入）
        x_anthropic_auth_token: x-anthropic-auth-token 头部值（自动注入）
        anthropic_auth_token: anthropic-auth-token 头部值（自动注入）
        key: URL 参数 key（自动注入）

    Returns:
        验证通过的token

    Raises:
        HTTPException: 认证失败时抛出异常

    使用示例:
        @router.post("/endpoint")
        async def endpoint(token: str = Depends(authenticate_flexible)):
            # token 已验证通过
            pass
    """
    password = await get_api_password()
    token = None
    auth_method = None

    # 1. 尝试从 URL 参数 key 获取（Google 官方标准方式）
    if key:
        token = key
        auth_method = "URL parameter 'key'"

    # 2. 尝试从 x-goog-api-key 头部获取（Google API 标准方式）
    elif x_goog_api_key:
        token = x_goog_api_key
        auth_method = "x-goog-api-key header"

    # 3. 尝试从 x-anthropic-auth-token 头部获取（Anthropic 标准方式）
    elif x_anthropic_auth_token:
        token = x_anthropic_auth_token
        auth_method = "x-anthropic-auth-token header"

    # 4. 尝试从 anthropic-auth-token 头部获取（Anthropic 替代方式）
    elif anthropic_auth_token:
        token = anthropic_auth_token
        auth_method = "anthropic-auth-token header"

    # 5. 尝试从 x-api-key 头部获取
    elif x_api_key:
        token = x_api_key
        auth_method = "x-api-key header"

    # 6. 尝试从 access_token 头部获取
    elif access_token:
        token = access_token
        auth_method = "access_token header"

    # 7. 尝试从 Authorization 头部获取
    elif authorization:
        if not authorization.startswith("Bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authentication scheme. Use 'Bearer <token>'",
                headers={"WWW-Authenticate": "Bearer"},
            )
        token = authorization[7:]  # 移除 "Bearer " 前缀
        auth_method = "Authorization Bearer header"

    # 检查是否提供了任何认证凭据
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication credentials. Use 'key' URL parameter, 'x-goog-api-key', 'x-anthropic-auth-token', 'anthropic-auth-token', 'x-api-key', 'access_token' header, or 'Authorization: Bearer <token>'",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    # 优先检查数据库 api_keys 缓存（支持网页分发、名称/备注、启用/禁用与用量统计）
    matched_key_id = None
    matched_key_name = ""
    try:
        from src.storage.database import get_database
        database = await get_database()
        key_info = database.lookup_cached_api_key(token)
        if key_info is not None:
            if not key_info.get("enabled", True):
                log.debug(f"Authentication failed: disabled API key ({auth_method})")
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="API Key 已被禁用"
                )
            matched_key_id = key_info.get("id")
            matched_key_name = key_info.get("name") or ""
        else:
            # 兜底兼容环境变量/配置中的 API_PASSWORD（逗号分隔）
            valid_keys = [k.strip() for k in str(password).split(",") if k.strip()]
            if token not in valid_keys:
                log.debug(f"Authentication failed using {auth_method}")
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="密码错误"
                )
            matched_key_name = "API_PASSWORD"
    except HTTPException:
        raise
    except Exception as e:
        log.warning(f"API Key 数据库校验异常，回退环境变量校验: {e}")
        valid_keys = [k.strip() for k in str(password).split(",") if k.strip()]
        if token not in valid_keys:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="密码错误"
            )
        matched_key_name = "API_PASSWORD"

    if hasattr(request, "state"):
        request.state.api_key_id = matched_key_id
        request.state.api_key_name = matched_key_name

    if matched_key_id is not None:
        _schedule_touch_api_key(matched_key_id)

    log.debug(f"Authentication successful using {auth_method}")
    return token


_last_key_touch: dict[int, float] = {}
_KEY_TOUCH_INTERVAL = 30.0


def _schedule_touch_api_key(key_id: int) -> None:
    """节流异步更新 API Key 最后使用时间，避免每次请求写库"""
    now = time.time()
    if now - _last_key_touch.get(key_id, 0.0) < _KEY_TOUCH_INTERVAL:
        return
    _last_key_touch[key_id] = now

    async def _touch():
        from src.storage.database import get_database
        db = await get_database()
        await db.touch_api_key_last_used(key_id, now)

    try:
        asyncio.get_running_loop().create_task(_touch())
    except RuntimeError:
        pass


def generate_api_key(prefix: str = "sk-") -> str:
    """生成高强度随机 API Key"""
    return f"{prefix}{secrets.token_hex(16)}"


# 为了保持向后兼容，保留旧函数名作为别名
authenticate_bearer = authenticate_flexible
authenticate_gemini_flexible = authenticate_flexible


# ====================== Panel Authentication Functions ======================

async def verify_panel_token(credentials: HTTPAuthorizationCredentials = Depends(security)) -> str:
    """
    简化的控制面板密码验证函数

    直接验证Bearer token是否等于控制面板密码

    Args:
        credentials: HTTPAuthorizationCredentials 自动注入

    Returns:
        验证通过的token

    Raises:
        HTTPException: 密码错误时抛出401异常
    """

    password = await get_panel_password()
    if credentials.credentials != password:
        raise HTTPException(status_code=401, detail="密码错误")
    return credentials.credentials
