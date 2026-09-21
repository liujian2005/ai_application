"""配置与凭据读取。所有密钥只从环境变量 / .env 读取，代码与仓库内不得出现 Key。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# "合规"所需的最低证据充分度：合规必须建立在"确实看到了"之上（CONTEXT.md 边界准则三）
DEFAULT_COMPLIANCE_MIN_SUFFICIENCY = 0.70

# 同门店 + 同批照片的幂等窗口（分钟）：窗口内重复提交视为双击/重试，短路复用不消耗模型调用（F11）
DEFAULT_IDEMPOTENCY_WINDOW_MINUTES = 10.0


def _load_dotenv() -> None:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
    except Exception:
        # 无 python-dotenv 时的最小实现
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@dataclass
class Settings:
    """运行期配置。provider=mock 时不会发起任何网络请求。"""

    provider: str = "mock"                      # mock | openai_compat
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    timeout: int = 60
    max_photos: int = 12
    max_photo_mb: float = 8.0
    confidence_threshold: float = 0.70          # 低于此值 → suspect（T3）
    compliance_min_sufficiency: float = DEFAULT_COMPLIANCE_MIN_SUFFICIENCY  # 低于此值 → 整店结论"无法判断"
    self_consistency_n: int = 1                 # >1 时对高危项做多次采样
    idempotency_window_minutes: float = DEFAULT_IDEMPOTENCY_WINDOW_MINUTES  # 同店同批照片的幂等窗口
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    web_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "agent" / "web")
    rules_path: Path = field(default_factory=lambda: PROJECT_ROOT / "agent" / "rules.yaml")
    font_path: str | None = None
    thresholds: dict = field(default_factory=dict)      # 覆盖 quality_gate 默认阈值
    brand_params: dict = field(default_factory=dict)    # 覆盖 rules.yaml 的品牌参数

    @property
    def is_mock(self) -> bool:
        return self.provider != "openai_compat" or not self.api_key

    def ensure_dirs(self) -> None:
        for sub in ("inspections", "media", "reports"):
            (self.data_dir / sub).mkdir(parents=True, exist_ok=True)

    def media_dir_for(self, inspection_id: str) -> Path:
        path = self.data_dir / "media" / inspection_id
        path.mkdir(parents=True, exist_ok=True)
        return path


def find_cjk_font() -> str | None:
    """Windows 常见中文字体；找不到返回 None（调用方降级为英文标签）。"""
    candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\Deng.ttf",
        r"C:\Windows\Fonts\msjh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    return None


def _clean(value: str | None) -> str:
    """`.env` 里 `KEY=   # 注释` 会被 python-dotenv 原样当成值（实测踩过）。

    因此把"注释形态"的值一律视为空；模板里也要求注释单独成行。
    """
    text = (value or "").strip()
    return "" if text.startswith("#") else text


def _num(value: str | None, default: float) -> float:
    try:
        return float(_clean(value) or default)
    except ValueError:
        return default


def get_settings(**overrides) -> Settings:
    _load_dotenv()
    provider = _clean(os.getenv("VLM_PROVIDER")) or "mock"
    provider = {"openai": "openai_compat", "openai-compatible": "openai_compat"}.get(provider, provider)
    settings = Settings(
        provider=provider,
        base_url=_clean(os.getenv("VLM_BASE_URL")).rstrip("/"),
        api_key=_clean(os.getenv("VLM_API_KEY")),
        model=_clean(os.getenv("VLM_MODEL")),
        timeout=int(_num(os.getenv("VLM_TIMEOUT"), 60)),
        confidence_threshold=_num(os.getenv("CONFIDENCE_THRESHOLD"), 0.70),
        compliance_min_sufficiency=_num(os.getenv("COMPLIANCE_MIN_SUFFICIENCY"),
                                        DEFAULT_COMPLIANCE_MIN_SUFFICIENCY),
        self_consistency_n=int(_num(os.getenv("SELF_CONSISTENCY_N"), 1)),
        idempotency_window_minutes=_num(os.getenv("IDEMPOTENCY_WINDOW_MINUTES"),
                                        DEFAULT_IDEMPOTENCY_WINDOW_MINUTES),
    )
    settings.font_path = _clean(os.getenv("CJK_FONT")) or find_cjk_font()
    data_dir = _clean(os.getenv("DATA_DIR"))
    if data_dir:
        settings.data_dir = Path(data_dir).expanduser()
    settings.ensure_dirs()
    for key, value in overrides.items():
        setattr(settings, key, value)
    return settings
