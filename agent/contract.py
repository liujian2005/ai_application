"""输出契约（唯一真相）。

本模块只定义 pydantic 数据模型与枚举，不得 import 其他业务模块。
契约定义见 docs/prd/00-foundation/接口契约总表.md，改动必须同步该文件与测试。
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from enum import Enum

from pydantic import BaseModel, Field

ENGINE_VERSION = "0.2.0"

DISCLAIMER = (
    "本结论由 AI 辅助生成，不直接作为奖惩依据；高严重度项须人工确认。"
    "标注为“演示模式”的报告由离线占位判定产生，不代表真实识别能力。"
)

DEADLINE_DAYS = {"高": 1, "中": 3, "低": 7}


class Severity(str, Enum):
    HIGH = "高"
    MEDIUM = "中"
    LOW = "低"


class Result(str, Enum):
    PASS = "合规"
    FAIL = "不合规"
    UNKNOWN = "无法判断"


class Status(str, Enum):
    CONFIRMED = "confirmed"
    SUSPECT = "suspect"


class ReasonType(str, Enum):
    T1 = "T1"
    T2 = "T2"


class Action(str, Enum):
    RETAKE = "retake"
    HUMAN = "human"


class Method(str, Enum):
    QUALITY_GATE = "quality_gate"
    CV_GEOMETRY = "cv_geometry"
    CV_COLOR = "cv_color"
    CV_COUNT = "cv_count"
    VLM_LOCAL = "vlm_local"
    VLM_SEMANTIC = "vlm_semantic"
    HUMAN = "human"


class Camera(str, Enum):
    WINDOW = "橱窗模特"
    HANG_FRONT = "挂装正面"
    HANG_CLOSE = "挂装近景"
    SIDE_HANG = "侧挂区"
    STACK = "叠装中岛"
    SHOES = "鞋包配件"
    PRICE_TAG = "价签近景"
    PASSAGE = "通道与消防"
    OVERVIEW = "全景"
    UNSPECIFIED = "未指定"


class Tile(BaseModel):
    region: str
    key: str
    bbox: list[int]
    status: str
    reasons: list[str] = Field(default_factory=list)
    blur: float
    mean_lum: float
    contrast: float
    under_ratio: float
    over_ratio: float
    # 高光溢出判据（PH-002 主判据）：旧报告缺这两个字段时按 0.0 解析（向后兼容）
    highlight_ratio: float = 0.0
    highlight_flat_ratio: float = 0.0


class PhotoQuality(BaseModel):
    status: str
    ok: int
    warn: int
    fail: int
    tiles: list[Tile] = Field(default_factory=list)
    annotated_url: str | None = None


class Photo(BaseModel):
    id: str
    filename: str
    camera: str
    size: list[int]
    quality: PhotoQuality
    duplicate_of: str | None = None


class Finding(BaseModel):
    id: str
    rule_id: str
    category: str
    title: str
    issue: str
    standard: str
    source: str
    region: str
    camera: str
    photo_id: str
    bbox: list[int]
    severity: Severity
    confidence: float
    status: Status = Status.CONFIRMED
    requires_human: bool = False
    method: Method
    evidence_url: str
    remediation: str
    suggested_deadline: str


class CannotJudge(BaseModel):
    rule_id: str
    category: str
    title: str
    reason_type: ReasonType
    reason: str
    camera: str | None = None
    photo_id: str | None = None
    action: Action = Action.RETAKE


class Summary(BaseModel):
    high: int = 0
    medium: int = 0
    low: int = 0
    suspects: int = 0
    cannot_judge: int = 0
    judged_rules: int = 0
    total_rules: int = 0


class Report(BaseModel):
    inspection_id: str
    store_id: str
    store_name: str = ""
    submitted_at: str
    provider: str
    model: str | None = None
    rules_version: str
    engine_version: str = ENGINE_VERSION
    result: Result
    result_reason: str
    evidence_sufficiency: float = 0.0
    summary: Summary = Field(default_factory=Summary)
    photos: list[Photo] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    suspects: list[Finding] = Field(default_factory=list)
    cannot_judge: list[CannotJudge] = Field(default_factory=list)
    disclaimer: str = DISCLAIMER
    # 提交元信息（可选，默认 None；语义见《接口契约总表》§2 不变量 7）：
    # duplicate_of   = 本次提交被幂等短路，复用该编号的既有报告（未新建记录、未消耗模型调用）
    # photo_reuse_of = 本批照片与更早一次记录完全相同（超出幂等窗口 或 跨门店），新建记录但提请核实
    duplicate_of: str | None = None
    photo_reuse_of: str | None = None

    @property
    def is_mock(self) -> bool:
        return self.provider == "mock"


class ContractViolation(Exception):
    """输出契约不变量被违反。引擎宁可报错，也不输出不合契约的报告。"""


def new_inspection_id(now: datetime | None = None) -> str:
    now = now or datetime.now()
    return f"insp_{now:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:4]}"


def deadline_for(severity: Severity, base: datetime | None = None) -> str:
    base = base or datetime.now()
    days = DEADLINE_DAYS.get(severity.value if isinstance(severity, Severity) else str(severity), 3)
    return (base + timedelta(days=days)).strftime("%Y-%m-%d")


def check_invariants(report: Report, all_rule_ids: set[str] | None = None) -> list[str]:
    """校验《接口契约总表》§2 的不变量，返回违规列表（空表示通过）。"""
    problems: list[str] = []

    for f in list(report.findings) + list(report.suspects):
        if not f.bbox:
            problems.append(f"{f.rule_id}: finding/suspect 缺少 bbox")
        if not f.evidence_url:
            problems.append(f"{f.rule_id}: finding/suspect 缺少 evidence_url")
        if f.severity == Severity.HIGH and not f.requires_human:
            problems.append(f"{f.rule_id}: 高严重度必须 requires_human=True")
        if f.status == Status.SUSPECT and not f.requires_human:
            problems.append(f"{f.rule_id}: suspect 必须 requires_human=True")

    for c in report.cannot_judge:
        if c.action == Action.RETAKE and c.reason_type != ReasonType.T1:
            problems.append(f"{c.rule_id}: action=retake 必须 reason_type=T1")

    if report.result == Result.PASS and (report.findings):
        problems.append("result=合规 但存在 findings")

    if report.result == Result.FAIL and not report.findings:
        problems.append("result=不合规 但没有任何 finding")

    ids = [f.rule_id for f in report.findings] + [f.rule_id for f in report.suspects] + [
        c.rule_id for c in report.cannot_judge
    ]
    if len(ids) != len(set(ids)):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        problems.append(f"三类结果出现重复规则：{dup}")

    if all_rule_ids:
        missing = all_rule_ids - set(ids)
        if missing:
            problems.append(f"规则未被覆盖：{sorted(missing)}")

    return problems


def check_submission_invariants(report: Report, known_ids: set[str], *,
                                reused: bool = False) -> list[str]:
    """校验提交元信息的不变量（《接口契约总表》§2 不变量 7），返回违规列表。

    ``known_ids`` = 落库索引里**本次提交之前**已存在的 inspection_id 集合。
    这两个字段是提交元信息，不参与结论语义（不得塞进 disclaimer / result_reason）。

    ``reused=True``：本次是**幂等复用**既有报告——被复用的那条报告**可能本来就带**
    ``photo_reuse_of``（那是它当初被创建时留下的历史标记，例如"跨店复用照片"）。
    因此"两字段互斥"只约束**新生成**的报告，不约束被复用的报告；
    否则第二次重复提交会把自己判成违规（实测踩过：CLI 直接抛 INSPECT_FAILED）。
    """
    problems: list[str] = []
    if report.duplicate_of:
        if report.duplicate_of != report.inspection_id:
            problems.append("duplicate_of 非空 ⇒ inspection_id 必须就是被复用的既有记录编号")
        if report.duplicate_of not in known_ids:
            problems.append(f"duplicate_of 指向不存在的记录：{report.duplicate_of}")
    if report.photo_reuse_of:
        if report.photo_reuse_of == report.inspection_id:
            problems.append("photo_reuse_of 必须指向更早的另一次记录，不能是自己")
        if report.photo_reuse_of not in known_ids:
            problems.append(f"photo_reuse_of 指向不存在的记录：{report.photo_reuse_of}")
    if report.duplicate_of and report.photo_reuse_of and not reused:
        problems.append("新生成的报告不得同时带 duplicate_of 与 photo_reuse_of（幂等与复用检测互斥）")
    return problems
