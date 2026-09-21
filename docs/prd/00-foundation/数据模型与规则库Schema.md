# 00-foundation · 数据模型与规则库 Schema

## 1. 落库（本机文件式，无 DB）

```
data/
  index.jsonl                      每行一条检查摘要（追加写，永不改历史行）
  inspections/<inspection_id>.json 完整检查报告（契约 JSON 原文）
  media/<inspection_id>/           证据图与标注图
      p1_quality.jpg               区域质量标注图（中文标签）
      f1_crop.jpg                  第 1 条 finding 的证据裁剪（带红框）
  reports/<inspection_id>.html     HTML 报告
```

`index.jsonl` 每行的字段（**追加写，永不改历史行**）：

| 字段 | 说明 |
|---|---|
| `inspection_id` / `store_id` / `store_name` / `submitted_at` / `result` / `provider` / `rules_version` / `evidence_sufficiency` / `summary` | 首版即有：列表展示与整改对照用 |
| `batch_hash` | **F11 追加**：对 `sorted((camera, photo_sha256))` 做 sha256 —— 顺序无关、机位进键（见 `10-features/F11-提交幂等与照片复用检测.md`） |
| `photo_hashes` | **F11 追加**：各张照片**原始字节**的 sha256 列表（按上传顺序） |

**向后兼容**：首版写的行（真实 `data/index.jsonl` 里就存在）没有 `batch_hash` / `photo_hashes` 两个键，
读取侧一律 `row.get(...)` —— 跳过、不报错、不参与幂等与复用判定；空行与 JSON 坏行同样跳过。

**为什么不用数据库**：本期单机、无并发、无多租户，文件式足够且便于评审直接查看产物；
**代价**：无法支持多实例并发写入与复杂查询；若后续要接入看板，需迁移到 PostgreSQL（迁移点：`index.jsonl` 与 `inspections/*.json` 可直接导入）。

## 2. 规则库 Schema（`agent/rules.yaml`）

```yaml
meta:
  rules_version: "1.0.0"      # 语义化版本；标准变更必须升版本
  updated: "2026-09-19"
  required_cameras:           # 必需机位：缺任一 → 整店结论“无法判断（材料不全）”，findings 照常保留；有 高/中 严重度 finding 时仍判“不合规”（安全优先，真实链路验证.md §9）
    - 橱窗模特
    - 挂装正面
    - 叠装中岛
    - 鞋包配件
    - 通道与消防
  brand_params:               # 品牌可覆盖参数（configurable: true 的规则会读这里）
    stack_max_items: 6
    stack_min_items: 3
    hanger_gap_cm: [3, 5]     # 仅用于提示文案，照片无标尺时不做绝对值判定
    empty_hang_ratio_max: 0.30
    color_sequence: "由浅至深"  # 品牌色阶方向

rules:
  - id: DP-001
    category: 叠装                  # 照片有效性|挂装|叠装|模特|鞋包配件|价签|清洁与安全
    title: 每堆叠装 3–6 件
    statement: 同一堆叠装数量应在 3–6 件之间，最多不超过 6 件
    source: 项目要求.md#陈列检查规则·叠装
    severity: 中                    # 高|中|低（模型无权修改）
    method: vlm_local               # quality_gate|cv_geometry|cv_color|cv_count|vlm_local|vlm_semantic|human
    cameras: [叠装中岛, 全景]        # 该规则可在哪些机位照片上判定
    applicable:
      min_quality: ok               # 局部区域质量门限：ok|warn|fail
      min_px_per_item: 80           # 每个目标所需最小像素
      brand_params: [stack_min_items, stack_max_items]
    threshold:
      max_items: 6
      min_items: 3
    observation: count              # 可选：count = 模型只报件数，hit/issue 由引擎按 threshold 计算
    on_low_confidence: suspect      # suspect|human|cannot_judge
    requires_human: false           # 高危项强制 true
    remediation: "将该堆减少或补齐至 3–6 件，保持前沿对齐、堆放平稳"
    configurable: true
    notes: "深色/相互叠压/带包装的堆无法稳定计数 → 置信度不足时判为疑似"
```

**字段约束**
- `id` 唯一，格式 `类别前缀-三位序号`（PH/HG/DP/MD/SH/PT/CS）。
- `method: human` ⇒ 该规则永远进 `cannot_judge`（T2），不做模型调用。
- `severity: 高` ⇒ `requires_human` 必须为 `true`（规则库校验器强制）。
- `cameras` 为空 ⇒ 任意机位可用；非空 ⇒ 只有声明的机位照片参与该规则。
- `threshold` 中的键必须能在 `meta.brand_params` 找到同名项或被显式允许（校验器检查命名一致性）。
- `observation`（可选，当前仅 `count`）⇒ 模型只报观察量，`hit` 与 issue 文案由引擎按 `threshold` 计算；
  **只允许出现在 `method: vlm_*` 的规则上**，否则 `RuleLibError`（合规判断不能交给模型）。
- `meta.required_cameras` ⇒ 必需机位清单，取值必须是契约 `Camera` 的合法机位（校验器强制）；
  本批次缺任一必需机位 → 整店结论 `无法判断`，`result_reason` 以"材料不全：缺少【…】机位照片"开头；
  **例外（安全优先）**：已确认的 高/中 严重度 finding 仍判"不合规"，材料不全不得把它们降级（`真实链路验证.md` §9）。
- **质量门控阈值（PH-001~003）是 `agent/quality_gate.DEFAULT_TH` 的镜像**，两处必须同步改；
  其中 PH-002 的**过曝主判据**是 `quality_gate` 按 tile 算的两个高光溢出指标
  （`highlight_ratio` = L≥245 像素占比、`highlight_flat_ratio` = L≥225 且 3×3 邻域局部标准差<6 的像素占比），
  `bright_fail` / `over_ratio_fail` 保留为辅助判据（不删）。取值依据与前后对照见
  `docs/output/阈值标定报告.md` §过曝判据改造。
- 质量门控的 tile 指标（契约 `Tile`）：`blur` / `mean_lum` / `contrast` / `under_ratio` / `over_ratio` /
  `highlight_ratio` / `highlight_flat_ratio`；后两个为**可选字段**（默认 0.0），
  旧报告缺字段时按 0.0 解析（向后兼容）。

## 3. 规则库校验（加载即失败，不静默）

`agent/rules.py` 在启动时执行，任何一条失败 → 抛 `RULE_LIB_INVALID`，服务拒绝启动（避免带病判定）：

1. `id` 唯一、格式合法；`category` 在枚举内；`method` 在枚举内。
2. `severity: 高` 的规则 `requires_human` 必须为 `true`。
3. `method: human` 的规则不得同时声明 `vlm_*`/`cv_*` 所需的 `min_quality`。
4. `configurable: true` 的规则必须在 `meta.brand_params` 里有对应键。
5. 每条规则的 `statement` 非空且 `source` 可溯源到《项目要求.md》的条目。
6. 规则总数 ≥ 20（对应"检查项覆盖六大类别"的产品承诺），且六大类别每类至少 1 条。
7. `observation` 只允许出现在 `method: vlm_*` 的规则上，取值必须在允许集合内。
8. `meta.required_cameras` 的每个机位必须是契约 `Camera` 的合法取值。

## 4. 版本与留痕

- 每条检查报告记录 `rules_version` / `engine_version` / `provider` / `submitted_at`。
- 标准变更 → 升 `rules_version`，**历史报告不重算**（申诉时按当时的规则版本解释）。
- 模型更换 → 升 `engine_version`，并用 `eval/` 的固定标注集做回归对比。
