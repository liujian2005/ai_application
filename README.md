# 服装门店陈列检查助手

上传门店照片 → 自动初筛 → 输出**是否合规 / 具体问题 / 对应检查标准 / 问题区域 / 严重程度 / 整改建议 / 无法判断**七项，每条结论都带证据图与标准溯源。

> 定位：**不是替代督导的陈列裁判，而是把海量照片变成一份"按优先级排好序、每条都带证据和依据的待办清单"**，让督导只花时间在真正需要人判断的事情上。

---

## 1. 快速开始

```bash
# 0) 依赖（本机已验证：Python 3.11 + 以下包）
python -m pip install -r requirements.txt

# 1) 环境向导（检查依赖、生成 .env）
bash scripts/wizard.sh

# 2) 命令行跑一次真实照片（无需 Key 也能跑，见 §7「演示模式」）
bash scripts/demo.sh

# 3) 起 Web 服务
python -m agent.cli --serve --port 8000     # 打开 http://127.0.0.1:8000
```

常用命令：

```bash
python -m agent.rules --check --list                     # 校验并列出 31 条规则
python -m agent.cli --photos .research/store1.jpg --camera 挂装正面 --store-id SH-0123
python -m agent.cli --list                               # 历史检查记录
python -m agent.cli --show <inspection_id>               # 查看某次报告
#   同一批照片重复提交：同门店 + 10 分钟内 → 幂等复用（不重复消耗模型调用，见 §3 F11）
#   超出窗口或换门店 → 照常新建记录，并标出"疑似复用旧图/跨店照片"交督导核实
#   幂等窗口可用 IDEMPOTENCY_WINDOW_MINUTES 调整（0 = 关闭幂等）
#   网页里直接打开某次结果（便于分享/截图）：http://127.0.0.1:8000/?inspection=<inspection_id>
python -m pytest -q                                      # 全量测试
bash scripts/smoke.sh                                    # 冒烟（起服务→检查→报告→错误体）
python eval/run_eval.py                                   # 与种子标注集对照，出分项分布
```

---

## 2. 目录结构

```
agent/                 应用代码（本目录即"一个可运行的 agent"）
  rules.yaml           ★ 规则库：31 条 = 27 条检查项 + 4 条照片有效性门控
  contract.py          输出契约（pydantic，唯一真相）
  quality_gate.py      ★ L1 区域级质量门控 + 反作弊（dHash）+ 中文标注图
  cv_checks.py         ★ L1 确定性判据：间距/垂直/前缘/倾斜/空挂/色序
  detect.py            机位路由与目标定位（VLM grounding / 启发式）
  vlm.py               语义判定客户端（mock / openai_compat 双模式）
  engine.py            ★ 判定引擎：三分离（findings / suspects / cannot_judge）
  report.py            证据裁剪图 + HTML 报告
  pipeline.py          编排与落库
  pipeline.py          ★ 编排与落库（提交幂等 + 照片复用检测）
  compare.py           ★ 整改闭环：两次检查的前后对照（只读，含整改率口径）
  server.py            HTTP 接口（FastAPI）
  cli.py               命令行入口
  web/                 单页前端（原生 HTML/CSS/JS，零构建）
eval/                  评测 harness + 种子标注集（n=4，见 eval/README.md）
tests/                 225 个测试（部分依赖本地真实素材，缺素材时自动跳过）
scripts/               wizard / demo / smoke
docs/
  raw/ prd/ adr/ output/
data/                  ⚠ 运行产物（已被 .gitignore 忽略；可随时整目录删除）
```

### 每个目录的用途

| 目录 / 文件 | 是什么 |
|---|---|---|
| `agent/` | 应用代码：规则库、质量门控、判定引擎、VLM 客户端、HTTP、前端 | **不能删**，项目本体 |
| `tests/` | 225 个测试 | 不能删（质量闸门） |
| `scripts/` | `wizard.sh` 配 Key 向导 / `demo.sh` 演示 / `smoke.sh` 冒烟 | 不能删 |
| `eval/` | 评测 harness + 种子标注集 + 合成退化集脚本 | 不能删；其中 `eval/synth/images/`（28MB）**可删**，`python eval/synth/generate.py` 一条命令再生 |
| `docs/` | `prd`（规格）`adr`（决策）`raw`（输入）`output`（验证与决策留档） | 不能删——**评审看的就是这里**；`output/archive/` 是 v1.0 时期的历史截图 |
| `.agents/skills/` | 35 个项目级技能 + `skills-lock.json` | 可删（用户级 `~/.agents/skills/` 有同一份），但删了就不能随仓库复现 |
| `data/` | 运行产物：检查记录 / HTML 报告 / 证据图 / 索引 | **可随时 `rm -rf data`**，代码与规则不受影响（会自动重建） |
| `.research/` | 4 张真实素材 + 探针脚本 + 3 份报告 JSON | **照片必需**（`demo.sh` 依赖）；但它是第三方图库素材，不随仓库分发，换机器要按 `eval/README.md` 重下 |
| 根目录文档 | `README.md`（总览）、`CONTEXT.md`（领域词典与红线） | 不能删，是入口 |
| `.env` | 模型凭据（已在 `.gitignore`） | 删了会回到 mock 演示模式（页面出现"演示模式"横幅） |


---

## 3. 七项输出的落点

> 需求基线《项目要求.md》为内部资料，不随仓库分发；规则条目已完整落到 `agent/rules.yaml`（`source` 字段保留原文溯源标记）。

| 需求项 | 实现位置 | 说明 |
|---|---|---|
| 1 是否合规 | `Report.result` + `result_reason` | **顺序即优先级（安全优先）**：有 **高/中** 严重度 finding → **不合规**（无视材料完整性与证据充分度——已确认的坏消息不需要完整材料背书）；否则 材料不全 或 证据充分度 < **70%**（`COMPLIANCE_MIN_SUFFICIENCY`）→ **无法判断**（合规必须建立在"确实看到了"之上；有低严重度 findings 时写明"已发现 N 项低严重度问题"）；材料完整且充分度达标 → 有 finding 判不合规、无 finding 判合规 |
| 2 具体问题 | `findings[].issue` | 带量化差异，如"残余比 0.159 > 阈值 0.06" |
| 3 对应检查标准 | `findings[].standard` + `source` + `rule_id` | 逐条溯源到需求基线《项目要求.md》的规则条目（`source` 字段） |
| 4 问题所在区域 | `region` + `camera` + `bbox` + 证据图 | 区域 = 机位 + 图内位置（如"叠装中岛 · 下中右"） |
| 5 严重程度 | `findings[].severity` | **由规则库决定**，模型无权修改；高/中/低三级 |
| 6 整改建议 | `remediation` + `suggested_deadline` | 规则模板 + 现场参数；期限按严重度（高 1 天/中 3 天/低 7 天） |
| 7 无法判断 | `cannot_judge[]`（T1/T2）+ `suspects[]`（T3） | 必带原因与动作（补拍 / 人工），**不计入门店扣分** |

**交付后扩展（F10）· 整改闭环——复拍再判**：同一门店的两次检查按 `rule_id` 逐条对照，产出
**已整改 / 未整改（含逾期天数）/ 补拍后新可判 / 新增问题 / 仍判不了 / 疑似（不计入）/ 不可比** 的前后对照，
并算出**整改率**与**补拍后新可判率**（分子分母逐字写清：`docs/prd/10-features/F10-整改闭环与复拍核验.md`）：

```bash
python -m agent.cli --compare <前一次 inspection_id> [--after <复拍 inspection_id>] [--out 对照.md]
# 接口（P1 前端用）：GET /api/inspections/{before_id}/compare/{after_id}
# 网页入口：?inspection=<编号>&role=supervisor（督导端，含整改对照面板与疑似复核提示）
#          ?inspection=<编号>&role=store      （门店端，同一份报告只回答"我要做什么"）
# 注意：role 只是【视图参数】，不是权限控制——本期无账号体系，拿到链接的人都能切视角；权限属 P2
```

**双视角（P1）**：`?role=store` 隐藏置信度 / 判定方式 / 标准溯源与整个「疑似」区块（督导确认前不算门店问题），
只留结论、证据充分度、要改的问题与「请补拍 / 需人工」清单；`?role=supervisor` 增加疑似复核提示（处置入口是
**P2 占位，不写回任何数据**）与整改对照面板；不带 `role` 时页面与本文件描述的原行为一致，两个参数都可与
`?inspection=` / `?demo=1` 组合（督导把门店版链接直接发给店长）。见 `docs/prd/10-features/F09-Web上传与结果呈现.md` 视图 C。

纯只读分析：不重新判图、不引入工单状态；**机位不同不许宣布"已整改"**，跨门店两个率都不硬算
（`closure_metrics.metrics_reliable` 会标出这两个率能否当结论用）。

**"无法判断"的三种触发**（ADR-0004）：

- **T1 照片质量不达标 / 缺机位** → 给补拍指引（区域级判定，不是整图一刀切）
- **T2 照片判不了**（层板松脱、模特稳固、CM 级间距绝对值）→ 直接列人工项
- **T3 置信度不足** → 进 `suspects`，交督导确认，不参与计分

另有**整店级"材料不全"门控**（`meta.required_cameras`：橱窗模特 / 挂装正面 / 叠装中岛 / 鞋包配件 / 通道与消防）：
缺任一必需机位 → 整店结论降级为 `无法判断`，`result_reason` 以"材料不全：缺少【…】机位照片"开头，
但**已判出的 findings 照常保留并展示**（不缺人已发现的问题）。门控只对**没有 高/中 严重度 finding** 的批次生效——
**"材料不全"只能阻止宣布"合规"，不能阻止宣布"不合规"**（已确认的消防/疏散类隐患，其证据来自它自己的机位，
不该被别的机位缺失抵消；见 `docs/output/真实链路验证.md` §9）。

---

## 4. 判定架构

```
照片 → 机位路由 → 区域级质量门控(取"可用区域"的最大连通块)
     → 前置条件（机位/质量/像素）不满足 ⇒ T1 补拍
     → CV 硬判据（几何/颜色/计数） 或 VLM 语义（分区域裁剪后单独提问）
     → 置信度阈值 ⇒ T3 疑似
     → 规则引擎（严重度查表 + 整改模板 + 期限）→ 契约化报告 + 证据图
```

依据（见 `docs/adr/0002`）：多模态模型在**计数、空间关系、均匀性、小目标、小字 OCR** 上是系统性短板
（BLINK 基准人类 95.70% vs GPT-4V 51.26%；MMVP 50.0），而模糊/倾斜/颜色这类问题传统 CV 又更稳更便宜。
因此：**能"算"的交给 CV，能"懂"的交给模型，把不定的明确交回给人**。

---

## 5. 改标准只改 YAML（品牌可配置）

```yaml
meta:
  brand_params:
    stack_max_items: 6          # 每堆叠装上限
    empty_hang_ratio_max: 0.30  # 空挂比例上限
    color_sequence: "由浅至深"   # 品牌色阶方向
    tilt_deg_max: 2.0           # 层板倾斜角上限
```
- 每条规则的 `severity` 写在 YAML 里；`configurable: true` 的规则会读 `brand_params`（引擎里有显式映射表）。
- 标准变更 → 升 `meta.rules_version`；报告记录当时的版本，**历史结论不追溯改判**。
- 规则库非法（id 重复、高危项没标人工确认、引用了不存在的参数…）→ **服务拒绝启动**，不允许带病判定：
  ```bash
  python -m agent.rules --check     # 实现过程中它确实抓到过我自己写错的一条规则
  ```

---

## 6. 验收结果

| 闸门 | 命令 | 结果 |
|---|---|---|
| 编译 | `python -m compileall agent eval tests` | 通过 |
| 测试 | `python -m pytest -q` | **210 passed** |
| 规则库 | `python -m agent.rules --check` | 31 条 = 门控 4 + 检查项 27（6 类齐全） |
| 冒烟 | `bash scripts/smoke.sh` | **9 通过 / 0 失败**（health/rules/inspect/证据图/HTML 报告/错误体/404/防穿越） |
| 真实素材 | `bash scripts/demo.sh` | 4 张真实店铺照片跑通：2 条 CV 问题 + 23 条无法判断 + 证据图落盘 |
| 评测 | `python eval/run_eval.py` | 与种子标注 **3/4 一致**（5 项因演示模式无法评测） |
| 视觉验收 | 浏览器真链路 | 见 `docs/output/S6-视觉验收-*.jpg` |

发现并修掉的三个真实问题（都记在文档里）：

1. **质量门控用"区域内最差的一块"否掉整张照片** → 25 项检查全被阻断。改为"可用区域的最大连通块"（目标级评估）。
2. **倾斜判据看最大偏角** → 斜撑、道具、边缘线都算"货架倾斜"。改为要求 ≥3 条长直线且**中位偏角**超阈值。
3. **前端"原图定位"404**：后端从未落盘原图。已修（并写进接口契约 §3）。

---

## 7. 演示模式（mock）与真实模型

本机**没有配置任何模型 API Key**，因此默认 `VLM_PROVIDER=mock`：

- **能真跑的部分**：照片质量门控、反作弊去重、几何/颜色判据（间距、垂直、前缘、倾斜、空挂）、
  规则引擎、三分离、证据图、HTML 报告、接口与前端 —— 这些是**确定性 L1 层，不依赖大模型**。
- **是占位的部分**：所有 `vlm_*` 检查项。占位模型只会对"垃圾/杂物"类做强信号判断，
  其余一律返回"无法判断"并标注 `[演示模式]`。
- 页面顶部与 HTML 报告顶部**常驻黄色横幅**"演示模式：未接入视觉模型，结论为占位"；
  报告 `provider=mock` 且 `cannot_judge` 的原因里写明"演示模式占位模型不具备该检查项的判定能力"。

接真实模型（三条命令，不用改代码）：

```bash
bash scripts/wizard.sh          # 看各家的 base_url / model 该填什么
# 编辑 .env：
#   VLM_PROVIDER=openai_compat
#   VLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
#   VLM_MODEL=qwen3-vl-flash
#   VLM_API_KEY=你自己申请到的 Key（不要贴到聊天/工单/截图里）
python -m agent.cli --photos .research/store1.jpg --camera 挂装正面 --store-id SH-0123
# 输出里没有"演示模式"字样、provider=openai_compat ⇒ 真实链路已打通
```

---

## 8. 与 PRD / 流程的实现偏差

| # | 偏差 | 原因 | 影响 |
|---|---|---|---|
| 1 | 文档按闸门裁剪，未做 47 张票据的完整仪式 | 单机单人交付，票据用于自我追踪 | 无 |
| 2 | S6 用 `compileall` 代替 `tsc`；未做 git 仓库与 merge-base 代码评审 | Python 项目；未获授权执行 git 提交操作 | 无自动化代码评审基线 |
| 3 | **无 Key 时降级为 mock**（ADR-0005 双模式保留） | 当时本机无模型凭据；**2026-09-20 已由用户提供 Key 并验证通过**（见 §9 第 1 条） | 已验证并留档 `docs/output/真实链路验证.md` |
| 4 | 证据充分度的分母**排除**"人工项"与"演示模式能力受限项" | 这两类不是"照片证据不足"，混入会系统性低估 | 口径写进 `result_reason`，报告可审计 |
| 5 | CS-004/CS-005 拆成"倾斜"与"松脱"两条规则 | 一条规则同时出现在 findings 与 cannot_judge 会违反契约不变量 | 规则数 27（原设计 26） |
| 6 | DP-004（悬出层板）改用 `vlm_semantic` | 没有可靠的悬出几何判据实现，不硬凑 | 演示模式下该规则无法判定 |
| 7 | 倾斜判据改为中位角、且要求 ≥3 条长直线 | 抗"单条杂线误报"（实测发现） | 阈值 `tilt_deg_max=2.0` **未在标注集标定**，仍是待调参数 |
| 8 | 前端静态资源挂在 `/`（同源），未用 `/web` 前缀 | 让页面相对引用（style.css/app.js）直接可用 | 无 |
| 9 | 原图落盘到媒体目录（契约新增 §3） | 前端"原图定位红框"需要原图 | 存储约翻倍（可接受） |

---

## 9. 未验证项（照实写，不要当成已完成）

1. **真实门店打卡照未验证**：素材是 4 张公开的摄影级店铺照，光照与构图优于门店手机随手拍 → §4 的可判性结论是**乐观上限**；模糊/过暗/翻拍/重复上传的负样本集尚未建立。
2. **准确率未标定**：种子集 n=4，只能证明 harness 能跑与做回归基线；阈值（模糊、亮度、间距 CV、倾斜角、对齐残差）来自经验值，**必须用 200–1000 张标注集重新标定**（标注规范见 `eval/README.md`）。
3. **目标定位未训练**：`detect.py` 用启发式 + VLM grounding，没有自训练检测模型；密集/重叠场景精度受限，定位不到时返回 `[]` 并转补拍/疑似（不编造坐标）。
4. **多实例并发未验证**：文件式落库（`index.jsonl` 追加），适合单实例演示；多实例需迁移数据库。
5. **真机未测**：移动端仅 Chrome 设备模拟（390×844），未在 iOS/Android 真机验证。
6. **已知漏报**：种子评测里 store2 的"间距不均"（人工可见左密右疏）未被我方判据命中 → 间距判据需重标定。

---

## 10. 合规与治理红线（写进产品，不只是写进文档）

1. **AI 结论不得直接作为扣罚依据**：高严重度项一律 `requires_human=true`，文案统一为"疑似…请人工核实"。
2. **申诉与留痕**：报告记录 `rules_version / engine_version / provider / submitted_at`；标准变更不追溯改判。
3. **照片治理**：拍摄范围限定陈列区（不含试衣间等私密区域）；照片仅落本机 `data/`；`.env` 与 `data/` 已在 `.gitignore`。
4. **免责声明**：每份报告与页面页脚都带"不直接作为奖惩依据；高严重度项须人工确认"。

