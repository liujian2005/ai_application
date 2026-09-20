# grill 决策记录 · 服装门店陈列检查助手

> 规则：每个决策**当场落档**（《02-项目开发全流程》S1 铁律 #3）。答完的问 → 「已确认」；我自己代填、还没被确认的 → 「假设（待确认）」。
> 会话形状：**一次只问一个问题**。记录时间：2026-09-20。

## D1 · 项目性质与验收场景

- **问题**：这个项目最终是谁、在什么场合验收？（A 面试/评审演示 / B 真实试点 / C 先 A 后 B）
- **答案**：**C——先演示，暂不做真实试点**。原话："c 先不需要真实试点"
- **已确认的后果**：
  1. **交付重心 = A**：演示脚本、证据链完整、边界诚实（"无法判断"与未验证项照实写）。
  2. **不投入试点级工程**：200–1000 张标注集、阈值全面标定、门店拍照组织、申诉流程运维 —— 全部**不做**（保留接口与文档，不做实施）。
  3. 架构上不堵死 B：`rules.yaml` 品牌参数、`eval/` harness、契约留痕都是为 B 预留的，将来切 B 不用重写。
- **对已交付物的影响**：README §9「未验证项」保持如实声明；`docs/output/S6-验证记录.md` 的结论不变。

## 待答队列（按优先级，一次问一个）

| # | 问题 | 状态 |
|---|---|---|
| Q2 | 真实模型链路怎么走（arkcli SSO / 云 Key / 保持 mock） | 待答 |
| Q5 | 与同级项目 `D:\实习\store-display-checker` 的关系（可否读取其判定口径与标注） | 待答 |
| Q3 | 陈列标准的归属（题目通用规则 / 品牌覆盖 / 模板+覆盖） | **已确认（D5）**：A = 行业惯例默认值 + 品牌可覆盖 |
| Q4 | 是否 `git init`（激活项目级技能 + 评审 diff 基线） | 待答 |

## 已成立的事实（搜查所得，非用户决策）

| 事实 | 证据 | 影响 |
|---|---|---|
| 本机**无**品牌陈列标准原文（无任何相关 docx/pdf/ppt） | 后台搜查 4 个根目录 | Q3 的"按品牌手册覆盖"在本机是空选项 |
| 本机**无**真人拍摄的门店照；仅有 4 张图库级摄影图 | `.research/store1–4.jpg`，md5 与 `data/media/_samples/` 一致 | 真实场景可判性结论属乐观上限 |
| 本机**负样本 = 0**（无模糊/过暗/翻拍照） | 同上 | 照片有效性阈值缺依据 → 可用**合成退化集**补（模糊/欠曝/遮挡/透视/翻拍/重复） |
| `arkcli` 已装 1.0.33，有 profile 但 SSO 令牌过期 | `arkcli resources list` 报 `refresh_token is invalid` | Q2 的选项 A 只需一次人工登录 |
| 同级存在 `D:\实习\store-display-checker\`（含判定口径.md、设计说明.md、eval/labels.csv） | 后台搜查；**尚未读取其内容** | 可能是更细粒度的评测集来源（photo/zone_id/item_id/rule_text/expected） |

## D2 · 真实模型链路

- **问题**：怎么打通真实模型调用（A arkcli SSO / B 云 Key / C 保持 mock）？
- **答案**：**B——申请云 Key 填进 `.env`**（原话："B，但是我找不到.env文件"）
- **当时的状况**：`.env` 从未创建过（只有模板 `.env.example`）；`wizard.sh` 会负责创建，但用户没跑过。
- **已采取的动作**：从 `.env.example` 生成 `D:\实习\store\.env`，并预填推荐厂商
  → `VLM_PROVIDER=openai_compat`、`VLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1`、`VLM_MODEL=qwen3-vl-flash`；`VLM_API_KEY` 留空等用户粘贴。
- **待用户完成**：把申请到的 Key 粘到 `.env` 的 `VLM_API_KEY=` 后面（**不要贴进聊天记录**）。
- **确认后我要做的**：
  1. `python -m agent.cli --photos .research/store1.jpg --camera 挂装正面 --store-id SH-0123` 验证 `provider=openai_compat`、不再出现"演示模式"；
  2. 同一批照片跑 mock vs 真实模型对比 → `docs/output/真实链路验证.md`；
  3. 把 `README.md` §9 未验证项第 1 条从"未验证"改为"已验证"，并记下模型名与日期；
  4. 若真实模型在细粒度项上表现差（预期：计数/小目标/遮挡仍是短板），把结论写进 README 而不是粉饰。
- **合规提醒**：走公有云意味着门店照片出本机。本期是 4 张图库级素材，无个人信息；**将来若换真实门店照，必须先做脱敏（人脸/工牌/车牌）并确认是否允许上云**（README §10 红线 3）。
- **备选**：若要改厂商，只改 `.env` 两行即可（`VLM_BASE_URL` / `VLM_MODEL`），代码零改动。

## D3 · 与同级项目 `store-display-checker` 的关系

- **问题**：那个项目是什么？可否读取以对齐口径？（A 同题另解，允许读取／B 无关／C 不要碰）
- **答案**：**A —— 允许读取并对照**（原话："A"）
- **读取范围**：`README.md`、`判定口径.md`、`eval/{labels.csv,score_report.md,zones.txt}`、`checker/rules.py` 的规则清单（未细读 `设计说明.md` 全文）
- **性质判定**：**同一道题的独立实现**。它自建 31 个检查项（HG-01…06 / DP-01…05 / MD-01…05 / SH-01…04 / PR-01…04 / SAF-01…05），与我独立推出的 31 条**高度重合**——两份不同来源的独立实现收敛到同一套检查项，是对"题目规则可被结构化"的一次交叉验证。

### 它最有价值的三样东西

1. **90 行三态标注**：`photo × zone_id × item_id × expected`，6 个分区（hanging/window/shoes_bags/folding/mannequin/aisle）、31 个条目，期望值分布 合规 50 / 无法判断 22 / 不合规 17。
   ⚠ **但它标注用的照片（1.png…7.png）不在磁盘上**（`zones.txt` 里照片目录是可配置项）→ 因此**不能作为我的预测评测集**，只能作为**口径参照**。
2. **实测成绩单**（`eval/score_report.md`，同题的真实基线）：
   - 三态一致率 **62.9%**（56/89）
   - 安全项漏报率 **0.0%**（最重要指标，满分）
   - 不合规精确率 **50.0%**（报 4 项、人工只认 2 项）
   - 分歧集中在：**价签类（PR-01 4/6、PR-03 4/6）**、`HG-02 衣架材质颜色`（2/3 把不合规判成合规）、`MD-04 吊牌`、`SH-05 遮挡价签`
3. **两条边界准则**（我此前没有的、可直接执行的判据）：
   - **准则一**：不合规 = 换个人看同一张照片也能独立指出来。需要反复端详才能说服自己的 → 判 `无法判断`。
   - **准则二**：看不清永远不算不合规；**遮挡只影响"能否判定"，遮挡物本身是否违规由杂物项单独判，不重复计**。
   - 附带第三条易错项：**画面里没看到某设备 ≠ 合规**（没拍到 = 无法判断，尤其消防设备）——即"合规的前提是确实看到了"。

### 我的现有实现与它的差异（待决策）

| # | 差异 | 它的做法 | 我的做法 |
|---|---|---|---|
| A | 遮挡的处理 | 遮挡 → 该规则判无法判断；遮挡物由杂物项单独判，**不重复计** | 有 T1/T2 机制，但**缺少"遮挡语义 → 必须降级"的防护**；DP-004 与 CS-006 对"商品落地"重复覆盖 |
| B | 价签类策略 | 广角照价签仅十几像素、**客观不可读 → 该类目 20/20 全部无法判断**，明令"不要为了给结论而勉强判断" | PT-001/002/003 在 `min_px_per_item` 25/40/120 下仍会尝试判定 → 有重蹈其 50% 精确率的风险 |
| C | "合规"的门槛 | 合规需**正向证据**（确实看到了） | 我的 `evidence_sufficiency ≥ 0.4` 即允许输出"合规" → 门槛偏松 |
| D | 叠装坠落类 | 拆成 DP-04 落地 / DP-05 悬出（均 high） | 我合成一条 DP-004，且与 CS-006（商品落地）重叠 |
| E | 吊牌严重度 | `MD-04` = **low** | 我的 `MD-003` = **中** |
| F | 机位模型 | 有**必需机位**概念（缺必需机位 → 整店结论"材料不全"） | 逐规则 T1，**没有整店级"材料不全"门控** |

## D4 · 与同级项目的六项口径对齐（Q6 = A：全部对齐）

- **问题**：D3 列出的六项差异（A–F）是否按同级项目的口径对齐？
- **答案**：**A —— 六项全部对齐**并已实现；同时修掉真实链路暴露的计数类误报（`真实链路验证.md` §4）。
- **新增口径约定**：`rules_version` 升到 **1.1.0**（标准语义变更，历史报告不追溯改判）。

### 六项对齐的落点

| # | 差异 | 对齐做法 | 落点文件 |
|---|---|---|---|
| A | 遮挡的处理 | VLM 命中项若 issue 出现"遮挡/被挡/挡住/看不清/无法辨认" → **不得作为 finding**，降级 `cannot_judge`（T1 补拍），reason="疑似被遮挡，无法确认，请补拍"；`DP-004` 收窄为只判"商品不得悬出层板"，"商品不得落地"由 `CS-006` 独管（同一现象不再重复计） | `agent/engine.py`（`OCCLUSION_WORDS`、`_vlm_verdict`）、`agent/rules.yaml`（DP-004 / CS-006 的 title/statement/remediation/notes） |
| B | 价签类策略 | `PT-001` 机位收窄为 `[价签近景]`、`PT-002` 收窄为 `[价签近景, 挂装近景]`（`PT-003` 原本就是 `[价签近景]`）→ 广角批次走 T1"缺少【价签近景】机位"→ 补拍，不再在广角照上勉强判定 | `agent/rules.yaml`（PT-001/002/003 的 `cameras` + `notes`：广角照价签仅十几像素、客观不可读） |
| C | "合规"的门槛 | `Settings.compliance_min_sufficiency`（默认 **0.70**，env `COMPLIANCE_MIN_SUFFICIENCY`），`engine._result_of` 据此判"证据不足 → 无法判断" | `agent/config.py`、`agent/engine.py:_result_of`、`.env.example` / `.env` |
| D | 叠装坠落类 | `DP-004` 只判悬出层板；`CS-006` 的 statement 收窄为"商品不得落地"（去掉杂物/通道占用的重复含义）；规则总数仍 **31** | `agent/rules.yaml` |
| E | 吊牌严重度 | `MD-003` severity **中 → 低**（吊牌外露是视觉项；题目"中"= 影响可售性或整洁），notes 注明依据 | `agent/rules.yaml` |
| F | 机位模型 | `meta.required_cameras`（橱窗模特/挂装正面/叠装中岛/鞋包配件/通道与消防）+ `RuleSet.required_cameras`；缺任一 → 整店结论 `无法判断`，`result_reason` 以"材料不全：缺少【…】机位照片；已完成的可判项与问题清单见下"开头，**findings 照常保留**；规则库校验：非法机位 → `RuleLibError` | `agent/rules.yaml`、`agent/rules.py`（解析+校验）、`agent/engine.py`（`missing_required_cameras`、`inspect`） |

### 同轮修掉的计数类误报（`真实链路验证.md` §4.4）

- `observation: count`（当前只有 `DP-001`）：模型只报件数，`hit` 与 issue 由引擎按 `threshold.min_items/max_items` 生成，模型原话附在 issue 末尾；该字段只允许出现在 `method=vlm_*` 的规则上（否则 `RuleLibError`）。
- 三次抖动裁剪（padding 0/60/120px）取**中位件数**；极值差 > 1 → 疑似；置信度封顶 0.6；三样本全 `None` → T1 补拍。
- 落点：`agent/rules.yaml`、`agent/rules.py`、`agent/vlm.py`（计数提示词 + `VLMResult.count` + `hit=null` 必须说明原因）、`agent/engine.py:_count_verdict`。

### 复验与测试

- 真实模型复跑 `store3.jpg`（叠装中岛，10 次调用）：`DP-001` 不再进 findings/suspects/cannot_judge（改前是中严重度、0.9 置信度的误报 finding）。
- `python -m pytest -q`：**171 passed**（原 142 + 新增 29：计数路径、遮挡降级、材料不全、合规门槛、价签机位、规则库校验）。

### 我做的解释（与规格的字面差异，需确认）

`B3` 要求"计数类置信度封顶 0.6，使边界情形落入疑似"，而验收用例又要求"件数 8 件（超上限 6 件）→ finding"——
若一律按"封顶后 0.6 < 阈值 0.70"转疑似，8 件也会被吞掉，与用例冲突。因此落地为：
**封顶 0.6 照做；"边界情形"显式定义为与阈值相距 ≤ 1 件（即 2 件与 7 件），这类不给确定结论，转疑似**；
8 件（超出 2 件）仍出 finding。若期望"7 件也出 finding"，把 `engine.py` 的 `COUNT_NEAR_BOUNDARY` 改为 0 即可。

## D5 · 结果优先级（安全优先）与色序默认值

- **触发**：`docs/output/真实链路验证.md` §9 —— 缺必需机位时，门店**已确认的 2 条 finding** 被整店结论吞成了"无法判断"；若命中的是"通道/疏散区被占用"（高），等于把一个**已确认的消防隐患**藏起来。
- **Q3（陈列标准的归属）= A —— 行业惯例默认值 + 品牌可覆盖**（原话："A"）。
  - `meta.brand_params.color_sequence` 默认 `"由浅至深"`：它是**行业惯例默认值**，不是某品牌的私有标准 → 判据不再"等品牌参数才敢判"；
  - 品牌可用 `brand_params.color_sequence` 覆盖；**显式置空**时才输出"无法判断"（`cv_checks.color_sequence` 现有行为不变，判据代码未改）；
  - 落点：`agent/rules.yaml`（`brand_params.color_sequence` 注释 + `HG-005.notes`）、`docs/prd/10-features/F02-挂装检查.md`（关键实现要求 #2、规则表 HG-005 方法列）。

### 结果优先级决策表（顺序即优先级，安全优先）

```
① 存在 高 或 中 严重度的 finding          → 不合规（无视材料完整性、无视证据充分度）
② 否则，若材料不全 或 证据充分度 < 门槛      → 无法判断
     - 若有低严重度 finding → reason 必须写明"已发现 N 项低严重度问题，详见问题清单"
     - 材料不全的文案保持"材料不全：缺少【X、Y】机位照片；已完成的可判项与问题清单见下"的既有风格
③ 否则（材料完整且充分度达标）：
     - 有 finding（此时只能是低）→ 不合规
     - 无 finding                → 合规
```

即：**"材料不全"只能阻止宣布"合规"，不能阻止宣布"不合规"** —— 已确认的坏消息不需要完整材料背书。

### 落点

| # | 改了什么 | 文件 |
|---|---|---|
| 1 | `_result_of` 按①→③ 重排优先级；低严重度 finding + 充分度不足 → 无法判断并写明"已发现 N 项低严重度问题，详见问题清单" | `agent/engine.py:_result_of`、`_low_findings_note` |
| 2 | 整店级"材料不全"门控只对**没有**高/中 finding 的批次生效（`_blocking_finding`），文案由 `_materials_reason` 组装（保留既有风格） | `agent/engine.py:inspect`、`_blocking_finding`、`_materials_reason` |
| 3 | 删除不变量"证据充分度 <0.4 ⇒ 必须 `result=无法判断`"（新优先级下"高/中 finding + 低充分度 ⇒ 不合规"是**正确行为**，会撞上它并抛 `ContractViolation`）；新增"`result == 不合规` ⇒ 至少 1 条 finding"；保留"`result == 合规` ⇒ 无 findings" | `agent/contract.py:check_invariants` |
| 4 | 契约与判定规则文字同步 | `docs/prd/00-foundation/接口契约总表.md` §2 第 5 条、`docs/prd/10-features/F08-七项输出与无法判断.md` 第 1 行、`README.md` §3、`CONTEXT.md` §3.1 |
| 5 | 色序默认值措辞（本决策 Q3=A） | `agent/rules.yaml`、`docs/prd/10-features/F02-挂装检查.md` |

### 复验

- `tests/test_engine.py` 新增 6 例：高严重度 + 缺机位 + 充分度 <0.4 → **不合规**且不抛 `ContractViolation`；中严重度 + 材料不全 → 不合规；
  只有低严重度 + 材料不全 → 无法判断且 reason 含"低严重度"；无 finding + 材料完整 + 充分度达标 → 合规；无 finding + 充分度不足 → 无法判断；"不合规但 findings 为空" → `check_invariants` 报违规。
- `python -m pytest -q`：**177 passed**（171 + 新增 6，无回归）；`python -m agent.rules --check` 通过。
- mock 冒烟（`--store-id SAFE-CHECK`，2 张照片、2 条**低**严重度 finding、缺 3 个必需机位）→ 结论 `无法判断`，
  `result_reason` 含"材料不全：缺少【…】机位照片…；已发现 2 项低严重度问题，详见问题清单；…"，原文见 `真实链路验证.md` §9.1。

### 留痕

- `rules_version` 仍 **1.1.0**：本次改的是结果装配优先级，规则语义未变。
- `ENGINE_VERSION` 仍 **0.1.0**：`接口契约总表.md` 开头的约定要求"改契约需升 `engine_version`"，但本次任务规格未含该动作，未擅自升级（出入已写进 `真实链路验证.md` §9.1）。
