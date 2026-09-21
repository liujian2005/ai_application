# 20-delivery · 任务清单（tickets）

> 规则：每票可独立验证；`Blocked by` 未完成不开始；完成后立刻回写 `Status`。
> 状态：`todo` / `doing` / `done` / `blocked` ｜ 最后更新：2026-09-20

## 阶段一：地基（契约与规则）

| # | 票 | Blocked by | 状态 | 完成判据（实际结果） |
|---|---|---|---|---|
| 01 | 领域上下文 CONTEXT.md + 5 份 ADR | — | done | 5 份 ADR 存在且决策明确 |
| 02 | 00-foundation 三件套（范围/契约/Schema）+ 模块接口约定 | 01 | done | 契约不变量被 142 项测试引用 |
| 03 | 10-features F01–F09 自包含 | 02 | done | 任一功能文件可单独交付实现 |
| 04 | `agent/rules.yaml` 规则库 | 02 | done | **31 条**（门控 4 + 检查项 27）；校验器抓到过 2 处自写错误（HG-004 缺参数、DP-004 方法无实现） |
| 05 | `agent/rules.py` 加载与校验，失败即拒绝启动 | 04 | done | `python -m agent.rules --check` 通过；故意写坏可被拦下 |

## 阶段二：判定内核（L1 确定性层）

| # | 票 | Blocked by | 状态 | 完成判据（实际结果） |
|---|---|---|---|---|
| 06 | `quality_gate.py` 区域级门控 + 目标级质量 + dHash | 05 | done | 4 张真实照片出 24 块状态；store4 21/24 fail；重复图距离 <5 判定 |
| 07 | `report.py` 中文标注图 + 证据裁剪图 + HTML 报告 | 06 | done | 标注图无乱码；报告含 mock 横幅与留痕字段 |
| 08 | `cv_checks.py` 几何/颜色判据 | 06 | done | 75 项测试（合成图：等距/倾斜/对齐/空挂/色序） |
| 09 | `detect.py` 机位路由 + 目标定位 | 06 | done | 机位不匹配时前置条件正确失败；定位不到返回 `[]` 不编造坐标 |

## 阶段三：语义层与引擎

| # | 票 | Blocked by | 状态 | 完成判据（实际结果） |
|---|---|---|---|---|
| 10 | `contract.py` pydantic 契约模型 | 02 | done | 契约不变量 1–6 有单测 |
| 11 | `vlm.py` mock / openai_compat 双 provider | 05 | done | 35 项测试（假 HTTP 层）；mock 结论恒带 `[演示模式]`；Key 不泄漏有专项用例 |
| 12 | `engine.py` 判定引擎（三分离 + 严重度 + 整改 + 期限） | 08,09,10,11 | done | 12 项引擎测试；一份报告可同时含 finding/suspect/cannot_judge；规则账目平账 |
| 13 | `pipeline.py` 端到端编排 + 落库 | 12 | done | CLI 跑通并落 index.jsonl；原图/证据图/标注图/H TML 报告齐全 |

## 阶段四：交付面

| # | 票 | Blocked by | 状态 | 完成判据（实际结果） |
|---|---|---|---|---|
| 14 | `cli.py` 命令行入口 | 13 | done | `--photos/--camera/--list/--show/--serve/--check-rules` 均可用 |
| 15 | `server.py` FastAPI（含静态托管与 /media） | 13 | done | 8 个接口 + 统一错误体；防目录穿越有测试 |
| 16 | 前端 `agent/web/*`（F09） | 02 | done | 真链路浏览器验收通过（见 `docs/output/S6-视觉验收-*.jpg`）；12/12 图片加载 |
| 17 | `tests/` 全量测试 | 12,15 | done | **182 passed**（截至 2026-09-20 收尾） |
| 18 | `eval/` 评测 harness + 种子标注集 | 13 | done | 一致性 3/4（5 项因演示模式无法评测）；口径修正后不再把"模型能力受限"算作错判 |
| 19 | 冒烟/演示/向导脚本 | 15 | done | `smoke.sh` **9 通过 / 0 失败**；`demo.sh` 出完整报告；`wizard.sh` 不打印 Key |
| 20 | README（含偏差与未验证项）/ .env.example / 回滚 / docs-output 留档 | 全部 | done | `README.md` §8 偏差 9 条、§9 未验证 **6 条**（原 7 条，第 1 条"真实模型链路"已于同日验证关闭）；`docs/output/` 有截图与验证记录 |
| 21 | **P0 整改闭环：复拍再判 + 前后对照**（`agent/compare.py` + CLI `--compare` + `GET /api/inspections/{b}/compare/{a}` + `F10` 口径） | 13,15,17 | done | 纯只读对照：六种规则状态 + 七类过渡（机位不同不许判"已整改"、疑似不进分母、跨门店两个率都 `null`）；完备性/版本护栏 → `metrics_reliable=false` + "⚠ 不可作为结论"；`tests/test_compare.py` **28 例**，`python -m pytest -q` = **210 passed**；真实数据（SH-0123 两次记录）跑通，产物见 F10 与交付回报 |

## 交付后遗留（明确不做，交下一阶段）

1. 接真实模型 Key 并补 `docs/output/真实链路验证.md`（含 mock vs 真实对比）。
2. 200–1000 张真实门店照标注集 → 重标定全部阈值。
3. `detect.py` 的目标定位需自训练检测模型或标注集调参。
4. 文件式落库 → 数据库（多实例/看板）。
