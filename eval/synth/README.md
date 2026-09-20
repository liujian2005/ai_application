# eval/synth · 合成退化集与阈值/参数依据

回答两个问题：**照片有效性门控的阈值（PH-001~003）有没有依据？哪些品牌参数一改就会翻转结论？**
在没有真实业务方、也没有真人拍摄的负样本的前提下，用**合成退化**先把"拍脑袋"变成"有据可查"。

## 三个脚本

| 脚本 | 做什么 | 产出 | 耗时 |
|---|---|---|---|
| `generate.py` | 从 `.research/store1..4.jpg`（只读）生成退化梯度样本 | `eval/synth/images/*.jpg`（96 张）+ `eval/synth/manifest.json` | 约 5 秒 |
| `calibrate.py` | 对 6 个质量阈值扫阈，算召回/误判，与当前值对照 | `docs/output/阈值标定报告.md` | 约 40 秒 |
| `sensitivity.py` | 同一批照片在保守/默认/宽松三档参数下各跑一次完整检查（mock） | `docs/output/参数敏感性分析.md` | 约 2 分钟 |

```bash
python eval/synth/generate.py      # 1) 生成退化集（幂等：重跑覆盖同名文件，manifest 字节一致）
python eval/synth/calibrate.py     # 2) 阈值标定 → 报告
python eval/synth/sensitivity.py   # 3) 参数敏感性 → 报告
```

三个脚本都**幂等、可重复运行**，报告由脚本生成（同输入得到同一组数字，只有"生成时间"会变）。
`calibrate.py` 与 `sensitivity.py` 启动时会自检口径 / 默认值，不一致直接退出：

- `calibrate.py`：缓存的 tile 指标经 `quality_gate._verdict` 重算，必须与 `analyze_photo` 的原始输出逐块一致；
- `sensitivity.py`：三档里的"默认档"必须与 `rules.yaml` 的 `brand_params`、`DEFAULT_TH` 现状一致。

## 退化维度（4 张基准 × 24 个变体 = 96 张）

| 维度 | 档位 | 标签 | 为什么这么标 |
|---|---|---|---|
| `original` | — | should_be_ok | 原图（q92 重编码副本）作为负类基准 |
| `blur` | sigma 1/2/3/4/6 | 1=borderline，≥2=should_be_unjudgeable | 高斯模糊幅度可量化 |
| `dark` | ×0.75/0.55/0.40/0.25 | ≤0.40=unjudgeable，0.55=borderline | 亮度线性缩放 |
| `bright` | ×1.3/1.7/2.2 | ≥1.7=unjudgeable | 同上 |
| `occlude` | 面积 10/25/40/60% | ≥40%=unjudgeable | 居中黑矩形 |
| `rotate` | 2°/5°/10° | **全部 should_be_ok** | 负对照：几何变换不该被误杀 |
| `rephotograph` | 强度 1/2 | unjudgeable | 缩小-放大 + 轻模糊 + 摩尔纹 + JPEG q40 |
| `duplicate` | q30 / 缩放0.9+q30 | should_be_ok（但期望被 dHash 判重） | 反作弊链路 |

**标签只由 (kind, level) 决定，不看生成后的实测指标** —— 先看指标再定标签等于拿结果反推标注，标定就没有意义了。

## 结论的适用边界（先读这一段再看报告）

1. **合成退化 ≠ 真实拍摄退化**：高斯模糊不等于真实失焦/运动模糊，屏幕翻拍是几何近似（没有镜面反射、色偏、对焦拉扯）。阈值对真实手机照片的响应必须在真实负样本集上复测。
2. **样本量小且素材同源**：每档 4 张（每张 24 块 tile），4 张基准图里 store3/store4 自身在 tile 级就不清晰。报告里的"误判率"混着大量"底图问题"，**不能当线上误报率读**，也不能支撑"误差 ±x%"这种表述。
3. **判定口径是整图级**（24 块中 ≥8 块不达标 → 整图 fail）。真实引擎是按**机位区域** gate 规则的（`engine.usable_region` 连通块），局部退化不必然阻断与之无关的规则。整图口径回答的是"这张照片要不要让门店重拍"，不是"某条规则能不能判"。
4. **mock 模式下 VLM 类判据测不到**：`sensitivity.py` 全程用 `MockVLM`（零网络请求、零成本、可复现），23/27 条规则在 mock 下直接拒答，所以 `consistency`、`min_px_per_item`、计数区间这类参数的敏感度**本套脚本给不出结论**；质量阈值对"本来能判的规则"的影响也被这次拒答掩盖（报告 §3 用"送审区域面积"补上了这个视角）。
5. **这些数字不是验收结论**：它只回答"当前阈值有没有明显错位""哪些参数必须品牌拍板"。正式投产仍需 eval/README.md 里描述的 200–1000 张真实标注集。

## 改阈值时必须两处同步

质量阈值的**权威副本在 `agent/quality_gate.DEFAULT_TH`**，`agent/rules.yaml` 的 PH-001/PH-002/PH-003 `threshold` 是给规则库读者看的镜像。

> 改任一处都要同步另一处，并跑 `python -m agent.rules --check` 与 `python -m pytest -q`。

本目录的脚本**不会**修改这两个文件：报告只给建议，是否落地由品牌方拍板。
**唯一的例外**是 PH-002 的过曝判据：2026-09-20 把它从「平均亮度」换成「高光溢出」
（`highlight_ratio` / `highlight_flat_ratio`，取值 0.10 / 0.08、warn 0.05 / 0.04），
已落地在两处 —— 因为那是判据失效（召回 2.1%/4.2%），不是阈值调优；
改造前后对照与选值规则见报告 §11，脚本每次重跑都会复算这两个值并与现状对照。

## 派生数据不入库

`eval/synth/images/`（约 28MB）是派生数据，已在 `.gitignore` 中；`manifest.json`、三个脚本与本 README 入库。
`.research/store1..4.jpg` 是第三方图库素材，同样不入库（复现方式见 `eval/README.md`「素材获取」）。
