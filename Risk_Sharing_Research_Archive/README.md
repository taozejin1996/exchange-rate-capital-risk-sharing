# 汇率风险、资金约束与融资利息分担论文

这是截至 2026-09-26 的研究归档。它保存了当时的论文稿、与第四章主要实验对应的 Python 程序、用于正文的图表及关键数值结果。请先读本文件，再修改或重新运行实验。

## 从哪里开始

- `manuscript/paper_current_highlighted.docx`：当前研究稿，保留黄色修改高光；**尚非投稿用清洁版**。
- `manuscript/paper_current_preview.pdf`：上述稿件的阅读快照。
- `code/model.py`：零售商响应、三个模型的基础计算和求解。
- `code/risk_adjusted.py`：供应商均值—方差目标和风险分担合同求解。
- `code/experiment_redesigned.py`：正文图 2、图 3、表 2 所依据的主要数值实验。
- `code/contract_comparison.py`：正文表 3 的 W 与 RS 合同差值。
- `code/plot_figure4.py`：根据 `results/data/figure4_peak_sensitivity.csv` 重绘正文图 4。
- `results/data/`：本次归档的数值快照；`results/figures/`：对应图像。

正文图 1 为决策时序图，保存在 Word 和 PDF 内。归档中的 `figure_1_conditional_decisions.png` 对应**正文图 2**，`figure_2_phi_robustness.png` 对应**正文图 3**；文件名沿用生成程序的旧命名，不代表正文编号。`Figure4_relative_sensitivity_compact.png` 对应正文图 4。

## 运行

推荐使用 Python 3.11 或更新版本。在项目根目录执行：

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python code/test_model.py
python code/experiment_redesigned.py
python code/contract_comparison.py
python code/plot_figure4.py
```

`experiment_redesigned.py` 会在 `code/results_redesigned/` 写入重新计算的图表和 CSV。它包含多个多起点与差分进化求解，运行可能较久。`test_model.py` 会在 `code/results/validation.json` 保存检查详情。归档中的 `results/data/` 是已保存的数值快照，不会被运行命令覆盖。

图 4 的九个峰值已单独整理为 CSV，其绘图脚本读取这些**汇总结果**。本归档没有把九个敏感性情景从原始参数一路重新求解成图 4；因此请勿将 `plot_figure4.py` 误认为这九组模型求解的完整复现程序。若今后修改参数或模型，应先重算九组峰值，再更新该 CSV 和图 4。

## 投稿前检查

1. 去掉 Word 中的黄色高光，重新导出清洁版 PDF，并检查公式与图表排版。
2. 核对图 2–4、表 2–3 的数值与当次运行结果一致，尤其在代码或参数发生变动后。
3. 明确说明与已发表的无资金约束论文的增量贡献；目前未在此包中重新分发那篇已发表论文。
4. 将最优分担比例随资金变化的单峰形状表述为数值发现；解析命题证明的是固定批发支出下的风险机制。
5. 记录投稿版本的日期、作者与单位。确认作者后再公开仓库或发布预印本。

建议先上传到个人 GitHub 的**私有仓库**。仓库可存代码和论文快照；日常频繁修改的 Word 文件也建议在个人云盘保留版本历史。
