[TOC]

## 对话1（2026-04-12）：验证实验入口

> **问：** 试一试

**答：**

本工具的首个验证实验聚焦于代表性样本，而不是全库批量覆盖。原因很直接：当前问题并非单一渲染缺陷，还包含表格结构退化，必须先确认 repair pipeline 的输出形式是否足够稳定，再决定是否进入批量改写阶段。

首轮验证样本计划覆盖以下类型：

- 含数学表头和参数列的 CKAN/CANN 表格；
- 含主伸长或主应力公式的本构表格；
- 含 `rowspan` / `colspan` 的复杂表格；
- 大型数值表格，用于检查简单 pipe table 渲染是否稳定。

首轮验证结果如下：

- 已对 4 篇代表性论文完成 sidecar 修复输出；
- 共检测并替换 23 个 HTML 表格块；
- 其中简单表格被转换为 pipe table，复杂表格被转换为带 `c1/c2/...` 列映射的 fallback block；
- 结果文件写入 `experiments/exp01_html_table_repair_validation/results/repaired/`；
- 当前样本输出中已不再残留原始 `<table>` 标签。

当前局限也已经明确：

- 对复杂合并单元格表格，fallback 仍然是保守退化表示，不会自动恢复真正的二维排版语义；
- 个别参数列仍存在抽取阶段就已混杂在一起的文本，例如 `0.0805 -0.3287` 这类相邻参数尚未自动拆分；
- 该工具目前优先解决“可渲染”问题，还没有进入公式语义纠错阶段。

## 对话2（2026-04-12）：Markdown 表格内公式渲染对照

> **问：** 试一下

**答：**

为了区分“Markdown 表格是否能渲染公式”和“HTML 表格是否阻断公式渲染”，新增 `exp02_markdown_render_probe`。该实验生成一个单独的 `render_probe.md`，包含两类代表性样本：

- 简单三列表格：对比原始 HTML 表格和 Markdown pipe table。
- 合并表头参数表：对比原始 HTML 表格、展开后的 Markdown 表格近似形式和当前 fallback block。

该实验不修改论文库原文，只用于在当前 VS Code Markdown Preview 环境中直接观察渲染差异。若 Markdown pipe table 中的公式能够正常渲染，而 HTML table 中的公式不能正常渲染，则后续修复器应转向“保留二维表格结构的 Markdown 表格输出”，而不是继续使用列表式 fallback。

基于本次对照实验与后续渲染器迭代，当前结论已经收敛为：

- 简单公式表格应直接输出 Markdown pipe table；
- 含 `rowspan` / `colspan` 的表格不应退化成列表块，而应先展开成规则矩阵，再输出 pipe table；
- 若某一组列共享同一个上层合并表头，则应把该公共表头提升为表格上方的 `Super header` 文本，而不是在表内制造一排空白占位列；
- 这种“超表头提升 + 单层列名”的策略，已经能改善 `abdolazizi_linka_2025_ckan` 一类参数表的结构观感，同时保留公式渲染能力。
