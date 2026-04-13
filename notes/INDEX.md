[TOC]

## 对话1（2026-04-12）：工具入口

> **问：** 现在要启动一个新项目，从转换结果来看，所有含有公式的表格在 markdown渲染显示时全都失败了，我们现在要解决这个通用问题

**答：**

当前工具聚焦于一个明确而通用的故障模式：MinerU 在 Markdown 中嵌入 HTML 表格，而包含公式的单元格在 VS Code Markdown Preview 中无法稳定渲染。第一阶段目标不是直接重写整个论文库，而是先建立一个独立、可复用的修复器，对代表性样本验证“去 HTML 化”后的输出质量。

当前文档入口如下：

- `notes/discussion.md`：问题诊断、结构性结论、后续修复策略。
- `notes/experiment-log.md`：样本验证运行记录与结果摘要。
- `notes/planning/2026-04-12-tool-bootstrap.md`：本轮实现计划与执行摘要。
- `notes/planning/2026-04-14-repo-rename-release-positioning.md`：仓库重命名与公开发布定位调整计划。
