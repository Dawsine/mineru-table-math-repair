[TOC]

## 对话1（2026-04-12）：MinerU 表格修复工具启动

> **问：** 现在要启动一个新项目，从转换结果来看，所有含有公式的表格在 markdown渲染显示时全都失败了，我们现在要解决这个通用问题

**答：**

### 实现计划（2026-04-12）

**目标：**

建立一个独立的 `MinerU` 表格修复工具，先解决“HTML 表格中的公式在 Markdown 预览中失效”这一共性问题，并对复杂表格提供稳定退化输出，而不是继续保留原始 HTML。

**步骤：**

1. 建立新工具骨架，包括 `README.md`、`requirements.txt`、`.gitignore`、`notes/`、`src/`、`experiments/`。
2. 实现首版 repair CLI，完成 HTML 表格扫描、结构解析、文本归一化和 Markdown 输出。
3. 按“简单表格 / 复杂表格”两种路径渲染：
   - 简单表格输出 pipe table；
   - 复杂表格输出无 HTML 的可读退化块。
4. 建立验证实验，对代表性 HyperElas 样本生成 sidecar 修复结果和 JSON 摘要。
5. 若原型可跑通，则初始化工具 git 仓库并提交首轮 bootstrap 与 prototype。

**验证方法：**

- `python -m compileall src`
- 运行 `experiments/exp01_html_table_repair_validation/run.py`
- 人工检查若干代表性样本的 repaired Markdown 是否已不含 HTML `<table>` 块
- 确认复杂表格仍保持可读，不因强制 pipe table 而进一步损坏

### 执行结果摘要（2026-04-12）

- 已在 `Tools/mineru-table-math-repair` 下完成通用工具骨架。
- 已实现首版 repair CLI，支持扫描 Markdown、解析 HTML 表格、输出 sidecar 修复文件与 JSON 摘要。
- 已建立 `exp01_html_table_repair_validation`，对 4 篇代表性 HyperElas 样本完成验证。
- 验证结果为：共替换 23 个 HTML 表格块，repaired 输出中未再检测到 `<table>` 标签。
- 当前策略 1：简单表格输出 pipe table。
- 当前策略 2：复杂表格输出 `c1/c2/...` 列映射的 fallback block。
- 已确认当前系统默认 `/usr/bin/python3` 缺少依赖，因此文档与验证命令统一使用 `/opt/anaconda3/bin/python` 对应的 `python`。
