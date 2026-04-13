[TOC]

## 对话1（2026-04-14）：仓库重命名与发布定位调整

> **问：** 仓库改名为 `mineru-postprocess`，并明确仓库内第一个发布的功能是对 MinerU 转换之后表格中公式的渲染失败做后处理修复。

**答：**

### 实现计划（2026-04-14）

**目标：**

将当前公开仓库从“单一表格公式修复器”调整为“MinerU 后处理工具箱”的仓库定位，同时保留现有首个功能实现，并使 GitHub 仓库名、本地目录名、README 与发布说明保持一致。

**步骤：**

1. 将 GitHub 仓库从 `mineru-table-math-repair` 重命名为 `mineru-postprocess`，并校验默认分支与远端地址。
2. 将本地目录从 `Tools/mineru-table-math-repair` 重命名为 `Tools/mineru-postprocess`，保证本地仓库仍正常跟踪远端。
3. 更新 `README.md`，明确仓库定位为 MinerU 后处理工具箱，并声明首个发布功能是修复 MinerU 转换后表格中公式的渲染失败。
4. 修正仓库内对旧仓库名的必要引用，避免公开页面出现明显不一致。
5. 提交并推送本轮改动。

**验证方法：**

- `gh repo view Dawsine/mineru-postprocess --json name,url,description,visibility,defaultBranchRef`
- `git remote -v`
- `git status --short --branch`
- 人工检查 `README.md` 与规划笔记中的仓库定位是否一致

### 执行结果摘要（2026-04-14）

- GitHub 公开仓库已从 `Dawsine/mineru-table-math-repair` 重命名为 `Dawsine/mineru-postprocess`。
- 仓库描述已更新为“MinerU 输出后处理工具，首个发布功能是修复转换后 Markdown 中表格公式的渲染失败”。
- 本地目录已从 `Tools/mineru-table-math-repair` 重命名为 `Tools/mineru-postprocess`。
- `origin` 已正确指向 `https://github.com/Dawsine/mineru-postprocess.git`。
- `README.md` 已改写为工具箱定位，并保留当前首个功能模块 `mineru_table_math_repair` 的使用说明。
- 已修正仓库内必要的旧名称引用，包括规划索引、历史规划笔记、`package-lock.json` 与实验摘要中的输出路径。
