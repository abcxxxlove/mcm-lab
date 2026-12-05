# P12-R2 复现指南

本轮 GitHub 代码位于独立整改分支。团队输入目录分为原阶段 P12 和本阶段 P12-R2。复现入口读取原阶段 P12 中可追溯的 baseline、expanded_development/folds.json、原 A 预测与资格输入。R2 归档用于比较重新计算的逐起点、逐分、参数及告警结果。相对输入结构见 [SHA-256 清单](r2_manifest.json) 与 [历史数据来源](source_registry.csv)。归档和派生输入请从项目持有人取得，并在执行前核对清单。

## macOS

实测使用 Python 3.14.0、Apple clang 的 c++ 命令、原 P12 环境与 scikit-learn 固定版本。从实验根目录运行。使用一个未创建且可包含中文与空格的输出目录。首次完整从源重建需要团队赛题项目根、合法开发来源、ATP 已锁原始输入和 P10 测试夹具。

    python3.14 -m venv .venv
    .venv/bin/python -m pip install --only-binary=:all: -r code/requirements.txt
    .venv/bin/python code/reproduce_r2.py --project "/team/第一轮培训" --baseline "/team/P12/baseline" --first-phase "/team/P12" --reference "/team/P12-R2" --out "/team/P12-R2 复现核对" --source "/team/P12-R2/history_sources/atp_matches_2024.csv" --p10-fixture "/team/P12/p10_regression_fixture"

省略 --source 时从团队已经锁定的本批派生输入重新训练、预测和评分。这条路径不重建原始逐分资格。参数和离散键分别比较，浮点容差为绝对 1e-10、相对 1e-9；阈值跨界、离散预测和确认提前量以语义一致为准。输出 reproduction.json 包含测试退出码、运行时间和完整比较清单。

## 原生 Windows PowerShell

设置 CPython 3.14 x64，配置 MinGW-w64 UCRT64 的 c++ 至当前 PATH。以团队允许的文件布局替换下面的根路径。执行前检查 Get-Command c++ 和 c++ --version，建议使用含中文和空格的输出路径作跨平台验证。程序用原冻结平台层编译模型 DLL，各次运行写入各自的输出目录。

    Get-Command c++
    c++ --version
    py -3.14 -m venv .venv
    & .\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r code\requirements.txt
    & .\.venv\Scripts\python.exe code\reproduce_r2.py --project "C:\MCM\第一轮培训" --baseline "C:\MCM\P12\baseline" --first-phase "C:\MCM\P12" --reference "C:\MCM\P12-R2" --out "C:\MCM\P12-R2 复现核对" --source "C:\MCM\P12-R2\history_sources\atp_matches_2024.csv" --p10-fixture "C:\MCM\P12\p10_regression_fixture"

核对日志内 4 项 P10、38 项 P12 及 52 个文件的状态。比对终端确认、共同键、支持和告警变更。遇到误差保留日志并记录版本、工具链和差异值。原生 Windows 完整重跑在本次交付时仍待实测；Windows CI 合成核验的范围见验收报告。归档中的私有路径与绝对命令行参数只存团队记录。
