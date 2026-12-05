# P12 网球反转预测能力改进

基于 2024 MCM C 题开展的赛后训练研究。检验在冻结的锚定反转目标下，精确路径求解、额外模型容量、扩充数据和赛内分角色更新能否实质改善未来 10 分的反转预测。

## 方法与数据

- 保持 12 分观测窗、各角色至少 4 次机会、优势阈值 ±0.20 和连续 3 窗确认。按原协议比较发生、未发生及机会不足未知三态，保留删失和告警去重。
- 通过合法比分和发球次序枚举最多 1,024 条结果路径。从相同起点分别研究历史发接能力、比分情境、指数加权残差、双尺度、直接条件风险、浅树与分角色贝叶斯更新。
- 原温网 24 场采用六折整场开发。扩充归档包括 245 场男单，165 场此前未在本项目进行逐分预测。其中 173 场进入按整届赛事先后的外层开发评价，共 12,622 个发布起点、10,069 个条件评分起点、437 个有机会匹配的唯一反转段。
- 原官方七场和预留的 2024 美网逐分档案未进入本轮。反馈实验复用已接触的外层分组，属于开发证据。分组、来源与许可见 [数据说明](sources.md)。

## 实测摘要

173 场共同评价中的条件 Log Loss 为原历史合法路径 0.325440、公共比分情境重拟合 0.325700、指数残差路径 0.325847、分角色贝叶斯更新 0.324578。分角色更新相对最强基准改善约 0.265%，整场重采样的池化差异区间为 [−0.002803, 0.001219]。

在固定阈值 0.35 下，分角色更新命中 178/437，误报 210，无法评分 45。情境模型重拟合为 184/437、误报 226、无法评分 43。低复核负担伴随较少命中。开发结果不足以支持替换原正式模型。精确路径可以作为计算工具继续使用。

- [主要结果](results.csv) 和 [全部首轮汇总](results/time_forward_development.csv)
- [反馈结果](results/exposed_feedback.csv) 和 [告警汇总](results/alert_policy_summary.csv)
- [学习曲线](figures/03_regularization_learning.png)、[同键模型对照](figures/01_risk_candidates.png) 和 [告警负担](figures/05_alert_burden.png)
- [实验过程、失败记录与后续方向](notes.md)
- [代码提交及版本记录](records/code_version.json)

## 复现

项目依赖见 [requirements.txt](code/requirements.txt)，协议见 [旧开发](code/protocol_old_dev.json)、[扩充开发](code/protocol_new_dev.json) 和 [已接触数据反馈](code/protocol_feedback.json)。Python 使用 3.14，编译器须支持 C++17。公共文件包含源程序、参数搜索范围、汇总指标与复现入口。完整运行需从项目原持有人合法取得 P11 r2 锁定档案及团队 P12 验收材料，校验值见 [输入指纹](records/input_fingerprints.json)。

以下命令在本实验目录执行，将路径替换为对应的团队本地目录。输出目录应使用尚未创建的路径。

### macOS

    python3.14 -m venv .venv
    .venv/bin/python -m pip install --only-binary=:all: -r code/requirements.txt
    .venv/bin/python code/reproduce.py --p11 "/path/to/P11_论文写作交接包_r2" --material "/path/to/P12_验收材料" --out "./runs/p12-mac" --compare

### 原生 Windows

先在 PowerShell 确认 MinGW-w64 的 c++ 在 PATH 中。

    Get-Command c++
    py -3.14 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r code\requirements.txt
    .\.venv\Scripts\python.exe code\reproduce.py --p11 "C:\MCM\P11_论文写作交接包_r2" --material "C:\MCM\P12_验收材料" --out ".\runs\p12-win" --compare

原 macOS arm64 研究交付从公开版相同字节的代码与团队归档输入重训复算，隔离运行约 200 秒。原 P10 的 4 项及 P12 的 21 项检查通过。Windows x64 依赖解析已检查，原生执行尚待验证。

## P12-R2 第二阶段整改

固定原反转口径，追加时序修复、历史参照与扩充开发对照。见 [第二轮整改验收报告](records/P12_第二轮整改验收报告.md) 和 [R2 复现指南](records/r2_reproduction.md)。
