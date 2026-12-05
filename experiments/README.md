# 日常训练实验

每次训练建立一个新文件夹，不覆盖旧实验。

推荐命名：编号_简短名称，例如 `001_baseline`、`002_model_a`。

创建命令：

```bash
python tools/new_experiment.py baseline
```

每个实验默认包含：

- `README.md`：目标、方法、数据、结论
- `config.yaml`：本次实验配置
- `results.csv`：指标记录
- `notes.md`：过程记录

不要把数据集、模型权重和大型日志放进 Git。
