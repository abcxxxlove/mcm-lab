# MCM Lab

用于管理数学建模日常训练、正式比赛代码和实验记录。

## 目录

```text
mcm-lab/
├── common/          # 可复用的公共代码
├── experiments/     # 日常训练：每次实验单独一个文件夹
├── competitions/    # 正式比赛：每场比赛单独一个文件夹
├── tools/            # 创建实验和比赛目录的小工具
├── README.md
├── requirements.txt
└── .gitignore
```

## 创建实验

普通训练：

```bash
python tools/new_experiment.py baseline
```

会在 `experiments/` 下创建一个编号文件夹。

正式比赛中的实验：

```bash
python tools/new_experiment.py model_A --competition 2027_MCM
```

会在对应比赛的 `experiments/` 下创建独立实验文件夹。

## 创建正式比赛

```bash
python tools/new_competition.py 2027_MCM
```

每场比赛包含 `code/`、`experiments/`、`results/` 和 `paper/`。

## 日常 Git 操作

首次下载：

```bash
git clone https://github.com/abcxxxlove/mcm-lab.git
cd mcm-lab
```

开始工作前先同步：

```bash
git pull
```

完成修改后提交：

```bash
git add .
git commit -m "说明本次修改"
git push
```

## 文件管理规则

1. 每次训练新建实验文件夹，不覆盖旧实验。
2. 正式比赛放在 `competitions/`，不要与日常训练混在一起。
3. 公共函数放在 `common/`，不要在多个实验中重复复制。
4. 上传代码、配置、CSV 指标和必要文档。
5. 原始数据集、模型权重、密钥和大型训练输出不要上传 GitHub；通过本地路径或云盘管理。

## 协作者

仓库公开，任何人都能查看和 Fork。需要直接推送代码的队友，仍需由仓库所有者在 **Settings → Collaborators** 中邀请，并由队友接受邀请。
