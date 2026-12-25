# TAERBot

**Rust shadow rollouts and a learned risk adapter for the Defect in Slay the Spire 2.** Windows x64 · Steam v0.115.0 · single player · A1–A10.

TAERBot 在本地无界面对局里自动选路、战斗和构筑。它用 [SpireNet v2.1](https://github.com/YuuLuo/spirenet/releases/tag/v2.1) 的故障机器人模型给合法动作打分。当两个动作分数接近时，Rust 模拟器从公开信息推演接下来的几步，再由本项目训练的双层 Transformer 判断是否改选。

完整对局由玩家已安装的正版游戏执行。项目不提供卡牌数据库、游戏程序集或素材。它不会操控 Steam 客户端、安装游戏内 Mod、写入个人游戏进度或解锁成就。

## 实测记录

推荐使用 `hybrid --guard`。在 100 个新的 A10 种子上，TAERBot 赢了 **89 局**，同种子 SpireNet 赢了 **86 局**。TAERBot 挽回 5 局，另有 2 局从胜变负。双侧配对检验 p = 0.453，当前结果不足以证明稳定领先。

| 测试 | SpireNet | TAERBot | 配对记录 |
|---|---:|---:|---|
| 第二版 · A10 独立复测 | 86/100 | **89/100** | [逐局结果](results/guard-confirm.json) |
| 第二版 · A1–A10，每阶 6 局 | 60/60 | **60/60** | [逐局结果](results/guard-ladder.json) |
| 第二版 · A10 开发集 | 56/64 | 57/64 | [逐局结果](results/guard-dev.json) |
| 第一版 · A1–A10，每阶 6 局 | 60/60 | 59/60 | [逐局结果](results/ascensions.json) |
| 第一版 · A10 独立测试 | 93/100 | 88/100 | [逐局结果](results/ascension10.json) |

第一版在 A10 独立测试中改选了 341 次，少赢 5 局。第二版保留相同的网络权重，只有在本回合预计会掉血、且替代动作不会增加即时预计掉血时才允许改选。它在另一组 A10 独立测试的 88,095 次决策中改选了 123 次。

跨进阶两次测试均使用相同的 6 个种子，60/60 表示每一阶都已跑通。两组 A10 独立测试使用不同种子，不能直接用 89% 和 88% 判断改版收益。详见[实验方法](docs/method.md)。

## 本机运行

只想复核公开数据时，在仓库根目录执行 `python tools/audit_results.py`。脚本只依赖 Python 标准库，可检查模型校验值、跨面板种子重叠和逐局胜负统计。它无法验证对局是否按记录实际发生。若要重新跑游戏，请按下面的步骤安装。

需要 Windows 10/11 x64、PowerShell 7、Git、Rust stable MSVC、Visual Studio 2022 的 C++ 构建工具、.NET 9 SDK、uv、Python 3.11 和支持 CUDA 12.8 的 NVIDIA 显卡。编译 Rust 核心和运行 Rust 单测无需游戏或 Python。完整评测在 RTX 5080 Laptop 16 GB 上测试。

```powershell
git clone https://github.com/Hidden61ade/TAERBot.git
Set-Location TAERBot
uv python install 3.11
.\setup.ps1 -Game 'C:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2'
.\taer.ps1 test
.\taer.ps1 play hybrid smoke --guard --seeds 1 --envs 4 --name first
```

最后一条命令从 A1 到 A10 各跑一局。只跑 A10 可加 `--levels 10`。同一个实验名只能创建一次，重跑时更换 `--name`。每局结束打印种子、进阶、胜负、楼层和决策数。若显存不足先降低 `--envs`，也可用 `--no-graphs` 或 `--cpu` 排查。

安装程序会下载约 3 GB 的 Python 依赖及预训练参数，构建独立的 SpireHost，校验本地游戏版本并迁移词表。默认私有缓存为 `$HOME\.taerbot`。可在安装前设置环境变量 `TAER_HOME` 指定仓库外的绝对路径。运行结果位于该目录的 `runs/<实验名>/`。不同版本的游戏需单独适配，校验失败时程序会停止。

## 重新训练与比较

下面的命令重建本次训练的采样规模。新模型保存在私有缓存内。训练和胜率评估的种子来自不同的随机数序列。

```powershell
.\taer.ps1 play collect train --levels 1,5,8,10 --envs 12 --seeds 9 --name train1
.\taer.ps1 play collect train --levels 10 --envs 16 --seeds 80 --offset 9 --name hard80
.\taer.ps1 fit train1 hard80 --out candidate.pt
.\taer.ps1 export --model candidate.pt --folder train1 --out models/candidate.taer
.\taer.ps1 play base dev --levels 10 --envs 16 --seeds 64 --name original
.\taer.ps1 play hybrid dev --guard --levels 10 --envs 16 --seeds 64 --name candidate --model candidate.pt
.\taer.ps1 report original candidate --json results/dev.json
```

`base` 使用冻结主网络，`hybrid` 加入风险模型，`collect` 只用于训练。可对 `hybrid` 使用 `--guard`，将介入限制在预计会掉血、且新动作不增加当下预计掉血的局面。公开的种子可用于复查实验。新一轮调参结束后，请用未用过的 `--offset` 区间重新评测。

## 仓库内容

- [src/shadow.rs](src/shadow.rs) 实现有能量和手牌约束的有限深度搜索。
- [src/policy.rs](src/policy.rs) 用纯 Rust 执行风险网络前向推理。
- [tools/play.py](tools/play.py) 驱动多进程对局并采集训练数据。
- [tools/fit.py](tools/fit.py) 在 CUDA 上训练动作差值和风险预测头。
- [models/risk-v1.taer](models/risk-v1.taer) 包含本地训练的 49,010 个参数，需与冻结主网络配合。
- [tools/report.py](tools/report.py) 按种子、角色和进阶核查成对结果，报告胜率差和配对检验。

## 许可与致谢

本仓库的原创代码和风险模型采用 [MIT](LICENSE) 许可。完整运行依赖 [YuuLuo/spirenet](https://github.com/YuuLuo/spirenet) 的无界面宿主、分词器、评测框架和预训练主网络，相关依赖按[上游许可](https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/LICENSE)单独获取。Slay the Spire 2 及游戏内容归 Mega Crit 所有。TAERBot 是独立研究项目，与 Mega Crit 无隶属关系。
