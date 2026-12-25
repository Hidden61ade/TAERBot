# 实验设计与复现

## 模型的分工

主网络使用 [SpireNet v2.1 的 Defect S48](https://github.com/YuuLuo/spirenet/releases/tag/v2.1)。获取源码时锁定 [192d5c6](https://github.com/YuuLuo/spirenet/tree/192d5c650e8156481db515c67fc5fa182e6c7a13)。上游发布的评测基于 v0.114.0，本项目在 v0.115.0 上重新测试两种策略。比较只使用同一台机器实测的数据。

安装时，`tools/adapt.py` 在独立的上游源码副本里更新游戏版本、英文表校验值、单人战绩接口、即时伤害预览时机和旋律相关的兼容接口。使用新版游戏生成的词表追加了三个条目。迁移前后，主网络 187 个 EMA 张量逐一完全相等。主网络、宿主、合法动作掩码、删牌规则和贪心选择对两组都相同。

- 游戏构建为 `v0.115.0`，提交为 `5b7e59a8`，只使用本地副本。
- 冻结主网络的 SHA-256 为 `2d01ed05a3e529097b34e0dc906e9ce9b97beb3f5f1f783fbfcf468b24be774f`。
- 词表和本地生成的内容目录的标识分别为 `0xD47C2735` 和 `0x19EDFBF9`。
- 风险模型的 SHA-256 为 `000e257f49148b13dfa682807272f03fa23aae7ce0e09a8a1a3a6af09e43dca6`。

全局状态推进和终局判定由 SpireHost 调用游戏本身完成。Rust 的影子模型只估计公开信息足以支持的局部后果。它不读取随机数状态、种子、抽牌顺序或未公开房间。宿主通过了本机的协议、公开信息泄漏和键检查，以及两次确定性重放检查。新版的所有事件和卡牌组合尚未穷举验证。

## 局面与动作

对地图、战斗、选牌奖励和休息处的候选动作，主网络给出分数最高的两个合法动作。Rust 解析 21 张公开表，从手牌位置、能量、面板伤害、格挡、敌方威胁等数据建立当前回合快照。先各执行一个候选动作，再向前搜索至多两次出牌。每层保留 8 个分支，后续候选最多 64 个，以伤害、击杀和预计掉血排序。

每张手牌本回合只用一次。击倒敌人后移除对应的威胁。结束回合截断分支。遇到复杂触发、额外抽牌、未指定目标的伤害、多段攻击、药水或动态费用，模型不能精确预测全部连锁效果。能量球被编码为当前特征，未模拟完整触发顺序。非战斗选择使用可见属性和路线统计。未区分开的动作交还主网络。影子推演不会更改真实对局。

## 本地训练

训练环境使用 Windows x64、PyTorch 2.10.0+cu128、NumPy 2.2.6、Python 3.11 和一张 16 GB RTX 5080 Laptop。

| 批次 | 不同种子 | 进阶 | 对局 | 决策 | 随机改选 |
|---|---:|---|---:|---:|---:|
| train1 | 9 | 1、5、8、10 | 36 | 30,294 | 8,236 |
| hard80 | 80 | 10 | 80 | 77,251 | 20,762 |

当两个合法动作的 logit 差不超过 1.5 时，采集器以相同概率选其中一个。去掉影子特征相同的动作对后，按种子把 51,542 个局面分为训练和验证两组。同一种子的所有进阶均进入同一组。训练用 39,382 个局面，验证用 12,160 个。

两组动作和各自的推演结果共形成 4 个 32 维向量。共享动作编码器保留动作和分支的对应关系。两层 Transformer 各有 4 个注意力头，隐藏维度为 48。换位输入只应交换输出顺序。模型预测两个量。

1. 主网络估计的胜率在未来 1、4、12、32 步相对当前值的变化，权重依次为 0.45、0.30、0.15、0.10。终局后以真实胜负补齐。乘 12 后截到 ±2。
2. 接下来 12 步内，估计胜率是否曾下降超过 7.5 个百分点。

训练损失为已执行动作的平滑 L1 回归、基于随机分配的动作差值回归和风险二分类。使用 AdamW，学习率 0.0015，权重衰减 0.02，批量大小 256，梯度范数上限 1。[12 轮训练记录](../results/learning-curve.csv)中第 5 轮验证损失最低，为 0.064661。训练列取固定的前 4,096 个训练样本，验证列取全部验证样本。主网络保持冻结。局部预测会继承主网络的估计偏差，验证损失下降本身不能证明通关率上升。

## 如何决定是否改选

每个动作的风险调整分数为预测变化减去 0.55 倍的下降概率。只在原始 logit 差不超过 0.6，且次选相对首选的分数增益乘 4 后高于原始差值加 0.045 时改选。验证集中有 95 次改选，随机分配校正后的平均代理增益为 −0.000306。

`--guard` 是第二项探索性实验。它额外要求当前回合预计会损失生命，并且替代动作的即时预计掉血不超过首选。这个限制是查看训练验证集和首轮跨进阶结果后提出的。开发集成绩单独列出，保留第一版全部测评结果。

## 如何读评测结果

```powershell
.\taer.ps1 play base blind --seeds 6 --envs 16 --name teacher60
.\taer.ps1 play hybrid blind --seeds 6 --envs 16 --name taer60
.\taer.ps1 report teacher60 taer60
.\taer.ps1 play base confirm --seeds 100 --levels 10 --envs 16 --name teacher100
.\taer.ps1 play hybrid confirm --seeds 100 --levels 10 --envs 16 --name taer100
.\taer.ps1 report teacher100 taer100
.\taer.ps1 play base dev --seeds 64 --levels 10 --envs 16 --name devbase64
.\taer.ps1 play hybrid dev --guard --seeds 64 --levels 10 --envs 16 --name guard64
.\taer.ps1 report devbase64 guard64
.\taer.ps1 play base confirm --offset 100 --seeds 100 --levels 10 --envs 20 --name base-next
.\taer.ps1 play hybrid confirm --offset 100 --guard --seeds 100 --levels 10 --envs 20 --name guard-next
.\taer.ps1 report base-next guard-next
.\taer.ps1 play hybrid blind --seeds 6 --envs 16 --guard --name guard-ladder
.\taer.ps1 report teacher60 guard-ladder
```

第一次与第二次 A10 独立测评分别取 `confirm` 序列中的前 100 个和后 100 个种子。第二版的介入规则在第二次独立评测前固定。跨进阶复查重用同一组 6 个种子以及相同的基线记录，检验各进阶能否完成，不能将两次跨进阶结果合并为 120 个独立样本。独立的训练与验证、跨进阶、开发、两次 A10 测评依次使用 89、6、64、100、100 个种子，合计 359 个不同种子。

报告验证完整配对、实际胜负、角色、模型版本和终局 Boss 计数。发生超时、宿主异常或局数不足时中止报告，不能把失败局静默删除。单进阶使用双侧精确 McNemar 检验和 Wilson 95% 区间。跨进阶汇总按同一种子整组翻转结果差，避免把重复地图当独立样本。单个预先指定的面板，只有净增胜局且双侧 p 值小于 0.05 才标记为胜出。开发集用于探索，不能作为确认性证据。不同批次的 GPU 推理可能在近似平分时产生不同选择。

## 纯 Rust 推理

`cargo test --locked` 运行不依赖游戏的单元测试。`cargo build --release --locked` 生成供 Python 调用的动态库，以及独立评分器 `taer-score`。评分器接收主网络已选出的两个动作，无法单独完成全局决策。

```text
taer-score models/risk-v1.taer [--guard]
stdin  repeated little-endian <u32 bytes, u32 first, u32 second, f32 win_logit, f32 gap> + public frame
stdout one line per frame with two adjusted scores and the chosen action index
```

模型文件采用 8 字节标识 `TAERv001`、两个小端 float32 阈值参数和 49,010 个按 PyTorch 参数顺序排列的 float32 数值。导出器检查两个分支互换的对称性，并使用真实采样对比 Rust 和 PyTorch。此次 1,024 组动作完全一致，最大分数误差为 2.76 × 10⁻⁷。正式整局评测采用 Rust 特征和 PyTorch 风险推理。
