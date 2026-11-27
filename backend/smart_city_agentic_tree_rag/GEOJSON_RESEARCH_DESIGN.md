# GeoJSON 论文方法研究记录


> 2026-10-12 第二轮更新：强基线已完成 45 家族 × 8 顺序 × 5 方法，共 1,800 次执行，全部判定一致。现有认证问题可直接化为条件对称差查询，已有 PACMMOD/SIGMOD 2023 接近工作；当前贪心策略无稳定优势。作为原创核心的候选主张已否定，旧原型保留为基线。详见 [第二轮研究报告](/home/wuzheng/IOC/ICDM/evaluation/geojson_research_20261012/round2/RESEARCH_FINDINGS.md)。
日期：2026-10-12。性质：文献核查、问题定义和研究基线。**未验证原创方法，未达到可宣称的 CCF-A 创新结果。**

## 1. 只推进一个方法问题

**研究候选：语义绑定未确定时，如何在同一 GeoJSON 层级节点内，以尽可能少的对象读取和几何计算，证明候选解释会不会改变答案。**

现有优化解决给定 AST 下的可靠 Feature 定位。现有编译器一次选定字段与空间谓词；未知 concept 会返回 unresolved_binding。后续代码即使完整执行，也不能证明最初选定的字段和谓词符合用户意图。研究将“执行某个解释”与“证明答案是否依赖该解释”分开建模。

查询进来仍使用已有文件召回链路；研究过程仅在已命中的 Description Node 内部读取现有 Sidecar。Query Tree 调度、MainAgent 的工具所有权、原来的 embedding 和模型权重不变。没有新增全局检索树、向量检索通道或预构实体关系图。

这个问题定义及现有原型本身还不是原创贡献。多个解释、执行探测、共享扫描、最小反例及几何过滤已有先例。待研究的贡献必须体现在针对局部对象层级、共享读取费用和几何费用的实质求解方法上，并战胜这些已有方法。

## 2. 文献核查：哪些内容已有人做

| 原始来源 | 已有机制 | 本项目不能据此声称的新颖性 |
|---|---|---|
| [ZenDB: Towards Accurate and Efficient Document Analytics with Large Language Models](https://arxiv.org/abs/2405.04674) | 利用文档的语义层级结构进行查询执行 | 树结构加按需展开不构成充分区别 |
| [LOTUS: Semantic Operators and Their Optimization](https://www.vldb.org/pvldb/vol18/p4171-patel.pdf) | 声明式语义算子、优化和统计准确率保证 | 语义谓词、下推或成本优化不能直接当原创 |
| [Spatial Keyword Query Processing: An Experimental Evaluation](https://www.vldb.org/pvldb/vol6/p217-chen.pdf) | 系统比较空间与关键词联合索引 | 属性与位置联合索引有成熟对照方法 |
| [Keyword Search in Spatial Databases: Towards Searching by Document](https://www.comp.nus.edu.sg/~atung/publication/kcd.pdf) | 单个 bR*-tree 的关键词、空间位置摘要及剪枝 | 单树加空间摘要、位图和距离剪枝并非新概念 |
| [LIST: Learning to Index Spatio-Textual Data](https://arxiv.org/html/2403.07331) | embedding 型空间关键词检索的学习索引 | 将空间和 embedding 放进索引不能独立证明贡献；本项目保持不训练 |
| [SOMA-SQL](https://arxiv.org/html/2606.11424) | 用候选分歧驱动查询探测，提供执行证据 | 执行反馈或分歧采样本身已存在 |
| [APEL](https://aclanthology.org/2023.emnlp-main.312/) | 选择可区分候选程序的输入输出例子 | 寻找能区分候选解释的例子并非首次提出 |
| [AmbiQT / LogicalBeam](https://aclanthology.org/2023.emnlp-main.436/) | 有歧义问题的多解释生成与逻辑层解码 | 生成多个字段绑定或计划不能单独构成原创 |
| [Explaining Wrong Queries Using Small Examples](https://pmc.ncbi.nlm.nih.gov/articles/PMC6705612/) | 最小反例 / 最小 witness 与 provenance | 给出一个不同对象的证明也有既有理论 |
| [Stochastic Boolean Function Evaluation](https://arxiv.org/abs/1303.0726) | 带观察成本的布尔函数求值及近似算法 | 自适应选下一项检查的宽泛设想已有算法理论 |

以上是已核查的接近工作，不是穷尽文献。还需逐节核对最接近论文的具体假设和算法。尤其不能把“它不是 GeoJSON”当成实质方法差异。OmniRAG 有多个同名项目；当前没有确认用户指的是哪一篇，因此不写未经核实的 OmniRAG 差异结论。

## 3. 严格定义目标，防止假消歧

设一个已召回文件的 Feature 集合为 F，候选解释集合为 H={h1,...,hs}。每个 h 是同对象作用域下的声明式 AST，可含属性条件和有真实来源的空间谓词。执行结果固定为原始 Feature ID / JSON Pointer 的集合：

A_h = { id(f) : f in F and h(f)=true }。

研究原型只认证这两类命题：

- EQUAL：对所有候选 h，A_h 相同；这是当前固定文件上的结果相同，不能解释为所有数据库上的程序语义等价。
- DIFFERENT：存在 f、hi、hj，使 hi(f) != hj(f)。该 Feature 是可独立核验的反例。

预算耗尽、未知绑定或几何读取失败则返回 INCOMPLETE。没有观察到差异不等于证明相同。发现差异不等于知道哪一个解释符合用户意图。某个解释返回空集也不能证明该解释错误。

DIFFERENT 的一条 Feature 证明无需生成两份完整答案列表。这是任务定义带来的停止条件，不是已经证明的新算法。COUNT、SUM、Top-K 排名和按名称去重不在原型认证范围内；它们不能直接使用逐 Feature 差异作为最终答案差异证明。例如两个解释都匹配一个对象，但对象不同，Feature 集合不同，COUNT 仍相同。

EQUAL 只覆盖输入的有限 H。LLM 漏掉一个合法解释时，即使 H 内答案相同也不能证明自然语言问题没有歧义。H 的覆盖率必须单独评估。

## 4. 需要研究的算法与费用模型

候选的研究目标为：寻找最小费用的观察策略，直到取得有效的答案依赖证明。

C(pi) = C_integrity + sum(bytes actually read) + lambda_g * geometry work + lambda_s * semantic compilation cost。

对一个 Feature 的读取应同时服务所有仍相关的候选解释；对相同属性条件或相同几何计算的结果可在请求内共享。一个局部对象层级可以有多种访问动作：目录摘要、对象 properties、原始 geometry、下一级对象作用域。需要明确每种动作读到了什么，以及哪些决定可以从该观察中合法推导。所有未知状态必须保守处理。

以下才是待完成的方法工作：

1. 形式化不同层级访问动作的共享费用，解释同一 Feature 和不同 Feature 的观察相关性，给出强基线的费用下界。
2. 设计面向认证目标的读取策略，并说明利用对象作用域与空间谓词蕴含的具体位置；不能只按 similarity 或距离重新排序。
3. 在明确假设下给出费用界、近似界或可检验的最优性结论。当前没有这些结论，不假设目标满足自适应次模性或谓词独立性。
4. 与共享全量扫描、直接计算候选查询的对称差、既有最小反例方法及语义查询优化器对比。

当前 read_catalog 会完整核对源文件和 Sidecar hash，C_integrity 非零且可能占主导。原型的 Feature 解码数减少不能写成端到端亚线性 I/O。后续若只优化解码/几何费用，论文必须明确该范围；缓存校验或更改物理存储也要提供对应强基线，不能把普通缓存收益当方法收益。

## 5. 本次实际完成的研究原型

新增在独立实验目录 `ICDM/evaluation/geojson_research_20261012/`：

- `answer_equivalence_probe.py`：固定 AST 家族、保守 Block 排除、请求内共享 Feature 读取、逐对象结果比较、EQUAL/DIFFERENT/INCOMPLETE、原始 Pointer 与 geometry 检查记录。
- `run_pilot.py`：从主库读取公交站、MRT 和规划区真实指针，构造受控 AST 家族，与独立全量 oracle 比较。
- `test_probe.py` / `tests.log`：7 项正确性测试通过，包括相同 COUNT 不等于相同对象集合、EQUAL 必须穷尽、预算不允许伪认证、geometry 改变结果、未知绑定与不选择意图。
- `pilot_results.json`：9 个受控家族全部与独立 oracle 一致，包含反例 Feature、每个解释的 membership、字段 AST、真实几何来源和读取轨迹。

原型提供物理顺序和一个“潜在分歧对数 / Block 字节”启发式，后者是实验占位基线。没有将原型接入生产 MainAgent，也没有改变上一阶段的默认开关。没有提交或回滚工作区的其他修改。

## 6. 真实文件实验结果

| 受控 AST 家族 | 各候选完整答案大小 | 各计划独立扫描的解码总数 | 物理顺序认证解码数 | 启发式认证解码数 | 认证结果 |
|---|---|---:|---:|---:|---|
| bus_fields_gt_100 | [4866, 4845, 4680, 4674] | 20644 | 1 | 5 | certified_different |
| bus_fields_gt_1000 | [4300, 4316, 3625, 3707] | 20644 | 1 | 5 | certified_different |
| bus_fields_gt_10000 | [2112, 2098, 879, 884] | 20580 | 8 | 2 | certified_different |
| bus_fields_gt_1000000 | [2, 2, 0, 0] | 128 | 2 | 2 | certified_different |
| station_different_AST_same_answer | [247, 247] | 494 | 247 | 247 | certified_equal |
| polygon_within_vs_intersects_anchor_1 | [1, 3] | 110 | 13 | 36 | certified_different |
| polygon_within_vs_intersects_anchor_2 | [1, 6] | 110 | 5 | 17 | certified_different |
| polygon_within_vs_intersects_anchor_4 | [1, 6] | 110 | 3 | 26 | certified_different |
| polygon_within_vs_intersects_anchor_5 | [1, 8] | 110 | 3 | 16 | certified_different |

这些家族使用真实字段和真实 geometry，但尚未证明各 AST 都是同一自然语言问题的有效解释。它们用于检验认证器和费用行为，不能充当自然语言正确率。

规划区原始文件有 55 个 Feature，其中 5 个 geometry 无效。为了得到定义明确的几何 oracle，本次多边形实验在 AST 中明确限制到原始文件内的 50 个有效 geometry 的名称集合；原文件未修复或重写。对完整未限制文件的自然语言请求，系统仍须保留无效 geometry 的错误和不完整状态，不可自动沿用该实验 whitelist。

结果不支持“启发式更好”的结论：9 个家族中，启发式在 1 个更少读取、6 个更多读取、2 个相同。公交阈值 10000 的例子从物理顺序的 8 次解码降到 2 次；另外多个例子明显变差。独立全量扫描的上万次解码仅是弱参照，不能拿它与少量读取相除，宣传方法数量级收益或完整问答加速。

## 7. 可写与不可写的论文主张

可以写入当前研究记录：

- 在固定 AST 家族和固定文件上，原型能返回可核验的不同答案见证，或穷尽后认证同一 Feature 答案集合。
- 这项局部原型适配现有文件召回路径，不需要训练 embedding 或增加检索通道。
- 当前受控实验暴露了局部摘要驱动的简单调度在真实多边形数据上表现不稳定，后续方法需要解决这一问题。

当前不能写入论文摘要：

- 已提出独创的 GeoJSON 检索算法。
- 已实现自动地理消歧、可靠理解用户意图。
- 已比现有数据库 / 空间查询方法更快。
- 已达到 CCF-A 新颖性和实验充分性。

最终拟检验的一条贡献表述为：**在候选语义解释影响空间实体检索结果时，利用原始对象层级、共享观察费用和空间谓词约束，以有证明依据的低成本取得答案依赖认证。** 其中“有证明依据的低成本”是尚待建立的核心，现有原型尚不足以支撑该主张。

## 8. 下一轮研究验收门槛

首先固定所有方法共用的 AST 家族、输入文件版本、目录摘要信息和访问费用，增加“共享物理顺序扫描”和“SQL/GeoSQL 对称差早停”强基线。属性与几何条件分开报告，尤其防止把优化特定阈值或有利的物理顺序当成通用收益。

然后研究具有清晰假设的策略，测试文件顺序随机置换、对象大小变化、属性与 geometry 的相关性变化、候选解释数增加和候选覆盖缺失。语义有效性和执行认证正确性分别评价。采用独立调参/测试拆分，不在同一批文件上手选策略后报告测试收益。

没有满足强基线对照、理论或实质算法区别、跨数据稳健结果之前，不将该候选包装为已成立的论文创新。

复现当前研究基线：

```bash
cd /home/wuzheng/IOC
PYTHONPATH=ICDM python ICDM/evaluation/geojson_research_20261012/run_pilot.py
PYTHONPATH=ICDM python -m unittest discover -s ICDM/evaluation/geojson_research_20261012 -p test_probe.py -v
```

