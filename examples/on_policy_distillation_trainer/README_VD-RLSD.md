# 04_VD-RLSD：Visual-Degraded Self-Distilled RLVR

> Last updated: 2026-05-04

基于论文 **Self-Distilled RLVR (RLSD)** 的扩展实验设计。  
本实验不再使用“标准答案”作为教师特权信息，而是使用**视觉退化教师**（白图 / 黑图 / 无图）对学生 rollout 进行逐 token 打分，并从 **student vs degraded-teacher** 的差值中构造视觉相关信号。

与此前“直接用 visual gap 放大权重”的版本不同，当前方案的设计目标是：

> **尽量保留原始 RLSD 的 credit assignment 机制（尤其是 `sign(A)` 驱动的 2×2 赏罚逻辑），只把视觉退化 gap 重新编码后接入该机制。**

因此，本文档会严格区分：

- **raw visual gap**：反映 token 对图像的依赖程度，用于分析与可视化
- **training delta**：为适配 RLSD 的更新机制而构造的训练信号，用于 advantage 重加权

---

## 一、实验动机

原始 RLSD 中，教师模型相比学生模型额外看到**标准答案**，从而构造：

- sequence-level 的方向信号：来自环境奖励 / verifier
- token-level 的幅度信号：来自 teacher/student 概率差

该设计解决了：
- 纯 RLVR 奖励稀疏的问题
- 直接模仿带特权教师导致的信息泄漏问题

但是，在多模态推理任务中，还存在另一个关键问题：

> 模型是否真的在“看图”？

很多视觉推理错误并不是因为缺少答案监督，而是因为模型：

- 忽略图像，仅靠语言先验猜测
- 产生视觉 hallucination
- 在图像关键证据处没有获得足够信用分配

因此，本实验提出一个新的扩展方向：

> 不使用“答案特权”，而使用“视觉退化教师”构造 token-level credit 信号。

核心思想：

- **学生**：看原图 + 问题
- **教师**：不看原图，而看退化视觉输入（white / black / noimg）
- 对同一条学生 rollout 做逐 token scoring
- 若某个 token 真正依赖图像，则学生在该 token 上的置信度应显著高于退化教师

由此可以得到一个原始视觉差值：

\[
\Delta_t^{\text{raw}}
=
\log P_S(y_t) - \log P_T^{\text{deg}}(y_t)
\]

它反映的是：

> **该 token 对图像信息的依赖程度有多强。**

但为了尽量保留原始 RLSD 的 2×2 赏罚逻辑，训练中并不直接把 \(\Delta_t^{\text{raw}}\) 当作 RLSD 的 \(\Delta_t\) 使用，而是进一步构造 **training delta** 来对齐 RLSD 的更新语义。

---

## 二、方法概述

### 2.1 基本思想

原始 RLSD 衡量的是：

> 某个 token 对“通向正确答案”有多大证据价值

本实验首先衡量的是：

> 某个 token 对“视觉信息”有多大依赖程度

但当前版本 VD-RLSD 的目标不是简单地“让视觉 token 不论对错都承担更大权重”，而是：

> **在保留 RLSD 原有赏罚机制的前提下，用视觉退化信号替换原始的答案特权信号。**

因此，本方法可以视为一种：

- **Vision-Conditioned RLSD**
- 或 **Visual-Degraded RLSD (VD-RLSD)**

其核心不是“答案特权”，而是“视觉缺失反事实”，但更新机制仍尽量遵循 RLSD 的原始形式。

---

## 三、核心定义

### 3.1 Student rollout

学生模型基于原始多模态输入进行 on-policy 采样：

\[
y \sim \pi_\theta(\cdot \mid x_{\text{img}}, x_{\text{text}})
\]

其中：
- \(x_{\text{img}}\)：原图
- \(x_{\text{text}}\)：文本问题
- \(y = (y_1, \dots, y_T)\)：学生生成的推理轨迹

---

### 3.2 Sequence-level reward

使用 verifier / task reward 得到序列级 reward：

\[
R(x, y)
\]

再按 GRPO / RLVR 方式构造序列级 advantage：

\[
A = \mathrm{Adv}(R(x,y))
\]

该 advantage 的**正负号**决定更新方向：

- \(A > 0\)：这条轨迹应被强化
- \(A < 0\)：这条轨迹应被抑制

---

### 3.3 Student scoring

对学生自己生成的轨迹 \(y\)，重新做一遍 teacher-forcing scoring，得到学生在原始视觉条件下对每个 token 的 log probability：

\[
\log P_S(y_t)
=
\log \pi_\theta(y_t \mid x_{\text{img}}, x_{\text{text}}, y_{<t})
\]

注意：
- 这里不是 generation，而是 scoring
- 目的是精确提取每个 token 的条件 log-prob

---

### 3.4 Degraded-teacher scoring

使用教师模型对同一条学生轨迹 \(y\) 做逐 token 打分，但教师不看原图，而看退化视觉输入。

定义：

\[
\log P_T^{\text{deg}}(y_t)
=
\log \pi_{\theta^-}(y_t \mid x_{\text{deg}}, x_{\text{text}}, y_{<t})
\]

其中 \(x_{\text{deg}}\) 可以是三种退化条件之一：

1. **white**：全白图
2. **black**：全黑图
3. **noimg**：不传图像，仅保留文本问题

其中：
- `white / black` 保留图像 token 结构，但移除视觉内容
- `noimg` 直接移除视觉输入，用于构造最强的“无视觉”对照

---

### 3.5 Raw visual gap：视觉依赖信号（分析定义）

定义原始视觉差值：

\[
\Delta_t^{\text{raw}}
=
\log P_S(y_t)
-
\log P_T^{\text{deg}}(y_t)
\]

其含义为：

- \(\Delta_t^{\text{raw}} \gg 0\)：该 token 强依赖图像
- \(\Delta_t^{\text{raw}} \approx 0\)：该 token 主要由语言上下文决定
- \(\Delta_t^{\text{raw}} < 0\)：退化教师反而更确信，可能对应噪声、模板 token 或异常现象

因此：

- **退化教师会对图像相关 token 给出更低分**
- **学生会在这些图像相关 token 上表现出更高分**
- 所以 \(\Delta_t^{\text{raw}}\) 越大，说明该 token 越可能是由视觉信息支撑的 token

这一量主要用于：

- 可视化分析
- 机制验证
- 判断视觉退化信号是否稳定存在

---

### 3.6 Training delta：训练定义（用于对齐 RLSD 机制）

为了尽量保留原始 RLSD 的 2×2 赏罚逻辑，训练时不直接使用 \(\Delta_t^{\text{raw}}\)，而使用其**重编码版本**：

\[
\Delta_t^{\text{train}}
=
-\Delta_t^{\text{raw}}
\]

即：

\[
\Delta_t^{\text{train}}
=
\log P_T^{\text{deg}}(y_t)
-
\log P_S(y_t)
\]

这样做的目的不是宣称“视觉依赖信号 = 正确性信号”，而是：

> **在更新公式层面保留 RLSD 的原始 credit assignment 结构，使 `sign(A)` 仍然发挥与原论文一致的赏罚分流作用。**

换言之：

- \(\Delta_t^{\text{raw}}\) 是**分析量**
- \(\Delta_t^{\text{train}}\) 是**训练量**

两者用途不同，不应混淆。

---

## 四、如何融入 RLSD 框架

### 4.1 核心原则：保留 RLSD 赏罚机制，替换 token-level 信号来源

本实验保留 RLSD 的核心更新思想：

- **方向（Direction）**：由环境 reward / verifier 决定
- **token-level credit reweighting**：继续使用 RLSD 风格的 `sign(A)` 调制
- **区别只在于**：token 级信号不再来自答案特权，而改为视觉退化对照

因此，本实验当前主线不是“重新设计一个完全新的加权法”，而是：

> **尽量保留 RLSD 原本的更新机制，只替换其 token-level Δ 的来源。**

---

### 4.2 权重设计（主方案）

给定序列级 advantage \(A\)，定义：

\[
w_t = \exp(\operatorname{sign}(A)\cdot \Delta_t^{\text{train}})
\]

为避免数值不稳定，引入 clipping：

\[
\tilde w_t = \mathrm{clip}(w_t, 1-\epsilon_w, 1+\epsilon_w)
\]

再构造调制后的 token-level advantage：

\[
\hat A_t
=
A \cdot \big((1-\lambda) + \lambda \cdot \tilde w_t \big)
\]

其中：
- \(\lambda \in [0,1]\)：控制视觉 token credit 的注入强度
- \(\epsilon_w\)：权重截断范围

---

### 4.3 为什么训练中不直接使用 raw gap

原始视觉差值：

\[
\Delta_t^{\text{raw}} = \log P_S - \log P_T^{\text{deg}}
\]

自然语义是：

> token 对图像的依赖程度

如果直接令：

\[
w_t = \exp(\Delta_t^{\text{raw}})
\]

则得到的是一种**视觉 token 双向放大**机制：
- 答对时，视觉 token 放大奖励
- 答错时，视觉 token 放大惩罚

这是一种可行设计，但它已经不是原始 RLSD 的赏罚逻辑了，而是一个新的 credit assignment 规则。

当前版本选择的是另一条路线：

> **保留 RLSD 原始的 `sign(A)` 结构，只把视觉 gap 重编码后接入其中。**

因此训练时采用：

\[
\Delta_t^{\text{train}} = -\Delta_t^{\text{raw}}
\]

并继续使用：

\[
w_t = \exp(\operatorname{sign}(A)\cdot \Delta_t^{\text{train}})
\]

其核心考虑是：

- 原始 RLSD 的 2×2 矩阵已经给出了清晰的赏罚分流逻辑
- 若希望最大程度继承 RLSD 的机制结构，就不应再把 token-level 信号直接改造成“无论对错都放大”的对称形式
- 因此，VD-RLSD 当前主方案更偏向于：**保持 RLSD 机制不变，只替换其 Δ 的构造来源**

---

### 4.4 训练直觉（按 RLSD 风格理解）

由于当前主方案保留了 RLSD 的 `sign(A)` 机制，因此训练语义也应按 RLSD 风格理解：

- 当 \(A > 0\) 时：奖励一类 token、弱化另一类 token
- 当 \(A < 0\) 时：减轻一类 token 的惩罚、加重另一类 token 的惩罚

区别只在于：

- 原始 RLSD 中，这个区分来自“答案特权”
- 当前 VD-RLSD 中，这个区分来自“视觉退化对照重编码后的 training delta”

因此当前主方案更像：

> **RLSD credit mechanism with visually-derived token signal**

而不是纯粹的“视觉 token 对称重加权”。

---

### 4.5 与对称版 VD-RLSD 的关系

为了实验完整性，仍可以保留一个对照版本：

\[
w_t = \exp(\Delta_t^{\text{raw}})
\]

它的语义是：

- 视觉相关 token 无论对错都承担更大更新幅度

这个版本更适合回答：

> “如果只把视觉相关性当作重要性权重，会发生什么？”

但它不再保留原始 RLSD 的 2×2 赏罚逻辑，因此在当前文档中应视为**对照 / ablation**，而非主方案。

---

## 五、与原始 RLSD 的区别

| 维度 | 原始 RLSD | VD-RLSD |
|---|---|---|
| 教师额外信息 | 标准答案 \(r\) | 退化视觉条件 |
| 原始 token gap 含义 | token 对正确答案的证据价值 | token 对视觉信息的依赖程度 |
| 特权来源 | answer-conditioned | modality-conditioned |
| 方向信号 | outcome reward | outcome reward |
| 训练机制 | `exp(sign(A)·Δ)` | **保留 `exp(sign(A)·Δ)`，但 Δ 改为 visually-derived training delta** |
| 主要目标 | 正确性导向 credit assignment | 视觉退化信号驱动的 RLSD 式 credit assignment |

---

## 六、与可视化分析实验的关系

在前期可视化验证中，应优先使用：

\[
\Delta_t^{\text{raw}}
=
\log P_S(y_t) - \log P_T^{\text{deg}}(y_t)
\]

并分析：
- 哪些 token 在退化条件下掉分最明显
- 哪些 token 更依赖图像内容
- raw gap 的分布是否符合视觉 grounding 直觉

这些分析量主要用于：

- 验证视觉退化信号是否存在
- 解释 token-level 视觉依赖模式
- 诊断 grounding 行为

而训练时真正使用的是：

\[
\Delta_t^{\text{train}} = -\Delta_t^{\text{raw}}
\]

因此必须明确区分：
- **raw gap：分析用**
- **training delta：训练用**

---

## 七、三种退化条件的作用

### 7.1 White
- 保留图像 token 结构
- 像素内容退化为纯白
- 用于模拟“视觉内容消失但视觉位置信号仍在”

### 7.2 Black
- 保留图像 token 结构
- 像素内容退化为纯黑
- 用于和 white 交叉验证，排除单一纯色偏差

### 7.3 No Image
- 完全移除图像输入
- 不包含视觉 token
- 是最强的无视觉反事实条件

---

## 八、实验假设

### 假设 1：视觉相关 token 的 raw gap 更大
例如：
- 颜色词
- 数字
- 位置关系词
- 图表实体词
- 形状词

应满足：

\[
\log P_S(y_t) \gg \log P_T^{\text{deg}}(y_t)
\]

即：

\[
\Delta_t^{\text{raw}} \gg 0
\]

---

### 假设 2：逻辑/格式 token 的 raw gap 接近 0
例如：
- therefore
- so
- hence
- `<think>`
- `</think>`
- `\boxed{}`

应满足：

\[
\Delta_t^{\text{raw}} \approx 0
\]

---

### 假设 3：训练时保留 RLSD 机制能够提供更稳定的 credit assignment
即使 visual gap 的语义不同于 answer-conditioned gap，若通过重编码后保留 RLSD 的 `sign(A)` 结构，仍可能在训练稳定性或 credit 归因上带来优势；这一点需要通过对照实验验证。

---

## 九、潜在优势

### 9.1 不依赖标准答案作为教师输入
与原始 RLSD 不同，本方法不要求 teacher 看到 ground-truth answer。

### 9.2 更直接面向视觉 grounding
它更适合回答：
- 模型有没有真的看图？
- 哪些 token 真正由图像支持？
- 哪些 token 只是语言惯性？

### 9.3 保留 RLSD 的原始 credit 机制
相比完全重写权重逻辑，本方法更强调：
- 保留 RLSD 的 `sign(A)` 结构
- 替换 token-level 特权信号来源
- 在工程和理论上与原始 RLSD 保持更紧的连续性

### 9.4 便于与原始 RLSD 做机制对照
由于训练公式结构尽量一致，因此更容易分析：
- 换掉答案特权后会发生什么
- token-level signal 来源变化会带来什么差异

---

## 十、潜在局限

### 10.1 它衡量的是“视觉依赖”，不是“正确性依赖”
raw gap 的语义仍然是视觉相关性，而不是正确性。  
因此 training delta 的重编码更多是一种**机制对齐设计**，而不是语义等价变换。

### 10.2 训练信号与分析信号分离，文档和实现需特别注意
本方法中：
- raw gap 用于分析
- training delta 用于训练

二者符号相反，若文档或代码命名不清，极易引起混淆。

### 10.3 只能重加权已生成 token，不能直接奖励“未生成但应关注”的视觉信息
本方法作用于 student rollout 中已经生成出来的 token。  
因此它能重加权：

- 已出现的视觉 grounding token

但不能直接发现：

- 学生没有生成出来、但本应关注的视觉 token

### 10.4 白图 / 黑图可能引入 OOD 噪声
全白 / 全黑图不一定是模型训练中常见分布，可能带来不稳定视觉编码。  
因此训练时建议重点比较：
- `noimg`
- `white`
- `black`

并通过实验判断哪种条件最稳。

### 10.5 对纯逻辑推理 token 的作用机制仍不明确
若任务既要求视觉 grounding，又要求长链数学推理，则一些关键逻辑 token 的 raw gap 可能较小。  
在 RLSD 风格重编码后，这类 token 在训练中如何被对待，需要实验观察，而不能仅凭直觉判断。

---

## 十一、实验路线建议

### Phase A：训练前验证
目标：
- 验证退化教师 scoring 的数值稳定性
- 验证 `student - degraded teacher` raw gap 是否具有合理分布
- 比较 white / black / noimg 三种条件的差异

重点观察：
- raw gap 的均值 / 方差
- 不同 token 类型的 raw gap 分布
- 图像相关 token 与非图像相关 token 的 raw gap 差异

---

### Phase B：正式训练实验
将

\[
\Delta_t^{\text{train}}
=
-\big(\log P_S(y_t) - \log P_T^{\text{deg}}(y_t)\big)
\]

接入 RLVR / GRPO 的 advantage 调制中，观察：

- 是否提升最终准确率
- 是否增强视觉 grounding 能力
- 是否在保留 RLSD 机制的同时引入有效的视觉 token 级信号
- 与对称版加权 (`exp(raw gap)`) 相比表现如何

---

## 十二、推荐命名

### 英文名
**Visual-Degraded Self-Distilled RLVR**

### 缩写
**VD-RLSD**

### 中文名
**视觉退化自蒸馏 RLVR**

---

## 十三、一句话总结

VD-RLSD 的核心思想是：

> 不再利用“答案特权”来构造 RLSD 的 token-level 信号，  
> 而是利用“视觉退化教师”与学生之间的逐 token 打分差，先得到反映视觉依赖程度的 raw visual gap，  
> 再将其重编码为 training delta，以尽量保留原始 RLSD 的 `sign(A)` 赏罚机制，从而实现视觉条件下的 RLSD 式 credit assignment。

---