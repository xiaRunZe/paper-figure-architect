# paper-figure-architect

**从 0 到出版级 AI/ML 论文配图** —— 面向 **ICML / NeurIPS / ICLR / ACL / CVPR** 的 AI Agent Skill 与开源矢量绘图工具包。

[Skill 入口](SKILL.md) · [构图与视觉设计](references/design-system.md) · [验收清单](references/visual-audit-checklist.md) · [论文配图索引](references/paper-figures.md) · [主图生成脚本](examples/frameworks.py)

示例用 Python 绘制，直接导出嵌入 TrueType 字体的矢量 PDF 和 360 DPI PNG。模型、箭头、曲线和天文插图都由代码生成，无需联网获取素材。

## 方法主图

三张主图按论文双栏通栏宽 6.8 英寸设计。矩阵纹理、样例概率和预测结果用于讲解方法，不代表模型实测。

### LoRA · 从适配层训练到推理部署

输入先经过嵌入层和重复的 Transformer 块。图中选择给 Q、V 投影分别添加低秩旁路，K 和输出投影保持冻结。左下展示其中一个投影，红色虚线表示只更新 A、B。右下将缩放后的 BA 加到冻结权重上，推理时只需一次投影。

![LoRA 训练、投影放大和权重合并](assets/lora_framework.png)

### Transformer · 编码器、解码器与因果掩码

从底部向上读。编码器处理英语输入，解码器读入右移后的德语序列。交叉注意力从编码器取得键和值。右侧展开解码器的掩码自注意力，逐步展示投影、缩放点积、掩码、Softmax、值加权和多头拼接。这张图采用原版的残差相加后归一化结构。

![Transformer 英德翻译与掩码注意力](assets/transformer_framework.png)

### DPO · 一次偏好训练更新

上半图从左向右，下半图从右向左。对于同一个天文问题，两个模型都为两条回答打分。取 β = 1，偏好回答的概率比为 2，另一条为 0.5，奖励差为 ln 4。由此得到偏好概率 0.80 和单个样本的损失约 0.223。紫色虚线只返回可训练策略。

![DPO 从回答对到策略更新](assets/dpo_framework.png)

## 论文配图索引

[查看 25 个构图案例与原文链接](references/paper-figures.md)。每项标出作者、会议、图号、页码和值得借鉴的表达方式。第三方原图请通过链接查看。

## 局部机制与补充样图

<details>
<summary>展开查看 5 张局部图</summary>


### 1. LoRA · 一条冻结路径，一条低秩旁路

同一个输入分成两路。上路经过冻结权重，下路先降维再升维，缩放后与上路相加。图中用 8 维输入和 2 维瓶颈示意。

**Editorial** 使用立体矩阵和实心箭头。

![LoRA Editorial](assets/lora_editorial.png)

**Sketch** 使用手写体、斜线纹理和开放箭头。

![LoRA Sketch](assets/lora_sketch.png)

### 2. Transformer · 现代解码器层与单头算例

第一张展示采用 RMSNorm 和 SwiGLU 的现代解码器层，省略 Q、K、V 投影细节。三种颜色对应三个注意力头，顶部两条连线表示残差连接。

![Transformer decoder layer](assets/transformer_editorial_indigo.png)

第二张展开一个因果注意力头。读到 “sings” 时，只能看到前四个词。右侧用左图第四行的权重加权求和，其中 “bird” 的权重最大。数值为教学示例。

![Causal attention worked example](assets/transformer_attention_editorial.png)

### 3. DPO · 同一个问题下的两条回答

以天文问答为例，两条回答共用同一个提示。右图以零为基准，展示偏好回答与被拒回答的隐式奖励之差 Δr。条形长度仅作示意，实际训练中 Δr 也可能为负。

![DPO Sketch](assets/dpo_sketch_teal.png)

</details>

## 配色色卡

借鉴自 **Nature NPG、Okabe-Ito（色盲友好）、Paul Tol SRON、莫兰迪色系、Anthropic / Claude、Google DeepMind、Nord** 等经典学术与设计规范：

![12 Palettes Gallery](assets/palette_gallery.png)

---

## 两种绘图方式

- **示例脚本**使用 [vector_figure.py](scripts/vector_figure.py) 通过 ReportLab 绘制 PDF，再用 PDFium 渲染同版 PNG。画布以左上角为原点，宽 1000 单位，成图宽 6.8 英寸。17 单位的字号对应约 8.3 pt。字体来自仓库的 Roboto、Comic Neue 和 Matplotlib 附带的 STIX。绘制时遇到缺字会直接报错。
- **通用图元库**保留 [figure_primitives.py](scripts/figure_primitives.py) 的 Matplotlib 接口。可继续使用矩阵、瓶颈、序列条等组件，以及原有的配色预设。

## 安装与使用

### 作为 AI Agent Skill 安装

```bash
# Antigravity
git clone https://github.com/xiaRunZe/paper-figure-architect.git ~/.gemini/config/skills/paper-figure-architect

# Claude Code
git clone https://github.com/xiaRunZe/paper-figure-architect.git ~/.claude/skills/paper-figure-architect
```

### 复现和检查

在仓库根目录运行。推荐使用独立 Python 环境。

```bash
python -m pip install -r requirements.txt
python examples/frameworks.py --out-dir scratch/review
python scripts/check_figure_health.py \
  --png scratch/review/lora_framework.png \
  --pdf scratch/review/lora_framework.pdf \
  --width-in 6.8 --min-font-pt 8
```

指定 `--method lora`、`--method transformer` 或 `--method dpo` 可单独生成一张主图。显式传入 `--out-dir` 只写该目录。省略时，主图会写到 `examples/out/` 并刷新 `assets/`。

如需刷新补充样图，运行以下命令。这三个脚本接受 `--mode editorial|sketch|both` 和 `--palette 配色名`，会更新同名示例。Transformer 还支持 `--view block|attention|both`。

```bash
python examples/classic_lora.py
python examples/classic_transformer.py
python examples/classic_dpo.py
```

运行 `python -m unittest discover -s tests` 检查主图能否独立渲染、纸面字号是否随排版宽度变化，以及指定输出目录后是否保持仓库预览不变。

## 代码导航

| 修改目标 | 入口 |
|---|---|
| 主图选择与输出 | [frameworks.py](examples/frameworks.py) |
| 主图构图与算例 | [LoRA](examples/framework_lora.py) · [Transformer](examples/framework_transformer.py) · [DPO](examples/framework_dpo.py) |
| 矩阵、残差、投影、前馈网络 | [diagram_parts.py](scripts/diagram_parts.py) |
| 天文问答插图 | [astronomy.py](scripts/astronomy.py) |
| 字体、连线、公式、导出 | [vector_figure.py](scripts/vector_figure.py) |
| 图像和纸面字号检查 | [check_figure_health.py](scripts/check_figure_health.py) |

## 内置 12 套精选科研/出版配色

| 配色名称 | 来源/灵感 | 适用方向 | 主色 (`a1`) | 创新高亮色 (`a2`) | 辅助色 (`a3`) | 中性基底 |
|---|---|---|---|---|---|---|
| `prussian_terra` *(默认)* | Editorial Print | 系统、VLM、ICML | `#26547C` | `#BF531E` | `#2A7B6F` | `#F3F2ED` |
| `anthropic_warm` | Anthropic / Claude | LLM、安全、技术博客 | `#4F7FA8` | `#C96442` | `#697D4F` | `#ECEAE2` |
| `nature_npg` | Nature / ggsci | 高影响力期刊、生物 | `#3C5488` | `#D64531` | `#00A087` | `#F2F4F7` |
| `okabe_ito` | Okabe-Ito 色盲友好 | 通用顶会黄金标准 | `#0072B2` | `#D55E00` | `#009E73` | `#F3F4F6` |
| `paul_tol_muted` | Paul Tol SRON | 多模块复杂系统图 | `#332288` | `#B84B62` | `#3B9686` | `#F3F3F7` |
| `morandi_sage` | 莫兰迪高级灰 | 柔和概念图 / Teaser | `#5E7E93` | `#B37466` | `#648475` | `#EFECE6` |
| `deepmind_cobalt` | Google Research | RL、多模态、架构 | `#2B6CB0` | `#D94E41` | `#1F8A70` | `#F1F3F4` |
| `nord_frost` | Nord 极简冰蓝 | 清爽工程架构 | `#4C6E91` | `#B85D43` | `#6E8F58` | `#ECEFF4` |
| `indigo_ochre` | ACL / ICLR | 推理、NLP | `#374785` | `#C27803` | `#2E7D78` | `#F3F4F6` |
| `teal_violet` | CVPR / Diffusion | 生成模型、DPO | `#1F6F68` | `#6B4C8C` | `#B86B35` | `#F4F5F7` |
| `slate_crimson` | Diagnosis Print | 消融实验、失效诊断 | `#335C67` | `#A63A3A` | `#5C7A52` | `#F2F3F5` |
| `monochrome_accent` | 瑞士极简印刷 | 黑白打印安全 | `#2F3640` | `#C84B31` | `#4B6B7C` | `#F2F3F5` |

可通过 `python examples/palette_gallery.py` 重新生成色卡总览图。

---

## 开源协议

- 代码与文档：[MIT License](./LICENSE)
- 内置字体：详见 [`resources/fonts/FONTS_LICENSE.txt`](./resources/fonts/FONTS_LICENSE.txt)（`Roboto` 为 Apache 2.0，`Comic Neue` 为 SIL OFL 1.1）
