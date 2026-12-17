<div align="center">
<img src="assets/wordmark.svg" alt="Oransim" width="640"/>

### 一分钱还没花，就先算清楚这次投放的回报。

<p>
  <a href="https://github.com/OranAi-Ltd/oransim/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/github/license/OranAi-Ltd/oransim?color=blue"></a>
  <a href="https://github.com/OranAi-Ltd/oransim/releases"><img alt="Release" src="https://img.shields.io/github/v/tag/OranAi-Ltd/oransim?label=release&color=blue"></a>
  <a href="#"><img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-blue"></a>
  <a href="https://github.com/OranAi-Ltd/oransim/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/OranAi-Ltd/oransim/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/OranAi-Ltd/oransim/stargazers"><img alt="Stars" src="https://img.shields.io/github/stars/OranAi-Ltd/oransim?style=social"></a>
  <a href="https://oran.cn"><img alt="Website" src="https://img.shields.io/badge/website-oran.cn-FF6B35"></a>
</p>

<p>
  <a href="README.md">🇬🇧 English</a> · <strong>🇨🇳 中文</strong>
</p>

<p><em>企业级因果仿真 · 面向品牌 growth 团队<br/>先看代码，再谈数据。</em></p>
</div>

---

<p align="center">
<img src="assets/screenshots/hero.png" alt="Oransim · 60 秒完成带反事实推理的广告预演" width="100%"/>
</p>

**企业 CMO 专用** —— 一次投放花钱之前，先算清楚 ROI：**430 万+ 小红书真实帖 · 210 万+ 达人跨 15 个垂类 · 10 万+ 调研消费者样本**，通过正规授权平台接口每日更新。跑在 **100 万+ 虚拟消费者社会**上的因果推理引擎，LLM 灵魂人格读你真实的素材给反应。因果逻辑透明，开源出来给你先审再授权数据。

*这个 OSS 仓库就是同一套因果引擎，跑在 2.1 万条 demo 语料上 —— 先上手、端到端审机制，再访问 Enterprise 实时数据面板 [datacenter.oran.cn](https://datacenter.oran.cn/)，或邮件 `cto@orannai.com` 开授权。*

---

## 我们是谁

**OranAI 橙果视界（深圳）科技有限公司** —— 深圳南山的 AI 营销公司，成立于 2024 年 5 月，已完成**数千万元人民币**融资，由[云天使基金领投，力合创投、金沙江联合资本跟投](https://36kr.com/p/3442645125141897)，与腾讯云联合共建 [AIGC 设计实验室](https://caijing.chinadaily.com.cn/a/202412/26/WS676d01b5a310b59111daaff3.html)。自研多模态模型矩阵（**Oran-VL 7B** / **Oran-XVL 72B**）驱动四条产品线 —— **PhotoG** 创意智能体 · **DataG** 洞察引擎 · **VoyaAI** 策略 copilot · **[DataCenter](https://datacenter.oran.cn/)** 实时达人 + 笔记面板，服务 **70+ 企业客户**（美妆 / 快消 / 消费电子 / DTC 出海），含 Timekettle、[现代汽车 Pharos IV Best Prize 获奖合作](https://m.tech.china.com/articles/20260117/202601171798695.html)，**2025 年营收突破 2000 万**。

**Oransim 就是那一套的因果引擎。** 客户问*"这么投放广告好不好"* —— 回答这个问题的 `do()` 算子、per-arm 反事实头、14 天 Hawkes 扩散 rollout，全在这个仓库里。我们以 Apache-2.0 协议开源，让企业买方能端到端自己审 —— **先看代码，再谈数据。**

<sub>媒体报道：[PR Newswire](https://www.prnewswire.com/news-releases/oranai-raises-multi-million-dollar-angel-funding-to-lead-ai-content-marketing-through-its-ai-agent-photog-302548911.html) · [亿邦动力](https://www.ebrun.com/20250520/579947.shtml) · [新浪科技](https://finance.sina.com.cn/tech/roll/2024-11-26/doc-incxkhus4289659.shtml) · [腾讯新闻](https://news.qq.com/rain/a/20250714A07JHO00) · [DoNews](https://www.donews.com/news/detail/5/3670706.html)</sub>

---

## 它能解决什么

三个传统工具各解一点、但 Oransim 一套搞定的 campaign 决策：

### 1. 上线前 · 算账
> *"我有 4 个创意视频 × 3 套 KOL 组合 × 2 个预算档，哪个组合 ROI 最高？"*

传统做法：A/B 实际测 2 周，烧 ¥50 万才知道。**Oransim**：60 秒仿真、¥0 成本，24 种组合按 P35/P65 区间排序，挑最好的 3 个再真测。

### 2. 投放中 · 改策略
> *"第 3 天 CTR 没达标。能换掉 2 个 KOL、把预算给另外 3 个吗？ROI 会变多少？"*

传统做法：数据团队连夜搭 dashboard。**Oransim**：`do(kol=swap_A_for_B, day=3)` 反事实 rollout 30 秒出结果，给你干预后的 14 天路径差。

### 3. 复盘 · 反事实
> *"这次 campaign ROI 翻车了。当时预算给到小红书而不是抖音，会怎样？"*

传统做法：事后归因，结论含糊。**Oransim**：loadloaded 实际数据 + `do(platform_alloc={xhs: 1.0})`，在同一个 agent 群体上跑出反事实 ROI 曲线，明确知道"当时换了会怎样"。

三个决策跑在同一个引擎上。下面讲它怎么搭的、凭什么信。

---

## 为什么现有工具答不了这三个问题

每个营销智能工具都只答了一部分。没有一个能在同一套数据上答齐这三问：

| 3 个 CMO 问题 | 现有工具在做什么 | 缺什么 |
|---|---|---|
| **上线前**在 24 种 creative × KOL × 预算组合里排序 | 传统 **Marketing Mix Modeler** 拟合总收入曲线 —— 每期一个总量数字 | 不告诉你**哪个组合** —— MMM 给总量，不给 per-arm 反事实 |
| **投放中**换一个 KOL 会怎样？ | **CDP（客户数据平台）**只报已发生的 —— 点击漏斗、留存分层 | 不能在 `do()` 下向前 roll —— DMP 是观察性的、不是因果的 |
| **复盘**如果当时换了平台预算分配会怎样？ | **黑盒预测器**（AutoML / LLM "预测 ROI"）给你一个数字，没推导 | 没法 audit 推理 —— SHAP 图 ≠ 因果图 |

Oransim 就在这个缺口上：**per-arm 反事实**（上线前排序）· **时间维度的 `do()`-rollout**（投放中换策略）· **可审的因果图**（复盘归因）。一个引擎，三个决策。

---

## 凭什么信它 · 三种信号，选你 stakeholder 在意的那个

### 🔬 机制 · 自己审代码

你看的这个 OSS 仓库就是**完整的因果引擎**，不是营销 demo。git clone、在自己场景上跑、把任意一个预测追溯到 64 节点因果图里哪个 agent 决策 + 哪段 budget 曲线算出来的。不是"信我们这是 ML"—— 每个预测都能拆开看。

```bash
git clone https://github.com/OranAi-Ltd/oransim.git && cd oransim
pip install -e '.[dev]' && python -m uvicorn oransim.api:app --port 8001 &
curl http://localhost:8001/api/graph/inspect   # 因果图的 JSON 表示
```

### 📊 数据 · Enterprise 授权能拿到的

OSS 附带 2.1 万帖参考语料 —— 够验证机制，不够跑生产 campaign。Enterprise Edition 跑在持续更新的授权数据面板上，实时可探索：**[datacenter.oran.cn](https://datacenter.oran.cn/)**：

| 数据资产 | 规模 | 来源 |
|---|---|---|
| 小红书帖子 | **430 万+**，每日刷新 | 正规授权平台接口 + 自研爬虫 |
| 达人档案 | **210 万+**，覆盖 **15 个赛道** —— 美妆 · 护肤 · 穿搭 · 3C · 食饮 · 母婴 · 家居 · 汽车 · 汽车后市场 · 健身 · 理财 · 奢品 · 宠物 · 医美 · 旅行 · 含头部 + 腰部 KOL、腰部 KOC（1k-5w 粉）和长尾达人 | 平台信号 + 粉丝画像元数据 |
| 真实用户样本 | **10 万+** 小红书认证用户，按月调研 | 主动招募 |

*实时面板访问 **[datacenter.oran.cn](https://datacenter.oran.cn/)** · 授权集成邮件 [`cto@orannai.com`](mailto:cto@orannai.com?subject=Oransim%20Enterprise%20数据授权)。*

### 📚 研究 · 12 年技术谱系支撑每一层

Oransim 不是"拍脑袋 LLM"—— 每层都追溯到 2010–2024 同行评议文献：

<details>
<summary>架构 + 研究谱系（点开展开）</summary>

- **Per-arm 反事实头** —— TARNet (Shalit ICML 2017) · Dragonnet (Shi NeurIPS 2019)
- **表征平衡损失** —— HSIC (Gretton 2005) · adversarial-IPTW · BCAUSS · CaT (Melnychuk ICML 2022)
- **In-context 摊销** —— CInA (Arik & Pfister NeurIPS 2023)
- **因果神经 Hawkes 过程** —— Mei & Eisner NeurIPS 2017 + Zuo ICML 2020 + Geng NeurIPS 2022 counterfactual TPP
- **预算曲线** —— Hill 饱和 (Dubé & Manchanda 2005) + 频次疲劳 (Naik & Raman 2003)
- **SCM** —— Pearl 3 步（溯因 → 干预 → 预测），64 节点 / 117 边，含话语 + 级联 mediator (Sunstein 2017 · Bikhchandani 1992)
- **Agent 人口** —— IPF / Deming-Stephan 1940 baseline

详见 `backend/oransim/{world_model,diffusion,causal}/` —— 每个文件内嵌 citations。
</details>

---

## 🚀 一分钟上手

```bash
# 1. 克隆 + 安装
git clone https://github.com/OranAi-Ltd/oransim.git
cd oransim
pip install -e '.[dev]'

# 2. 启动后端（mock 模式 —— 不需要 API key）
LLM_MODE=mock python -m uvicorn oransim.api:app --port 8001 &

# 3. 启动前端
python -m http.server 8090 --directory frontend

# 4. 浏览器打开 http://localhost:8090 → 点 "⚡ 极速" → "🚀 预测"
```

> 📌 **你现在跑的是什么数据** —— 一分钟上手流程消费的是仓内 `data/synthetic/`（2k 场景 / 500 notes / 100 事件流）+ `data/models/world_model_demo.pkl`（合成语料上训练的 LightGBM）。这是 **按公开报告均值校准的演示数据集** —— 可复现、能跑通全链路，但**不是真实流量**。想把自己的数据（CSV / JSONL / OpenAPI / 自建 DB）接进来，跳到 [📦 数据层](#-数据层--默认合成--自接真实数据) 章节。

Mock 模式走模板，没 LLM 调用——能跑通但 soul persona / 群聊 / 评论区辩论 / LLM 校准全部退化。**切真 LLM：**

```bash
LLM_MODE=api \
LLM_API_KEY=sk-xxxxx \
LLM_MODEL=gpt-5.4 \
python -m uvicorn oransim.api:app --port 8001 &
```

`LLM_PROVIDER` 选原生格式，默认 `openai`（也覆盖 DeepSeek / vLLM / 任何 OpenAI-compat 网关）：

<details>
<summary>各 provider 推荐配置（点开展开）</summary>

| `LLM_PROVIDER` | `LLM_BASE_URL` | `LLM_MODEL` 示例 | 关键 env |
|---|---|---|---|
| `openai`（默认） | `https://api.openai.com/v1` | `gpt-5.4` · `gpt-4o-mini` | `OPENAI_API_KEY` 或 `LLM_API_KEY` |
| `openai`（DeepSeek） | `https://api.deepseek.com/v1` | `deepseek-chat` | `LLM_API_KEY` |
| `openai`（本地 vLLM） | `http://localhost:8000/v1` | 任意已挂载的模型 | `LLM_API_KEY=local` |
| `anthropic` | 默认官方 | `claude-sonnet-4-6` | `ANTHROPIC_API_KEY` 或 `LLM_API_KEY` |
| `gemini` | 默认官方 | `gemini-2.5-pro` · `gemini-2.5-flash` | `GEMINI_API_KEY` / `GOOGLE_API_KEY` / `LLM_API_KEY` |
| `qwen` | `https://dashscope.aliyuncs.com/api/v1`（默认） | `qwen-plus` · `qwen-turbo` | `DASHSCOPE_API_KEY` / `QWEN_API_KEY` / `LLM_API_KEY` |

完整参考：[`.env.example`](.env.example)；重试 / 降级 fallback 细节见 [`docs/zh/quickstart.md`](docs/zh/quickstart.md)。

</details>

前端检测到后端还是 mock / 没 key 时，顶部会弹一条黄色 banner 贴启动命令 · 点 ✕ 本会话不再显示。

> **现在能跑到什么程度 · 真实 vs aspirational**
> - ✅ **今天就能跑** —— 完整后端（`POST /api/predict` · `/api/adapters` · `/api/sandbox/*`，api.py 已从 1730 行拆成 `api_routers/` 8 个子 router）· 完整前端（hero · 9 tab · 级联动画 · 模块化 `js/*.js`）· 预训 LightGBM quantile baseline pkl · 5 个 platform adapter（XHS v1 legacy + TikTok agent-level 带 FYP 冷启 RL + IG / YouTube Shorts / Douyin MVP）· learned amortized abduction（纯 numpy MLP q(U|O)）· 多 LLM provider（OpenAI-compat · Anthropic · Gemini · Qwen）
> - 🟡 **代码已 ship，权重待发** —— 因果 Transformer 世界模型 + 因果神经 Hawkes 扩散模型 —— 架构 + 训练 loop + 推理 + thinning 采样全部 ship；预训权重随 OrancBench v0.5 发布
> - 📋 **仅路线图** —— Twitter / Bilibili / LinkedIn adapter · 多模态 embedder（当前只 image/video/audio stub）· Ray 集群 · hosted demo

---

## 🎬 实际效果

<table>
<tr>
<td width="50%" valign="top">

**三栏工作界面** —— 左：素材 + 预算 + 反事实滑块 · 中：KPI / Agent 人口池 / AI 群聊 tab（「更多 ›」下拉藏着 Hawkes / SCM / CATE / Schema 等深度视图）· 右：逐 persona 的 LLM 反应。

<img src="assets/screenshots/main-three-col.png" alt="三栏预测界面" width="100%"/>

</td>
<td width="50%" valign="top">

**agent 网络中的意见传播** —— 粘入广告文案，观察四色意见波（绿=点击 / 紫=强购意 / 红=跳过 / 蓝=好奇）从 KOL 种子向外扩散，级联感染粉丝。

<img src="assets/screenshots/society-100m.png" alt="agent 网络中的意见传播" width="100%"/>

</td>
</tr>
</table>

---

## 📦 数据层 · 默认合成 · 自接真实数据

Oransim 把**框架**（引擎：世界模型、SCM、Hawkes、soul、平台）和**数据**（在里面流的内容）解耦。OSS 仓库自带一份小规模合成数据让全链路开箱即用；每一条数据路径都可以被你自己的真实数据源替换。

### 仓里默认带了什么

| 文件 | 是什么 | 用在哪 |
|---|---|---|
| `data/synthetic/notes_v3.json` | 500 条合成 notes · 10 个 niche | caption / tag / 粉丝 / 互动率先验 |
| `data/synthetic/scenarios_v0_1.jsonl` | 2k 合成场景 · 虚构投放 | 世界模型训练 + held-out 评估 |
| `data/synthetic/event_streams_v0_1.jsonl` | 100 条合成 Hawkes 事件流 | 扩散预测器拟合 |
| `data/synthetic/niche_priors_calibrated.json` | 按 niche 的 CTR / CVR 先验均值 | 世界模型无信号时的兜底先验 |
| `data/models/world_model_demo.pkl` | LightGBM quantile baseline（约 3 MB） | 预训权重 —— `backend/scripts/gen_synthetic_data.py` 可重训 |
| `data/niches.json` | **Niche 注册表**（10 个条目） | niche key / 中文名 / CTR 先验 / 同义词的单一数据源 |

> ⚠️ **这是演示数据，不是真相。** 合成数据生成器按公开行业报告的均值（CTR / 互动率范围引自广泛引用的行业白皮书）校准，但**不反映**任何特定平台的真实流量、也不反映你的具体受众。要拿 Oransim 做投放决策，你需要 (a) 通过 `DataProvider` 接你自己的数据（见下），或 (b) Enterprise Edition 的**生产验证过的真实面板数据** —— 详见 [Enterprise](#-oranai-enterprise-edition)。

### 把你自己的数据接进来 · 三种路径

Oransim 的 `DataProvider` 接口位于 `oransim/platforms/providers/`。按你数据所在的地方选：

| Provider | 适用场景 | 契约 | 参考 |
|---|---|---|---|
| `CSVProvider` | BI / 数据仓库批量导出 | 每张表一个 CSV（`notes.csv` / `kols.csv`） | [`docs/zh/platforms/writing-a-provider.md`](docs/zh/platforms/writing-a-provider.md)（若无则看英文版） |
| `JSONLProvider` | 流式事件（Kafka 落地成文件） | 每行一个 JSON object | 同上 |
| `OpenAPIProvider` | 实时 REST / GraphQL | 实现 4 个读接口 | 同上 |
| *自己实现* | PostgreSQL / ClickHouse / Snowflake / BigQuery | 继承 `DataProvider` 接口 | 同上 |

**你的数据源至少要暴露这些字段**：

```yaml
notes:
  - note_id, caption, niche, platform, publish_time,
    author_fans_count, read_count, like_count, collection_count, comment_count
kols:
  - anchor_id, nick, niche, platform, fan_count,
    interaction_rate, ad_price_cny
```

字段名可以通过 `provider.field_map` 重命名；完整 schema 在 [`writing-a-provider.md`](docs/en/platforms/writing-a-provider.md) 里。

### 新增一个 niche

如果你的数据覆盖了 10 个默认 niche 之外的赛道（比如汽车、医疗、潮玩），**只需要编辑 `data/niches.json`**，每个 niche 加一个条目：

```json
{
  "key": "auto",
  "zh": "汽车",
  "en": "Automotive",
  "synonyms": ["新能源车", "试驾", "特斯拉", "SUV"],
  "ctr_prior": {"mu": 0.024, "sigma": 0.010, "n": 860},
  "bias_caption": "汽车 试驾 新能源车 改装",
  "female_ratio": 30
}
```

就这一处修改。注册表在 import 时由 `oransim.config.niches` 加载，所有 niche 相关组件（KOL 库、caption→category 检测、CTR 先验、结构化 schema 输出、soul prompt 渲染）都从注册表读——没有散落在各处的硬编码表要去改。不想改仓内文件，用 `ORAN_NICHES_PATH=/srv/my_niches.json` 指向你自己的 JSON 即可。

### 怎么看现在跑的是 demo 还是真数据

前端会持续显示提示条，出现以下任一条件时闪黄：
- `LLM_MODE=mock`（没设 LLM key）—— LLM 回退到模板
- 没注册自定义 `DataProvider` —— 读 `data/synthetic/`

两边都解除后条消失。`GET /api/health` 的 `data_source` 字段也给 observability 用。

---

## 🏗️ 架构

<div align="center">
<img src="assets/architecture.svg" alt="Oransim 架构图" width="100%"/>
</div>

一次典型预测链路：**素材 + 预算** → **PlatformAdapter**（经可插拔 **DataProvider** 取数据）→ **世界模型**（事实 + 反事实预测）+ **Agent 层**（POP_SIZE-scalable IPF + LLM 人格）→ **因果引擎**（64 节点因果图 + `do()` 反事实）→ **扩散**（14 天干预感知 rollout）→ **预测 JSON**（14-19 个 schema）。

**默认走哪条 / 研究栈怎么开：**

| 位置 | 开箱默认 | 研究栈（opt-in） |
|---|---|---|
| 世界模型 | LightGBM 量化 baseline（`data/models/world_model_demo.pkl`）+ 手写结构化公式 | `CausalTransformerWorldModel`（CaT / TARNet / Dragonnet / CInA）— 本地训或 `POST /api/v2/world_model/predict?model=causal_transformer` 切换 |
| 扩散 | 参数化指数核 Hawkes (Hawkes 1971) | `CausalNeuralHawkesProcess`（Mei & Eisner + Zuo et al. + Geng et al.）— 同样 opt-in：`POST /api/v2/diffusion/forecast?model=causal_neural_hawkes` |
| Agent | `StatisticalAgents`（向量化，CPU） | `SoulAgentPool` LLM 人格（`/api/predict` 勾 `use_llm=true`） |
| 沙盘 | 只改预算时用 Hill 饱和 + 频次疲劳闭式公式快算（response 里 `mode: "fast_approx"` 标出来），滑块响应快；改创意 / alloc / KOL 触发真实重跑（`mode: "counterfactual"` 或 `"full_rerun"`）。 | — |

*registry 是扩展点。默认 `/api/predict` 走 baseline 栈是因为它今天就带权重能跑；`/api/v2/*` 是训好权重后 A/B 切到研究栈的路径。两条路径共用同一套 SCM / agent / Hawkes 管道。*

两轴可扩展：
- **平台轴** —— XHS（v1 legacy 直接可跑）+ TikTok / Instagram / YouTube Shorts / Douyin（合成数据 MVP）；Twitter / Bilibili / LinkedIn 在路线图
- **数据轴** —— 每平台多数据源插件（Synthetic / CSV / JSON / OpenAPI / 自定义）

完整设计见 [`docs/zh/architecture.md`](docs/zh/architecture.md)。

---

## 🌐 平台 Adapter 矩阵

| 平台                 | 区域      | 状态    | 数据源                                | 世界模型              | 里程碑 |
|----------------------|-----------|---------|---------------------------------------|-----------------------|--------|
| 🔴 小红书 / XHS      | 大中华区  | ✅ v1   | Synthetic / CSV / JSON / OpenAPI    | 因果 Transformer + LightGBM baseline | — |
| ⚫ TikTok            | 全球      | 🟢 MVP  | Synthetic                            | LightGBM baseline     | v0.5（接真 panel） |
| 🟣 Instagram Reels   | 全球      | 🟢 MVP  | Synthetic                            | LightGBM baseline     | v0.5（接真 panel） |
| 🔴 YouTube Shorts    | 全球      | 🟢 MVP  | Synthetic                            | LightGBM baseline     | v0.5（接真 panel） |
| 🔵 抖音 / Douyin     | 大中华区  | 🟢 MVP  | Synthetic                            | LightGBM baseline     | v0.5（接真 panel） |
| ⚪ Twitter / X       | 全球      | 📋 规划 | —                                    | —                     | v0.5 |
| 📺 Bilibili          | 大中华区  | 📋 规划 | —                                    | —                     | v1.0 |
| ✒️ LinkedIn          | 全球      | 📋 规划 | —                                    | —                     | v1.0 |

**想要其他平台？** 提 [Adapter Request](https://github.com/OranAi-Ltd/oransim/issues/new?template=adapter_request.yml) —— 我们根据社区需求优先级排序。

---

## 📊 输出 Schema（14-19 个）

一次 `/api/predict` 调用返回下列 schema：

1. **total_kpis** —— 总曝光 / 点击 / 转化 / 成本 / 收入 / CTR / CVR / ROI（P35/P50/P65 区间）
2. **per_platform** —— 各平台 KPI 分解
3. **per_kol** —— KOL 层面归因
4. **diffusion_curve** —— 14 天日维度曝光/互动预测（因果神经 Hawkes 主预测器，参数化 Hawkes 作为 baseline）
5. **cate** —— 条件平均处理效应（按 agent 人口学切片）
6. **counterfactual** —— 反事实分支：换素材/加预算/换 KOL 的对比
7. **soul_feedback** —— 10 个 LLM 人格的自然语言反馈
8. **group_chat** —— 群聊动态模拟（Sunstein 2017 群体极化）
9. **discourse** —— 二次传播 mediator 影响估计
10. **final_report** —— LLM 生成的执行摘要
11. **verdict** —— 一句话决策建议（放行/优化/毙掉）
12. **kol_optimizer** —— 目标下的最优 KOL 组合
13. **kol_content_match** —— 素材 × KOL 匹配打分
14. **tag_lift** —— tag/定向选择的增量贡献
15. **mediator_impact** —— 从 discourse/group_chat 到漏斗的路径分析
16. **brand_memory** —— 纵向品牌偏好更新
17. **sandbox_snapshot** —— 会话快照，支持"撤销/重做"
18. **audit_trace** —— 可解释性 —— 哪些 agent、哪些路径、哪些权重
19. **benchmark** —— OrancBench 比对分数

JSON schema 定义见 [`docs/zh/schemas/`](docs/zh/schemas/)。

---

## 🧠 技术细节

<details id="causal-graph">
<summary><b>因果图</b> —— 64 节点 · 117 边</summary>

图是由领域专家手工设计的，覆盖营销漏斗从 曝光 → 认知 → 考虑 → 转化 → 复购 → 品牌记忆，包含群体话语（Sunstein 2017）和信息级联（Bikhchandani et al. 1992）的 mediator。

图里含长周期反馈回路（例如 `repeat_purchase → brand_equity → ecpm_bid → 下一轮 impression_dist`）。这是**故意的**——反映真实营销物理，不是建模瑕疵。严格 Pearl 式 abduction 在 cycle 上没定义；我们的 `do()` 求值用 Bongers 等 2021 的 cyclic-SCM 推广（[Foundations of Structural Causal Models with Cycles and Latent Variables](https://arxiv.org/abs/1611.06221)），把 25 节点反馈 SCC 当作不动点求解，而不是拓扑前向传播。

代码里的 3 步走法：
1. **溯因** —— agent 层重用 baseline 的采样噪声；图层面每节点残差 frozen
2. **干预** —— 应用 `do()`（可干预节点集见 `/api/dag` 响应里的 `intervenable: true`）
3. **预测** —— 对无环 condensation 拓扑排序，每个 SCC 用数值迭代（shipped 图上实测 2–3 遍收敛）

时间展开的 DAG 投影 OSS 版已 ship — `oransim.causal.scm.dag_dict_unrolled(n_steps=K)`：原图每个节点变成 `N_t0, N_t1, ..., N_t{K-1}`，反馈边跨时间（`src_ti → dst_t{i+1}`），非反馈边在每个切片内复制。`n_steps=2` 时 shipped 图的 64 节点 + 117 边（cyclic）展开成 128 节点 + 220 边（严格 DAG · 14 条反馈边通过 DFS 回边分析自动检测）。需要严格无环的下游（真 DAG 上的 CausalDAG-Transformer attention、教科书 Pearl 三步 abduction）可以用这个展开视图。cyclic 原图 + SCC 凝缩仍是默认路径，因为节点数小、和 Transformer 7-token 输入对齐。

针对 cyclic 原图的完整 equilibrium solver 是企业版升级项；OSS 用时间展开路径提供无环替代。
</details>

<details>
<summary><b>Agent 人口池</b> —— 可配置规模（`POP_SIZE` env，默认 100k，生产可扩到百万级）的 IPF 校准虚拟消费者</summary>

通过迭代比例拟合（IPF / Deming-Stephan 1940）对齐真实中国人口学分布（年龄 × 性别 × 地域 × 收入 × 平台）。每个 agent 带：
- 人口学 + 心理画像
- 平台专属互动先验
- 品类/niche 亲和向量
- 时段活跃曲线
- 社交图 embedding
</details>

<details>
<summary><b>灵魂 Agent</b> —— 1 万个 LLM 人格给定性反馈</summary>

每个场景取最显著的 top-K agent（`SOUL_POOL_N` 可配，默认 100 演示，Enterprise Edition 用 Ray 扩）升级为 LLM 驱动的人格，默认模型 `gpt-5.4`。每个人格：
- 从人口学向量生成 persona card
- 对素材给出反应 / 情绪 / 意图
- 可选加入群聊模拟（Sunstein 2017 群体极化）
- 二次传播信号反哺因果图

**两种模式，权衡讲清楚**：

- **模板模式**（`use_llm=False`，默认）—— 点击决策是统计层 `click_prob` 的 Bernoulli 抽样（垂类匹配时 +40%）；persona 配上与决策一致的模板 ``reason`` / ``comment`` / ``feel``。零 LLM 成本，给定 seed 可复现，用于 CATE / ROI 数值可复现场景。
- **LLM 决策模式**（`use_llm=True`，Park et al. 2023 Generative Agents 风格）—— 真实 LLM 拿到完整 persona card + 素材 + KOL 上下文，返回结构化 JSON（`will_click` / `reason` / `comment` / `feel` / `purchase_intent_7d`）。**LLM 的 ``will_click`` 就是 agent 的决策**（不被 Bernoulli 覆盖）；统计层 `click_prob` 作为 prompt 里的先验供 LLM 参考。响应打 `source: "llm"` 标签。权衡：每个 persona 带非确定性；需要严格复现时留模板模式或设 `LLM_TEMPERATURE=0`。

成本控制：
- 请求去重（leader/follower 合并同 key 请求）
- Persona card 缓存
- 可配 `SOUL_POOL_N`
</details>

<details id="causal-transformer-world-model">
<summary><b>因果 Transformer 世界模型</b> —— 主模型（研究级）</summary>

一个 6 层 × 256-dim 的因果 Transformer，吃异构 campaign 特征，输出每个漏斗 KPI 的三个分位数（P35/P50/P65）。架构结合近年因果 Transformer 文献：

- **Token 类型分解**（CaT, Melnychuk et al. ICML 2022）—— 输入分为 *Covariate*（平台、人口学、时段）· *Treatment*（素材 embedding、预算、KOL）· *Outcome*（KPI）三类 token，各自带独立 type embedding
- **DAG-aware 注意力**（CausalDAG-Transformer）—— 注意力 mask 从 64 节点因果图派生，每个 token 只能 attend 到拓扑祖先；每个 head 学一个 bias 门控。图有长周期反馈回路（见[§因果图](#causal-graph)），所以祖先关系定义在 **SCC 凝缩（condensation）** 之上：反馈 SCC 内节点互为祖先，SCC 之间用标准 DAG 祖先关系（Bongers 2021 §3.2）。参考实现在 `CausalTransformerWorldModel.set_dag_from_edges()`，`dag_attention_bias=True` 可以切开；OSS 版默认走 LightGBM baseline 路径，**接入 DAG 注意力的预训练 CT 权重随企业版发布**（见[§企业版](#enterprise)）。
- **Per-arm 反事实头**（TARNet, Shalit et al. ICML 2017 / Dragonnet, Shi et al. NeurIPS 2019）—— 每个离散 treatment arm 一个分位数 head，单次 forward 同时算 `predict_factual` 和 `predict_counterfactual(do(T=t'))`
- **表征平衡正则**（BCAUSS + CaT）—— HSIC（Gretton et al. 2005）或对抗 IPTW loss 把学到的表征和 treatment 分配解耦，降低反事实偏差
- **In-context 摊销**（CInA, Arik & Pfister NeurIPS 2023，可选）—— 模型可以条件于一组历史 campaign 做 amortized zero-shot 因果推断

核心类：`oransim.world_model.CausalTransformerWorldModel`。v0.2.0-alpha 已含完整训练 loop、反事实 rollout、save/load；预训权重随 OrancBench v0.5 发布。

```python
from oransim.world_model import get_world_model, CausalTransformerWMConfig

wm = get_world_model("causal_transformer", config=CausalTransformerWMConfig(
    dag_attention_bias=True,
    balancing_loss="hsic",
    use_counterfactual_head=True,
))
pred = wm.predict(features)                         # 事实预测
cf = wm.counterfactual(features, arm_idx=2)         # do(T = arm 2) 反事实
```

*需要* `pip install 'oransim[ml]'`（装 PyTorch）。torch 不可用时优雅降级到 LightGBM baseline。
</details>

<details>
<summary><b>通用 Embedding Bus (UEB)</b> —— 现在只做文本，v0.5 接多模态</summary>

所有数据源（素材文案、KOL 个签、用户评论、粉丝画像表格、平台事件流）都走统一的 `Embedder` ABC，输出固定维度向量。下游模块（世界模型 / agent / causal 层）从来见不到 modality 特定代码 —— registry 本身就是 modality-generic。

**v0.2 已 ship**：
- `RealTextEmbedder` —— OpenAI 兼容的 `text-embedding-3-small`，复用 soul_llm 的同一个网关（一个 key 搞定）。API 不可用时自动降级到确定性 hash embedder。
- `TabularEmbedder` · `CategoricalEmbedder` · `TimeSeriesEmbedder` · `GeoEmbedder` · `EventEmbedder` —— 非学习 baseline。

**v0.5 留的桩**（调用会 raise `NotImplementedError` 指向 ROADMAP.md#v05）：
- `ImageEmbedderStub` —— 计划 backend：CLIP / Qwen-VL / SigLIP / ImageBind
- `VideoEmbedderStub` —— 计划 backend：I-JEPA v2 / TimeSformer / VideoMAE v2 / Qwen-VL 视频模式
- `AudioEmbedderStub` —— 计划 backend：Whisper-v3 encoder / CLAP / AudioMAE

接入真实实现是一个 ~50 行的 `Embedder` 子类，下游零改动。详见 `backend/oransim/runtime/embedding_bus.py`。

</details>

<details>
<summary><b>LightGBM 分位数世界模型</b> —— 快速 baseline</summary>

每个 KPI 3 个分位数回归器（P35 / P50 / P65）。亚毫秒推理、无 GPU 需求。参考：Ke et al. 2017（LightGBM）、Koenker 2005（分位数回归）。

**shipped pkl**（`data/models/world_model_demo.pkl` · `feature_version: demo_v2` · ~3 MB）吃 **23 维特征**：7 标量（`platform_id` / `niche_idx` / `budget` / `budget_bucket` / `kol_tier_idx` / `kol_fan_count` / `kol_engagement_rate`）+ 16 维 PCA 降维的 text embedding。Embedding 输入是每个场景一条确定性 caption（`"春季 {niche} 新品种草 · {tier} KOL · {budget_bucket}"`），过 `RealTextEmbedder` 拿到 embedding —— 和 UEB / soul agent persona 匹配 / `kol_content_match` / `search_elasticity` 用的是同一个 embedder。设了 `OPENAI_API_KEY` 就打 `text-embedding-3-small`；没 key 就落到 SHA-256 哈希 fallback embedder（确定性），训练/推理都能 offline 复现。PCA 分量存在 pkl 里，推理时走 `POST /api/v2/world_model/predict?model=lightgbm_quantile` 自动应用。2000 条合成场景里 200 条留出集 R²：impressions 0.88 · clicks 0.79 · conversions 0.71 · revenue 0.75。

Causal Transformer 路径原生吃完整维度的 creative embedding（不 PCA），等 OrancBench v0.5 权重发布就直接能用；当前这个 demo LightGBM pkl 是 CPU-only fallback。

```python
wm = get_world_model("lightgbm_quantile")
```
</details>

<details>
<summary><b>预算模型</b> —— Hill 饱和 + 频次疲劳</summary>

不是简单线性扩预算，而是：

$$\text{effective\_impr\_ratio}(x) = \frac{(1+K) \cdot x}{K + x}$$

Michaelis-Menten / Hill 饱和（Dubé & Manchanda 2005），叠加 CTR/CVR 上的频次疲劳（Naik & Raman 2003）：

$$\text{ctr\_decay}(r) = \max(0.5, 1.0 - 0.08 \cdot \max(0, \log_2 r))$$

捕捉到了：边际递减、最优预算点、真实投放曲线。
</details>

<details id="causal-neural-hawkes-process">
<summary><b>因果神经 Hawkes 过程</b> —— 主扩散预测器</summary>

Transformer 参数化的神经时序点过程，预测 14 天级联互动，第一等支持 `do()` 干预下的反事实 rollout。

架构参考：

- **Mei & Eisner (NeurIPS 2017)** —— *The Neural Hawkes Process* —— 连续时间神经强度函数，领域奠基作
- **Zuo et al. (ICML 2020)** —— *Transformer Hawkes Process* —— 把原版 CT-LSTM 换成 self-attention encoder；本实现的架构骨架
- **Shchur et al. (ICLR 2020)** —— *Intensity-Free Learning of TPPs* —— closed-form inter-event-time head，快采样
- **Chen et al. (ICLR 2021)** —— *Neural Spatio-Temporal Point Processes* —— log-likelihood compensator 的 Monte Carlo 估计
- **Geng et al. (NeurIPS 2022)** —— *Counterfactual Temporal Point Processes* —— 带标记的点过程的干预语义
- **Noorbakhsh & Rodriguez (2022)** —— *Counterfactual Temporal Point Processes* —— 事件流上 `do()` 查询的形式化

显式区分 treatment/control 事件类型（`organic` vs `paid_boost`）+ 干预感知的强度 decoder，支持「假如第 3 天停止加热会怎样」这类查询，走反事实 rollout loop。

核心类：`oransim.diffusion.CausalNeuralHawkesProcess`。v0.2.0-alpha 已含完整架构 + 训练 loop（NLL + MC compensator）+ 采样器（Ogata thinning）+ 反事实 rollout；预训权重随 OrancBench v0.5 发布。

```python
from oransim.diffusion import get_diffusion_model

nh = get_diffusion_model("causal_neural_hawkes")
factual = nh.forecast(seed_events=[(0, "impression"), (12, "like")])
cf = nh.counterfactual_forecast(
    seed_events,
    intervention={"mute_at_min": 4320}  # 3 天后停止加热
)
```

*需要* `pip install 'oransim[ml]'`。
</details>

<details>
<summary><b>参数化 Hawkes</b> —— 经典 baseline</summary>

指数核的多元 Hawkes 过程（Hawkes 1971）。闭式强度和对数似然；Ogata (1981) thinning 采样器。零依赖 fallback，也是 OrancBench 上因果神经 Hawkes 的对照。

```python
ph = get_diffusion_model("parametric_hawkes")
```
</details>

<details>
<summary><b>沙盘</b> —— 增量重算支持"如果换做法"</summary>

场景会话保留状态，用户可以迭代：「预算从 10 万改成 15 万，ROI 怎么变？」。只有预算变时不重跑全 agent 模拟；agent 池缓存复用；反事实评估用 union 语义在覆盖/未覆盖人群上做 CATE。
</details>

---

## 📈 性能

Phase 1 基线在 **10 万条合成数据**上训练 —— 详见 [`data/models/data_card.md`](data/models/data_card.md)。

| 指标 | R²（合成数据） | Baseline（线性） | 说明 |
|------|---------------|------------------|------|
| `second_wave_click`     | 0.30 | 0.18 | PRS quantile 中位数 |
| `first_wave_conversion` | 0.33 | 0.21 | PRS quantile 中位数 |
| `cascade_lift`          | 0.39 | 0.25 | 二次传播 mediator |
| `roi_point_estimate`    | 0.33 | 0.19 | 单发回归 |
| `retention_7d`          | 0.29 | 0.17 | 纵向 |

> ⚠️ **可复现性声明** —— 上面数字基于合成数据，真实表现依赖：（1）你选的 DataProvider 数据质量；（2）平台匹配度；（3）垂类行业。**OranAI 付费版**在真实自有数据上训练，效果另发（NDA 下）。

完整评估协议见 [`docs/zh/benchmarks/`](docs/zh/benchmarks/)。

---

## 🗺️ 路线图精选

完整路线见 [ROADMAP.md](ROADMAP.md)，分三个时间 horizon × 八个主题。精选：

**v0.2（2026 Q3）—— 预训权重发布**
- 📦 因果 Transformer + 因果神经 Hawkes 在 100k 合成数据上训好的 checkpoint
- TikTok + Douyin adapter MVP
- Docker Compose · MkDocs · CI

**v0.5（2026 Q4 – 2027 Q1）**
- 🎯 **跨平台迁移学习** —— XHS 预训 → TikTok fine-tune
- ✅ **多 LLM 原生格式** —— Anthropic Messages / Gemini / Qwen DashScope 已在 v0.2 落地；Bedrock Converse + 原生流式留在路线图
- 🎯 **10k 灵魂 Agent 跑 Ray 集群**
- ✅ Instagram / YouTube Shorts / Douyin adapter MVP

**v1.0+（2027）**
- 🎯 **因果基础模型 Causal Foundation Model** —— 千万级跨行业 campaign 预训练
- 🎯 **闭环 AI 投放优化** —— 带安全约束的实时 RL
- 🎯 **差分隐私 + 联邦学习** —— 品牌数据不出私域前提下训练
- 15+ 平台 · 多模态素材理解 · 垂类 sub-benchmark

---

## 🏢 OranAI Enterprise Edition

你看的这个 OSS 是**因果引擎**。两版跑的是同一套 Apache-2.0 代码，下面的差异横跨 **8 个维度**：数据 · 预训权重 · 算法 · 学习闭环 · 治理 · 集成 · 团队产品 · 运行时。先审本仓的引擎，再授权生产栈。

> **💼 商务联系** —— [`cto@orannai.com`](mailto:cto@orannai.com?subject=Oransim%20商务咨询) · 报价 · 数据授权 · 试点 · 私有化部署 · 24h 内回复 · 或先上实时面板 **[datacenter.oran.cn](https://datacenter.oran.cn/)** 看数据。

### 能力对照

#### 📊 Data · 真实数据面板

| | Oransim OSS | OranAI Enterprise |
|---|---|---|
| **数据面板** | 2.1 万条 demo 小红书帖 + 3 千 KOL | **430 万+ 帖 · 210 万+ 达人（KOL + KOC + 长尾）· 10 万+ 调研用户样本**，每日刷新 · 实时面板 [datacenter.oran.cn](https://datacenter.oran.cn/) `[licensed platform APIs · ClickHouse]` |
| **垂类校准** | 通用先验 | **10+ 垂类**各自校准 —— 美妆 · 3C · 汽车 · 奢品 · 医美 · … `[per-vertical fan_profile pkl + CPM–conversion 曲线拟合]` |
| **竞品面板** | — | 竞品 KOL roster + 历史 CPM / CVR 实盘数据 `[公开信息披露 + 第三方授权]` |

#### 🧠 Models · 预训练权重

| | Oransim OSS | OranAI Enterprise |
|---|---|---|
| **World-model 权重** | 3 个模型都挂 `pretrained_url: "coming_soon"` · 默认回落 LightGBM baseline | **预训 CausalTransformer + CausalNeuralHawkes** · DAG-attention 打开 `[1000 万+ 真实曝光训练 · DAG mask 由 64 节点 SCM 派生]` |
| **LLM 灵魂 agent** | 文本 LLM · 自带 API key | 全多模态 —— 读真素材（图 / 视频 / 音频） `[proprietary 多模态 backbone · 细节 under NDA]` |
| **客户专属微调** | 共享通用 baseline | 用**客户真实 campaign 数据**微调 · 每月增量更新 |

#### 🧮 Algorithms · 求解器与后验

| | Oransim OSS | OranAI Enterprise |
|---|---|---|
| **反事实后验** | sample-reuse + 闭式 Bayesian shrink + 纯 numpy MLP amortizer | **Normalizing-flow learned posterior** · cyclic 图上正规的 Pearl Step-1 abduction `[sbi NPE / SNPE]` |
| **Cyclic SCM equilibrium** | 时间展开 DAG 近似 + 线性 SCC 的 Banach fixed-point（需 ρ < 1） | **非线性 equilibrium solver** · 任意 cyclic SCM 带收缩性保证 `[Bongers 2021 §5 + damped Picard + spectral-radius monitoring]` |
| **合成人口** | IPF 边际匹配（1-way marginal → 8 维 joint · 忽略 pairwise） | **Bayesian-net / diffusion joint 合成器** · 保留 pairwise + higher-order 结构 `[bnlearn · TabDDPM · 二者在 OSS 中返回 HTTP 501]` |
| **KOL 匹配** | 启发式 cosine（creative embed × KOL 兴趣向量） | **Learned cross-attention encoder** · creative token × KOL-persona token `[transformer cross-attention · 真 CPM-conversion label 训出来]` |
| **标签 / 趋势抽取** | jieba 分词 · 2.1 万合成 notes（静态） | **Real-panel 索引** · 日级从实盘 feed 刷新 `[Kafka → ClickHouse]` |

#### 🔁 Learning loop · 学习闭环

| | Oransim OSS | OranAI Enterprise |
|---|---|---|
| **实盘回流训练** | 静态模型 · 手工重训 | 客户 campaign 跑完 · 实际 KPI 自动回流训练集 |
| **跨 campaign 品牌记忆** | 仅单次请求记忆 | 12 个月连续品牌资产追踪 · 避免重复打同一批人群 |

#### 🧭 Governance · 治理与审计

| | Oransim OSS | OranAI Enterprise |
|---|---|---|
| **审计链路** | 本地 log | 每次预测防篡改签名审计链（input + 模型版本 + 数据快照 · 可完整回放） |
| **审批流** | — | 策略 → 预算 → 投放多级审批 |
| **回滚 / 版本控制** | — | 模型版本 + 数据版本 + 投放版本绑定 · 一键回滚 |
| **合规** | — | SOC 2 / ISO 27001 合规路径 · GDPR · 中国《个人信息保护法》 |

#### 🔗 Integrations · 集成

| | Oransim OSS | OranAI Enterprise |
|---|---|---|
| **Martech 连接器** | — | 巨量引擎 / 磁力引擎 / 小红书千帆 / 腾讯广告 / Google Ads / Meta Ads · 官方接入 |
| **CRM / CDP 双向同步** | — | Salesforce · SAP CDP · Adobe AEP · 客户自建 CDP |
| **SSO / RBAC** | — | SAML 2.0 · OIDC · 角色权限 |

#### 👥 Team product · 团队产品

| | Oransim OSS | OranAI Enterprise |
|---|---|---|
| **多租户隔离** | 单租户 · 本地 | 严格租户隔离 · 竞品数据物理隔离 |
| **协作** | CLI | 策划 / 采买 / 审批多角色流程 · 飞书 / Slack webhook |
| **场景库** | 无持久化 | 场景目录 + 决策链可追溯 |

#### ⚙️ Runtime · 规模与并发

| | Oransim OSS | OranAI Enterprise |
|---|---|---|
| **Agent runtime** | 单进程 Python · 10 万 agent（`SOUL_POOL_N ≤ 1000` LLM persona） | **Ray 分布式 actor pool** · 100 万+ agent · 1 万+ LLM persona 并行 `[Ray 2.x + vLLM 批推理]` |
| **共享 state** | 进程内单例 + 多 worker 启动 WARNING | **Redis 共享 state** · sandbox / 品牌记忆 / UEB 跨 worker 一致 `[Redis 7 + asyncio client]` |

#### 🎧 Managed service · 托管陪跑

| | Oransim OSS | OranAI Enterprise |
|---|---|---|
| **部署形态** | 本地 / 你自己的云 | 托管 · 私有化 · 混合 · 99.9% SLA · 秒级响应 · 全球加速 |
| **上线支持** | 自服务文档 | 白手套 —— 定制 adapter · 集成 · 培训 |
| **模型更新** | 社区节奏 | 托管式 —— 平台演进时零停机刷新 |

### 典型试点（2 周 · ¥0 承诺）

1. **Day 1-3 · 范围对齐** —— 从你正在跑的 campaign 里选 2-3 个作为测试场景
2. **Day 4-10 · 仿真推演** —— 你提供 创意 + KOL 短名单 + 历史 KPI → 我们跑反事实仿真 → 给出排序推荐
3. **Day 11-14 · 实盘验证** —— 你执行其中一条推荐上市 → 我们对比上线前预测 vs 实际 → 出校准报告

**退出条件**：我们的上线前 P35/P65 区间**覆盖真实 KPI ≥ 80%**。不达标，试点结束，不收费。达标，再谈定价。

### 联系

所有联系 → [`cto@orannai.com`](mailto:cto@orannai.com) · 通常 24h 内回复。主题里标 tag 帮我们分流：

- **[Business]** —— 报价 · demo · 数据授权 · API 集成 · 私有化部署
- **[Pilot]** —— 预约上面那个 2 周试点
- **[Investor]** / **[Partner]** —— 投资 / 战略合作
- **[Press]** —— 媒体咨询

---

## 🤝 贡献

我们欢迎各种贡献 —— 平台 adapter、世界模型改进、文档、benchmark、翻译、bug fix。

- **先看**：[CONTRIBUTING.md](CONTRIBUTING.md)
- **Commit 签名** 按 [DCO](CONTRIBUTING.md#developer-certificate-of-origin-dco)：`git commit -s`
- **新手友好 issue**：[按标签筛选](https://github.com/OranAi-Ltd/oransim/issues?q=is%3Aissue+label%3A%22good+first+issue%22)
- **平台 adapter 请求**：[在这里提](https://github.com/OranAi-Ltd/oransim/issues/new?template=adapter_request.yml)

贡献意味着同意以 Apache-2.0 License 发布。不用签 CLA。

---

## 📚 引用

研究中使用请这样引：

```bibtex
@software{oransim2026,
  author       = {{OranAI Ltd. and Oransim contributors}},
  title        = {Oransim: Causal Simulation for Enterprise Growth Teams},
  version      = {0.2.0-alpha},
  date         = {2026-04-18},
  url          = {https://github.com/OranAi-Ltd/oransim},
  organization = {OranAI Ltd.}
}
```

`cffconvert` 兼容的元数据见 [CITATION.cff](CITATION.cff)。

---

## 📜 License

Apache License 2.0 —— 详见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。

`Copyright (c) 2026 OranAI Ltd. (橙果视界（深圳）科技有限公司) and Oransim contributors.`

第三方依赖保留各自 License。我们与小红书、字节跳动、Meta、Google 以及仓库中任何被提到的平台没有任何隶属关系。

---

## 💫 团队

由 **[OranAI Ltd.](https://oran.cn)** (橙果视界（深圳）科技有限公司) 出品。公司背景、融资、业务见上方 §[我们是谁](#我们是谁)。

### 核心维护者

**尹法空 (Fakong Yin)** · OranAI Ltd. CTO 兼核心架构师 · [`cto@orannai.com`](mailto:cto@orannai.com) · [@OranAi-Ltd](https://github.com/OranAi-Ltd)

本仓库因果引擎独立作者 —— 64 节点 Pearl SCM、per-arm 反事实 world model、因果神经 Hawkes 扩散层、Universal Embedding Bus、8 路由 FastAPI 后端、5 平台 adapter（小红书 · TikTok · 抖音 · Instagram Reels · YouTube Shorts）、LightGBM quantile baseline 训练管线、9 tab 生产前端。从营销策略 · 广告产品到因果 ML / RL / agent-based 模拟，再到后端与数据基础设施，端到端跨度在单个工程师身上罕见。

自证：`git log --author="Fakong Yin" --oneline | wc -l`。

**招聘中** —— 研究员（因果 ML · RL · agent-based 模拟）和工程师（平台 · 数据 · 基础设施）。投递 [`cto@orannai.com`](mailto:cto@orannai.com)。

贡献者名单在 [`CONTRIBUTORS.md`](CONTRIBUTORS.md)（自动生成）。

---

## ⭐ Star 历史

<a href="https://star-history.com/#OranAi-Ltd/oransim&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=OranAi-Ltd/oransim&type=Date&theme=dark" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=OranAi-Ltd/oransim&type=Date" />
    <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=OranAi-Ltd/oransim&type=Date" />
  </picture>
</a>

---

<div align="center">
在深圳用 ☕ 浇灌 · Built by <a href="https://oran.cn">OranAI</a>. Oransim 对你有用？点个 ⭐ 支持开源 —— 它是我们持续投入的动力。
</div>


## 研究代码与模型权重

网页（`frontend/` 和 `index.html`）与快速开始中的 API 运行体验版，使用合成数据和体验版 LightGBM 模型。论文实验的脚本在 `backend/scripts/`，研究模块在 `backend/oransim/`。复现命令、冻结结果和模型权重见 [实验索引](experiments/README.md)。

- [OranSim: Simulating Consumer Response to Social Media Campaigns Before Launch](https://arxiv.org/abs/2609.28388)
- *Learning Collective Dynamics with Differentiable Gaussian Representations*
