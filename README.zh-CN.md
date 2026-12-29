# Qwen4 Local Agent

[English](README.md) · [快速演示](examples/demo.py) · [底层算子](moe/expert_permutation.md) · [MIT 许可](LICENSE)

给本地 Qwen4-35B-A3B 配套的工具调用控制、长文档读取和 MoE 算子实验。可单独测试，无需下载模型权重。与项目无关的聊天记录、工作区工具、私人路由权重、模型文件、Strata 运行时和前端均未打包。

## 离线演示

使用 Python 3.11 或更新版本，在仓库根目录执行。无需联网、显卡或第三方库。

~~~sh
python -I -B examples/demo.py
~~~

模拟工具收到 173 次调用请求，实际执行 160 次，拦下 13 次。随后脚本把 121 行合成财报表格按每页 1,200 字符的上限分成 7 页，检查所有行的顺序、年份、单位、金额及符号是否与输入一致。

## 工具调用怎样计数

每条请求默认最多 **160 次**服务端 MCP 调用。一次模型回复里并排请求三个工具，计三次。达到额度时只保留允许执行的调用，随后关闭工具并尝试总结。模型可以提前结束。外部取消、上下文不足或推理失败仍可能中断回答。

- 通过环境变量 `QWEN_TOOL_CALLS` 选择 120 到 200 的整数，同时将原生 `mcp.max_rounds` 设为相同值。任一限制生效后即转入总结。每条新请求单独计数。
- 请求失败、参数被拒绝、模型主动重试均占用额度。单个工具内部的网络重试和客户端自行执行的操作不单独计入。并发请求之间不共用额度。
- 调用事件含 `call_index`、`max_calls`。多调用批次提前触顶时，限制事件含 `reason=call_limit`、`rounds`、`calls`、`max_calls`、`skipped_calls`。原生轮数限制另有 `max_rounds`。
- 文本输出最多 9,500 字符。网页工具预留封装空间，按 9,300 字符分页。超长表格按整行缩减，保留表头、单位、来源和可验证的继续位置。缺失字段不补造。明显损坏的结构化结果会标错。
- [单次请求压缩](agent/round_budget.py)按实际模板和分词器计算剩余空间，优先保留最近证据。仅限纯文本会话。[跨轮压缩](agent/history_pack.py)提供独立函数，需由宿主在提交历史消息前调用。压缩可能省略材料，关键数字请回看原文。

## 测试

推荐使用 Python 3.11 及以上版本。以下命令在仓库根目录执行，基础测试不需要网络或 GPU。未设置 Strata 目录时，原生集成用例会跳过。

~~~sh
python -I -B agent/test_result_view.py
python -I -B agent/test_call_limit.py
python -B agent/test_history_pack.py
~~~

用独立的虚拟环境安装对应依赖，建议把网页和计算工具分开。计算依赖文件记录本次本地测试所用版本，其他平台需选择匹配的 Python 和软件包版本。

~~~sh
python -m pip install -r agent/reader-requirements.txt
python -B -m unittest discover -s agent -p "test_financial_tables.py"
python -B -m unittest discover -s agent -p "test_filing_links.py"
python -B agent/test_reader_integration.py
~~~

~~~sh
python -m pip install -r agent/compute-requirements.txt
python -I -B agent/test_python_compute.py
~~~

中文检索依赖 OpenCC，已列入网页依赖。PDF 可选安装 PyMuPDF 1.24 或更高版本。动态渲染需要 Playwright 1.48 或更高版本及 Microsoft Edge，未安装时建议设置 `render_js=never`。网页基础模块 search_mcp.py 和 page_reader.py 来自配套的本地 web-search 工具项目。

本仓库不附第三方 SEC 网页快照，依赖这些快照的用例将跳过。合成表格用例使用 121 行、三列年份数据，检查分页、顺序、负号和单位。计算工具只接受预定义运算及结构化参数，禁止任意代码、文件路径和命令。隔离模式不能代替操作系统的权限控制。

## 接入已有的 Strata

已验证的接口为 Strata Qwen4 专用控制代码 0.1.84。在 Windows PowerShell 中将以下示例路径替换为自己的目录。请使用随该运行时配置好的解释器和与模型匹配的分词器。若签名或集成测试不兼容，请先停用此入口。

~~~powershell
$env:QWEN_STRATA_CONTROL = 'C:/example/control'
$env:QWEN_TOKENIZER_DIR = 'C:/example/tokenizer'
$env:QWEN_TOOL_CALLS = '160'
$python = "$env:QWEN_STRATA_CONTROL/python/python.exe"
& $python -I -B -X utf8 agent/test_call_limit.py
& $python -B -X utf8 agent/test_history_pack.py --strata
& $python -I -B -X utf8 agent/strata_entry.py --help
~~~

将下列字段合并进自己的引擎配置副本。每个工具的 Python 解释器和脚本须指向本机受信任的绝对路径。删除用不到的服务。网页检索、SEC 与 PyPI 查询会向相应外站发送查询内容，请勿传入敏感信息。

~~~json
{
  "mcp": {
    "max_rounds": 160,
    "timeout_s": 36,
    "start_timeout_s": 25,
    "max_result_chars": 9500,
    "image_results": false
  },
  "mcp_servers": {
    "web": {
      "command": "C:/example/reader/Scripts/python.exe",
      "args": ["-B", "-X", "utf8", "C:/example/qwen4-local-agent/agent/public_reader.py"]
    },
    "calc": {
      "command": "C:/example/compute/Scripts/python.exe",
      "args": ["-I", "-B", "-X", "utf8", "C:/example/qwen4-local-agent/agent/python_compute.py"]
    },
    "dev": {
      "command": "C:/example/control/python/python.exe",
      "args": ["-I", "-B", "-X", "utf8", "C:/example/qwen4-local-agent/agent/devtools_mcp.py"]
    }
  }
}
~~~

下列命令会启动真实推理服务并占用硬件，仅在需要时运行。客户端显式传入 `"strata_mcp": true` 才启用服务端工具。保持仅本机监听，其他本机进程也可能访问此端口。使用原来的入口和原配置副本即可停用这些扩展。

~~~powershell
& $python -I -B -X utf8 agent/strata_entry.py --engine strata --config 'C:/example/agent.json' --host 127.0.0.1 --port 8095
~~~

## 离线验证结果

2026 年 12 月 29 日使用真实 Strata 调度循环、Qwen4 分词器和聊天模板，模型与工具使用模拟输入。未进行真实生成或联网质量评测。

| 用例 | 结果 |
| --- | --- |
| 57、61、55 次请求分三批到达 | 执行 160 次，剩余 13 次未派发，进入总结 |
| 单批 138 次，设限 120 | 执行 120 次 |
| 每轮调用一次，连续 160 轮 | 执行 160 次，进入总结 |
| 主动提前结束 | 执行 23 次，无触顶事件 |
| 200 次长结果，64K 窗口 | 压缩 8 次，最少剩余 22,502 token |
| 42 次工具调用后的合成历史 | 77,038 → 14,794 token，保留测试结论与来源 |
| 计算工具 | 13 项运算、34 项拒绝、2 项格式异常通过 |

压缩器会优先完整保留反向 DCF 或 IRR 的求根结果及残差。合成反向 DCF 样例使用基期现金流 100、目标企业价值 2,000、5 年、折现率 10% 和永续增长率 3%。在 190 字符限制下，摘要从 481 字符缩为 177 字符，仍可读出原解 0.10352697997201271 和残差约 −1.59×10⁻¹²。

## 工具输出性能

在 Python 3.14.3 的 CPU 路径，使用 [bench_views.py](agent/bench_views.py) 的两个固定种子共比较 2,800 个表格、正文和列表样例。加速前后的这些序列化结果逐字相同。每组轮换先后顺序 7 轮，每轮 30 次，取每次处理的中位微秒数。

| 输入 | 输出预算 | 原版 μs | 本版 μs | 耗时变化 |
| --- | ---: | ---: | ---: | ---: |
| 3 张表共 51 行 | 1,200 | 157.40 | 114.02 | −27.6% |
| 7,208 字符正文 | 1,200 | 139.79 | 112.96 | −19.2% |
| 同一组表格无需压缩 | 9,500 | 3.02 | 3.02 | 基本持平 |

运行 `python -I -B agent/bench_views.py` 复核完整行、表头、续页位置和耗时。可加 `--baseline 路径` 指向受信任的旧版 result_view.py 进行逐字对比。该参数会导入指定的本地 Python 文件。计时范围仅为已序列化文本的处理，未包括检索、分词、推理和网络等待。

## 单独复测专家重排

[MoE 对照报告](moe/expert_permutation.md)包含环境、实现和复测命令。安装 PyTorch 后运行 `python -I -B moe/test_expert_permutation.py`。候选路径用一次逆排列写入取代第二次排序。两轮缩小维度 CPU 前向复测中位耗时下降 5.9% 和 6.5%。这个实验独立于上面的 Strata 服务，尚无证据表明真实 GPU 生成速度或回答准确率提高。

独立复核可运行 `python -I -B moe/verify_balanced.py`。此测试绕过排序，直接按位置计算参考输出与梯度。三组合成用例最大绝对误差为 2.33×10⁻⁹。

## 注意力与 Gated DeltaNet

这两个 PyTorch 实验可独立复现，不需要权重或 GPU。

- [分块分组查询注意力](kernels/long_attention.py)让一组查询头共用键值头，反向传播时按块重算所需的因果前缀。5 项测试检查了输出、梯度、因果隔离、输入和投影层。基础算子接受 FP32 与 FP64，需关闭自动混合精度。模型层包装函数最多接受 2,048 个位置，不支持辅助蒸馏。
- [分块 Gated DeltaNet](kernels/chunk_gdn.py)在块内求解三角方程组，跨块传递状态，可开启激活检查点。7 项测试覆盖逐步递推、梯度、稠密参考、状态续接和数值边界。

~~~sh
python -I -B kernels/test_attention.py
python -I -B kernels/test_chunk_gdn.py
~~~

[参考层](kernels/blocks.py)在模块开头标注了参考的 Hugging Face Transformers Qwen4_exp 架构和源码版本。结果只验证上述合成算例的一致性，未扩大线上模型的上下文窗口。三组实验均未修改 Strata 编译后的推理算子。

## 开源范围

本仓原创代码采用 [MIT 许可](LICENSE)。外部模型、推理引擎、可选依赖和获取的网页文档保留各自的许可和使用条款。未打包真实财报、个人配置、模型权重或聊天记录。
