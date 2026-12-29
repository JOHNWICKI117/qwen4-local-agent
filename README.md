# Qwen4 Local Agent

[中文指南](README.zh-CN.md) · [Quick demo](#run-the-offline-demo) · [MoE benchmark](#one-less-sort-in-moe-routing) · [Attention and GDN](#attention-and-gated-deltanet) · [Strata setup](#connect-a-local-model) · [MIT license](LICENSE)

**本地千问的工具调用控制、财报长表格续读和 MoE 专家重排实验。** 可离线运行演示，无需下载模型或使用显卡。

This repository explores two costs of running Qwen4-35B-A3B locally. Long research sessions fill the prompt with tool results. Mixture-of-experts (MoE) layers spend time moving rows into and out of expert order. The [tool adapter](agent/round_budget.py) and [PyTorch routing experiment](moe/ragged_fast.py) can be tested independently.

| Experiment | Observed result | Measurement boundary |
| --- | --- | --- |
| Three batches of 57, 61 and 55 calls | 160 dispatched, 13 withheld | Strata loop with a simulated model and tools |
| 42 tool results followed by a question | 77,038 → 14,794 tokens | Synthetic history, local Qwen tokenizer and template |
| 51 financial-table rows | 157.40 → 114.02 μs | Single CPU call to fit a 1,200-character budget |
| 4,096 expert routes | 7.614 → 7.167 ms | Reduced-size MoE forward pass, one CPU thread |

The measurements cover individual components. GPU throughput, real-world answer quality, hallucination rate and end-to-end generation speed remain unmeasured. This independent project ships no model weights, tokenizer files, inference engine or private conversations.

## Run the offline demo

Use Python 3.11 or newer. The demo and output checks use only the standard library.

~~~sh
python -I -B examples/demo.py
python -I -B agent/test_result_view.py
python -I -B agent/test_call_limit.py
python -B agent/test_history_pack.py
python -I -B agent/bench_views.py
~~~

The demo runs local fake tools. It verifies the call limit and reassembles a financial table from bounded pages. The test scripts skip any Strata-specific cases until you configure a local runtime.

## Keep a research session within budget

A model may request several tools in one round. [RequestHub](agent/call_limit.py) counts individual server-side MCP calls within a single completion. Its default cap is **160**, configurable from **120 to 200** via `QWEN_TOOL_CALLS`. Failed attempts and model retries count. Internal HTTP retries and client-managed tools fall outside this counter. A follow-up gets a new budget.

1. Admit only the calls that fit. Keep each admitted call paired with its result ID.
2. [Fit each result](agent/result_view.py) to the available space. Preserve complete rows, column labels, units, source URLs and valid continuation offsets. Report a damaged response as an error.
3. Measure the rendered prompt with the host tokenizer. When space runs low, keep recent evidence and remove duplicate records. On reaching the cap, disable tool calls and request a final answer.
4. For follow-up questions, the host can call [history_pack.fit](agent/history_pack.py) before submitting the next request. Review the original source if the answer depends on omitted material.

A synthetic 200-call stress run in a 65,536-token window triggered eight compactions and left at least 22,502 tokens free in this fixture. Context overflow, timeouts and cancellation can still interrupt a real run.

### Financial evidence and local computation

- [Web reader](agent/public_reader.py) supports full-text matches, reading from an offset, table rows and same-origin attachment discovery. Use `resume_start` as the next text `start` when present. Use `next_offset` for the next page of rows or matches.
- [Calculation worker](agent/python_compute.py) accepts named operations and structured numbers. It has no general Python execution endpoint. The reverse DCF fixture retained the solved growth rate and residual in a 177-character summary of a 481-character response.
- [Output benchmark](agent/bench_views.py) checks 2,800 deterministic cases. The 7,208-character text fixture took 139.79 → 112.96 μs with a 1,200-character budget. The uncut fixture took 3.02 μs for both implementations. Measurements used Python 3.14.3, seven alternating batches of 30 calls. Pass `--baseline PATH` only for a trusted prior Python module, since the script imports it.

## One less sort in MoE routing

The [reference operator](moe/ragged.py) sorts expert assignments, performs segmented projections and sorts again to restore the original top-8 order. The [candidate](moe/ragged_fast.py) builds the inverse permutation directly and gathers rows with `index_select`.

~~~python
order = expert_ids.argsort(stable=True)
positions = torch.arange(order.numel(), dtype=order.dtype, device=order.device)
inverse = torch.empty_like(order).scatter_(0, order, positions)
restored = projected.index_select(0, inverse)
~~~

Each position occurs once in `order`, even when many tokens select the same expert. Scattering by raw expert IDs would lose repeated assignments. Restoring the top-8 order before summation preserves the reduction order.

With a CPU-capable PyTorch installation, run the following commands from the repository root.

~~~sh
python -I -B moe/test_expert_permutation.py
python -I -B moe/verify_balanced.py
python -I -B moe/test_expert_permutation.py --bench old
python -I -B moe/test_expert_permutation.py --bench new
~~~

| First implementation timed | Reference median | Candidate median | Less CPU time |
| --- | ---: | ---: | ---: |
| Reference | 7.614 ms | 7.167 ms | 5.9% |
| Candidate | 7.626 ms | 7.132 ms | 6.5% |

The fixture uses 256 experts, top-8 routing, 512 positions, input width 128 and hidden width 32. Each process alternates timing order and records 20 warm forward passes per implementation on one CPU thread. First-call results were sensitive to order. See the [full timing table](moe/expert_permutation.md).

Twelve permutation checks and six forward/backward cases compared the implementations. Three more cases compared outputs and gradients with a [direct per-token reference](moe/verify_balanced.py), with maximum observed absolute error of 2.33 × 10⁻⁹. The operator is an independent PyTorch experiment. Enabling the tool adapter leaves the native inference engine unchanged.

## Attention and Gated DeltaNet

Two additional PyTorch experiments cover attention and recurrent state. Both use synthetic inputs and the local [reference blocks](kernels/blocks.py). The tests require no model or downloaded data.

| Implementation | What changes | Offline checks |
| --- | --- | --- |
| [Tiled grouped-query attention](kernels/long_attention.py) | Reuses KV heads and recomputes a tile's causal prefix during backpropagation | 5 tests covering forward values, first derivatives, causality, input validation and layer projections |
| [Chunked Gated DeltaNet](kernels/chunk_gdn.py) | Solves a triangular system per chunk and carries the recurrent state across boundaries | 7 tests covering recurrence, gradients, dense equivalence, state handoff, precision, decay and invalid inputs |

~~~sh
python -I -B kernels/test_attention.py
python -I -B kernels/test_chunk_gdn.py
~~~

The reference blocks identify the Hugging Face Transformers Qwen4_exp architecture and source blob in their module docstring. This repository implements the operators in PyTorch.

The attention primitive accepts FP32 and FP64 with autocast disabled. Its Qwen layer wrapper supports at most 2,048 positions and omits auxiliary distillation. These checks establish agreement with the test references. They do not establish a longer context window for the deployed model. The Gated DeltaNet implementation supports optional activation checkpointing. None of the three PyTorch experiments replaces compiled Strata kernels.

## Connect a local model

The adapter targets the Strata Qwen4 control interface tested with 0.1.84. Set `QWEN_STRATA_CONTROL` to its control directory and `QWEN_TOKENIZER_DIR` to your matching tokenizer directory. Run the integration tests with the runtime's Python interpreter before launching a server.

~~~sh
python -I -B agent/test_call_limit.py
python -B agent/test_history_pack.py --strata
python -I -B agent/strata_entry.py --help
~~~

Use the [configuration example and separate environments](README.zh-CN.md) for the optional reader and calculation workers. Set `mcp.max_rounds` to match your call cap. Only opt into server tools with `"strata_mcp": true` for requests that should use them. Keep the server on loopback. Other local processes may still reach it. Web searches, SEC retrieval and package lookups send requests to third parties. Keep private data out of queries and treat downloaded content as untrusted.

## License

Original code in this repository is available under the [MIT License](LICENSE). External models, runtimes, optional libraries and retrieved documents retain their own licenses and terms.
