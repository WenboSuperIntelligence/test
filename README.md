# vLLM Test Suite Mirror

[vLLM](https://github.com/vllm-project/vllm) 官方测试套件的完整镜像，用于测试资产归档、用例检索与参考。

> **这不是可独立运行的测试工程。** 测试代码依赖 `vllm` 包及其编译后的 CUDA 扩展才能 `import`，
> 本仓库只镜像了 `tests/` 目录，不含 vLLM 源码与构建脚本。

## 来源

| 项 | 值 |
| --- | --- |
| 上游仓库 | https://github.com/vllm-project/vllm |
| 分支 | `main` |
| 提交 | `b11d81e1eb9dfbba23b3a0a8a5e4473b5e4e6677` |
| 提交时间 | 2026-12-01 11:30:04 +0800 |
| 提交标题 | `[Fast Start] Support DP-shared pinned Qwen4Exp PLE tables in preload daemon (#70786)` |
| 抓取方式 | `git clone --depth 1 --filter=blob:none --sparse` 后 `git sparse-checkout set tests` |

## 规模

| 指标 | 数量 |
| --- | ---: |
| 文件总数 | 3,009 |
| Python 文件 | 2,689 |
| `test_*.py` 测试文件 | 2,287 |
| 测试函数 / 方法 | 23,796（含类继承复用） |
| 参数化展开后用例 | ≈ 96,345 |
| 使用 `@pytest.mark.parametrize` 的测试 | 7,774（32.8%） |
| 条件跳过标记（`skipif` / `skip` / `xfail`） | 1,526 / 33 / 9 |
| pytest fixture 定义 | 1,407（65 个带 `params`） |
| 体积 | 44 MB |

## 目录概览

```
tests/
├── kernels/         GPU kernel 正确性（349 文件 / 47,972 展开用例，CI 执行成本大头）
├── v1/              v1 引擎核心：调度、KV cache、前缀缓存、注意力后端
├── models/          模型结构、权重加载、多模态输入
├── entrypoints/     OpenAI 兼容 API、协议转换、启动器
├── compile/         torch.compile 图变换与 fusion
├── model_executor/  层实现、量化层
├── distributed/     张量并行、Ray executor、权重传输
├── quantization/    量化方案（FP8 / AWQ / GPTQ / AutoRound ...）
├── tool_parsers/    各模型工具调用格式解析
├── parser/          推理内容、响应解析引擎
├── lora/ renderers/ multimodal/ tokenizers_/ ...
├── conftest.py      全局 fixture（HfRunner / VllmRunner / 多模态资产服务）
└── models/registry.py  模型清单注册表
```

完整逐文件清单见 [`TEST_INVENTORY.csv`](TEST_INVENTORY.csv)（2,689 行，含每个文件的
测试函数数、展开用例数、skip 标记数、fixture 数）。

> 清单逐文件合计为 **23,734 个函数 / 96,283 个用例**，与上表 23,796 / 96,345 相差约 62，
> 差额来自**跨文件类继承**：`tests/tool_parsers/common_tests.py` 的 `ToolParserTests` 基类
> 定义 12 个通用方法，被 8 个解析器测试类继承，父类本身不被 pytest 收集，
> 这 12 个方法只经子类生效（每个子类各自贡献一份，故实际收集数高于定义数）。


## 如何在本地跑起来

需要一个已安装 vLLM 的环境（同版本源码与匹配的 torch）：

```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm

# 用本仓库的 tests 覆盖上游 tests
rm -rf tests
cp -r /path/to/this/repo/tests .

# 安装测试依赖后运行
pip install -r requirements/test/cuda.txt
pytest tests/tool_parsers -v            # 纯逻辑测试，无需 GPU
pytest tests/kernels -v                 # 需要 GPU
```

## 统计口径说明

用例数的两种口径差异很大，引用时请说明：

- **23,796** 是测试函数/方法的数量，反映**维护成本**；
- **96,345** 是经 `@pytest.mark.parametrize` 展开后的用例数，反映**CI 执行成本**。

96,345 为**下限**估计，原因：

1. 503 处 `parametrize` 的取值来自跨模块引用或运行时构造，静态不可求值，按 1 计；
2. 65 个带 `params` 的 fixture 未计入展开；
3. 部分测试通过 `unittest.TestCase` 类名以外的形式组织（已计入），但动态生成的测试无法静态捕获。

## 许可证

本仓库全部内容来自 vLLM 项目，遵循 **Apache License 2.0**，许可证全文见 [LICENSE](LICENSE)。

每个源文件头部保留了原始 `SPDX-License-Identifier` 与 `SPDX-FileCopyrightText` 声明，
版权归 vLLM 项目贡献者所有。本仓库仅为测试套件的未修改副本，不含任何衍生作品。
