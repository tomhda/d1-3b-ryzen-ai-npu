**OBSOLETE — No longer recommended.**

This implementation is no longer maintained. [FastFlowLM](https://github.com/ROCm/FastFlowLM/blob/main/docs/docs/models/d1.md#d13b) provides an independent implementation of d1-3B for Ryzen AI NPUs.

[FastFlowLM](https://github.com/ROCm/FastFlowLM/blob/main/docs/docs/models/d1.md#d13b) is the better choice in every respect.

2026-12-27

| d1-3B | This release | FastFlowLM | FastFlowLM advantage |
| --- | ---: | ---: | ---: |
| Configured input limit per question set | [4,096 tokens](https://huggingface.co/Tomoali/d1-3B-ryzen-ai-npu/blob/main/language/genai_config.json) | **32,768 tokens** | **28,672 more tokens (8×)** |

## License

The code in this repository is under the MIT License (`LICENSE`).

The model files are under the LFM Open License v1.0. That license does not cover commercial use by legal entities with USD 10 million or more in annual revenue. This project is not affiliated with Liquid AI or AMD.
