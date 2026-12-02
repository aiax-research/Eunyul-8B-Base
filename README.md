# Eunyul-8B-Base (은율)

**Junhyeok Seo\*, Junyoung Chung\*, Jihan Shin\*, Hyerim Choi\*, Seungho Yoo\*, Jongjin Jung†**<br>
Dept. of AI·BigData Engineering, Daejin University · DEEPDYNAMIC<br>
<sub>* Equal contribution · † Corresponding author</sub>

[📄 Paper (PDF, CICS 2026)](https://cdn.aii.ac/eunyul/CICS2026_%EC%84%9C%EC%A4%80%ED%98%81_%EC%9D%80%EC%9C%A8-%ED%95%9C%EA%B5%AD%EC%96%B4_8B_%ED%8C%8C%EC%9A%B4%EB%8D%B0%EC%9D%B4%EC%85%98_%EC%96%B8%EC%96%B4_%EB%AA%A8%EB%8D%B8_%EA%B5%AC%EC%B6%95%EC%97%90_%EA%B4%80%ED%95%9C_%EC%97%B0%EA%B5%AC.pdf)

<img width="1367" alt="Eunyul" src="assets/eunyul-logo.png" />

**Eunyul** is an 8.39B-parameter Korean-specialized foundation language model, trained **entirely from scratch** by **DeepDynamic** and **AiAX Labs** at Daejin University.
It is not derived from any existing model; the tokenizer, architecture, data pipeline and pretraining run are all our own.

This is the **base (pretrained) model**. It continues text; it is not instruction-tuned.

## Notice
- **2026-11-25** · Released `v0.1`, an intermediate checkpoint at 27.3% of the planned pretraining run. Pretraining is ongoing, and later checkpoints will be published in this repository.

## Highlights
- **Independent lineage**. Random initialization, no inherited weights, no distillation.
- **Deeper at the same block width**. Tying the input embedding and LM head saves about 0.5B parameters, which goes toward depth: 36 layers at Llama 3.1 8B's per-block size.
- **Korean-first tokenizer**. A 131,072-vocab BPE tokenizer built in-house on about 20GB of Korean text, reducing the token cost of agglutinative Korean.
- **Korean Boosting Curriculum**. Training starts English-heavy to build general language and reasoning ability, then raises the Korean ratio stage by stage, peaking in the final LR-decay phase.

## Model Details
| Item | Value |
|---|---|
| Architecture | Decoder-only Transformer, Pre-Norm (RMSNorm) |
| Parameters | 8.39B |
| Layers / Hidden / FFN | 36 / 4,096 / 14,336 (SwiGLU) |
| Attention | GQA, 32 query / 8 key-value heads (head dim 128), RoPE, QK-Norm |
| Embeddings | Input and output tied |
| Vocabulary | 131,072 (BPE) |
| Context length | 2,048 tokens |
| Precision | bfloat16 |

<img width="4170" alt="Eunyul architecture and parameter budget compared with Llama 3.1 8B and Qwen3 8B" src="assets/architecture-en.png" />

### Parameter budget vs. peers

|  | Eunyul 8B | Llama 3.1 8B | Qwen3 8B |
|---|---|---|---|
| Layers | **36** | 32 | 36 |
| FFN dim | **14,336** | 14,336 | 12,288 |
| Params per block | **218.1M** | 218.1M | 192.9M |
| All blocks | **7.85B** | 6.98B | 6.95B |
| Embeddings | **0.54B (tied)** | 1.05B | 1.24B |
| Total | **8.39B** | 8.03B | 8.19B |

Eunyul spends 93.6% of its parameters on Transformer blocks, combining Qwen3's depth with Llama 3.1's block width.

## Quickstart

The weights load with stock Hugging Face `transformers`; `trust_remote_code` is not needed.

```bash
pip install "transformers>=4.56" torch accelerate
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "aiax-labs/Eunyul-8B-Base"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")

prompt = "대한민국의 수도는"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(
    **inputs,
    max_new_tokens=128,
    do_sample=True,
    temperature=0.7,
    top_p=0.9,
    repetition_penalty=1.1,
)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

For creative writing, give it the opening of a story and let it continue. This reuses `model` and `tokenizer` from above:

```python
prompt = "늦은 밤, 오래된 서점의 문을 열자"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(
    **inputs,
    max_new_tokens=128,
    do_sample=True,
    temperature=0.8,
    top_p=0.95,
    repetition_penalty=1.1,
)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

### Serving with vLLM

```bash
pip install vllm
vllm serve aiax-labs/Eunyul-8B-Base --dtype bfloat16 --max-model-len 2048
```

Use the completions endpoint (`/v1/completions`) with a plain-text `prompt`, not the chat endpoint.

### Notes
- **Plain-text prompts.** This is a base model: give it the beginning of a text and it continues. It is not instruction-tuned, so `apply_chat_template` and chat endpoints do not make it a chat model; fine-tune first.
- **Memory.** The bf16 weights are about 16.8 GB, so the model runs unquantized on a single 24 GB GPU; we measured 26–33 tokens/s on one RTX 4090. On a GPU with less memory, `device_map="auto"` offloads layers to CPU RAM, which works but is slower.
- **Context.** The prompt plus generated tokens must fit in 2,048 tokens.
- **Repetition.** This intermediate checkpoint may repeat phrases (see [Limitations](#intended-use-and-limitations)); a `repetition_penalty` around 1.1–1.2 can help.

## Training
| Item | Value |
|---|---|
| Data | 1.9TB cleaned corpus (from 4.5TB raw; Hugging Face, AI-Hub, and other public sources) |
| Training tokens | 319.5B planned, in 1,833 shards |
| Validation set | 48.7B tokens, 272 shards, held out before training |
| Optimizer / schedule | Muon / Warmup-Stable-Decay |
| Batch | 3.3M tokens per step, sequence length 2,048 with document-boundary attention masking |
| Hardware | 5 × NVIDIA B200 |

Data was collected and cleaned with two in-house tools, **seia** (a Rust downloader with column-level streaming) and **mika** (a syscall-level I/O toolkit for file sets in the hundreds of millions), then scanned with ClamAV, deduplicated, and denoised.

## Evaluation
<img width="1685" alt="Training and validation loss curves" src="assets/training-curves-en.png" />

Results for `v0.1` (step 26,628, 87.3B tokens, 27.3% of the planned run):

| Metric | Value |
|---|---|
| Training loss | 1.15 |
| Validation loss / perplexity | 2.902 / 18.22 |
| Throughput / MFU | 88.6K tokens/s / 30.4% |
| Gradient norm / Optimizer skip rate | 0.032 / 0% |

Validation loss decreased monotonically with no divergence. Downstream benchmarks (KMMLU and others) are in progress and will be added here.

## Checkpoints

| Version | Step | Training tokens | Progress | Val. PPL | Released |
|---|---|---|---|---|---|
| `v0.1` | 26,628 | 87.3B | 27.3% | 18.22 | 2026-11-25 |

Each version is tagged in this repository. `v1.0` is reserved for the completed pretraining run.

## Intended Use and Limitations
- **Intended for** text continuation, research, and as a starting point for fine-tuning (SFT, domain adaptation). For chat or instruction following, fine-tune first.
- **Intermediate checkpoint**. Korean Boosting is still in progress. Output is grammatically fluent, but long-range coherence is limited and phrases may repeat.
- **No alignment or safety tuning**. The model can produce inaccurate, biased, or inappropriate text. Apply your own safeguards before any user-facing deployment.
- **Context** is limited to 2,048 tokens.

## Citation
```bibtex
@inproceedings{seo2026eunyul,
    title        = {Eunyul - A Study on Building a Korean-Specialized Foundation Language Model},
    author       = {Seo, Junhyeok and Chung, Junyoung and Shin, Jihan and Choi, Hyerim and Yoo, Seungho and Jung, Jongjin},
    booktitle    = {Conference on Information and Control Systems (CICS)},
    year         = {2026}
}
```

### Follow-up Work
```bibtex
@inproceedings{chung2026repetition,
    title        = {Analysis and Mitigation of Sentence-Level Repetition Loops in Supervised Fine-Tuning of a Lightweight Korean Language Model},
    author       = {Chung, Junyoung and Seo, Junhyeok and Yoo, Seungho and Lim, Jaechoon and Jung, Jongjin},
    booktitle    = {Conference on Information and Control Systems (CICS)},
    year         = {2026}
}

@inproceedings{ko2026onto,
    title        = {Performance Comparison of LLM Database Querying Using Automatically Generated Ontologies},
    author       = {Ko, Eunbi and Kim, Yeonju and Choi, Hyerim and Jung, Jongjin},
    booktitle    = {Conference on Information and Control Systems (CICS)},
    year         = {2026}
}

@inproceedings{shin2026gptq,
    title        = {Correlation Analysis of Accumulated Quantization Error and Item-Level Output Changes in {GPTQ}-Quantized Small Language Models},
    author       = {Shin, Ji-han and Lee, Jae-hee and Kim, Yeon-ju and Yoo, Seung-ho and Jung, Jong-jin},
    booktitle    = {Conference on Information and Control Systems (CICS)},
    address      = {Gyeongju, Korea},
    year         = {2026},
    note         = {In Korean}
}
```

## Contributors

<a href="https://github.com/mirseo"><img src="https://images.weserv.nl/?url=github.com/mirseo.png&w=120&h=120&fit=cover&mask=circle" width="60" alt="@mirseo"></a>
<a href="https://github.com/flymong27"><img src="https://images.weserv.nl/?url=github.com/flymong27.png&w=120&h=120&fit=cover&mask=circle" width="60" alt="@flymong27"></a>
<a href="https://github.com/SHINJIHAN"><img src="https://images.weserv.nl/?url=github.com/SHINJIHAN.png&w=120&h=120&fit=cover&mask=circle" width="60" alt="@SHINJIHAN"></a>
<a href="https://github.com/nuexrim"><img src="https://images.weserv.nl/?url=github.com/nuexrim.png&w=120&h=120&fit=cover&mask=circle" width="60" alt="@nuexrim"></a>
<a href="https://github.com/typingdog"><img src="https://images.weserv.nl/?url=github.com/typingdog.png&w=120&h=120&fit=cover&mask=circle" width="60" alt="@typingdog"></a>
<a href="https://github.com/jjjung378"><img src="https://images.weserv.nl/?url=github.com/jjjung378.png&w=120&h=120&fit=cover&mask=circle" width="60" alt="@jjjung378"></a>

[@mirseo](https://github.com/mirseo) · [@flymong27](https://github.com/flymong27) · [@SHINJIHAN](https://github.com/SHINJIHAN) · [@nuexrim](https://github.com/nuexrim) · [@typingdog](https://github.com/typingdog) · [@jjjung378](https://github.com/jjjung378)

## License
The model weights are released under [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/) for research and other non-commercial use. This release contains the model weights and tokenizer only; inference code, training code, and the data pipeline are not part of this release.

## Contact
- DeepDynamic: https://deepdynamic.dev/
- AiAX Labs: https://huggingface.co/aiax-labs
