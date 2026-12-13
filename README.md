# Gutenberg Chaotic Primordial Unified SSM (`v0.4.0` / `v0.5.1-modular`)

**Author:** Juan Carlo Sagre (2026)  
**License:** Apache-2.0  
**Architecture Paradigm:** 100% Pure State-Space Model (Zero Softmax / Quadratic Attention Layers)

---

## 1. Overview & Architectural Principles

**Gutenberg Seed** is a CPU-first, low-memory, **100% Pure-SSM** multimodal and continual-learning engine designed for deterministic execution and exact linear-time $O(N)$ scaling.

### Core Subsystems
1. **1D Selective Diagonal SSM + Gated Delta-Rule Associative Memory (`gutenberg_unified_ssm_v0_4_0.py`):**
   * Multi-timescale Zero-Order Hold (ZOH) diagonal state-space blocks (`chunk_size=16`) paired with causal depthwise 1D convolutions and SwiGLU FFNs.
   * Fixed-size recurrent fast-weight Delta-Rule memory ($O(1)$ memory per token during autoregressive generation; zero KV-cache growth).
   * Lossless UTF-8 `ByteLevelTokenizer` (`vocab_size=260`) and inverted-index `SubwordBPETokenizer` (with atomic digit preservation `0–9` for exact carry/borrow arithmetic).
2. **Symmetric U-DiS Multimodal Engines (`gutenberg_unified_ssm_v0_4_0.py`):**
   * **2D/3D Image & Video U-DiS (`UDiSSpatialTemporalEngine`):** 4-way boundary cross-scan (`CrossScan2D`), chunked directional SSM, multi-scale Vision-Mamba context, and Rectified Flow + Heun ODE sampling.
   * **1D Audio U-DiS (`UDiS1DAudioEngine`):** Bidirectional selective SSM for mel-spectrogram / audio latent generation.
3. **Zero-Forgetting Modular LoRA Bank Engine (`gutenberg_modular_v0_5_1.py`):**
   * Wraps linear projections inside `model.layers` with isolated, named `LoRABank` adapters (`ModularBankLoRALinear`).
   * **Prefix-Gated Routing (`PREFIX_TO_BANK`):** Routes inference prompts exclusively to the matching domain's adapter bank(s), keeping all other skills muted (`active_gate = 0.0`) so previously mastered capabilities suffer **0% catastrophic forgetting**.
   * **Auto-Freeze & Residual Refinement:** Automatically seals and fuses adapters once they hit `--freeze-threshold`, allowing incremental residual banks (`*_refine`) or new Stage 2 banks to stack without altering frozen weights.

---

## 2. Repository & Workspace Layout

```text
Gutenberg Seed/
├── gutenberg_unified_ssm_v0_4_0.py       # Core Pure-SSM multimodal engine & CLI
├── gutenberg_modular_v0_5_1.py           # Modular LoRA bank, auto-freeze & routing CLI
├── README.md                             # Project documentation & training workflows
├── Backup/                               # Verified source & bytecode snapshots
│   ├── gutenberg_modular_v0_5_1.py
│   ├── gutenberg_modular_v0_5_0.py
│   └── gutenberg_unified_ssm_v0_4_0.cpython-311.pyc
└── runs/
    ├── Models/
    │   ├── Unified_Gutenberg_Foundational_Checkpoint.pt   # Locked Stage 1A + 1B (140/140, 100%)
    │   ├── Test03.pt                                      # Base Stage 1A arithmetic SSM
    │   └── gutenberg_chaos_diffusion_ssm_v0_4_0.pt        # U-DiS diffusion pilot checkpoint
    ├── reports/                          # Atomic JSON run reports with SHA-256 hashes
    └── cache/                            # Pre-tokenized & packed sequence block caches
```

### Verified Foundational Checkpoint (`Unified_Gutenberg_Foundational_Checkpoint.pt`)
* **Total Parameters:** `18,456,550` (all 11 modules frozen and sealed)
* **Verified Benchmark Score:** **`140 / 140 (100.0%)`**
  * **Stage 1A Base Math (`40/40`):** `Add:` (`10/10`), `Sub:` (`10/10`), `Mul:` (`10/10`), `Base2:` (`10/10`)
  * **Stage 1B Foundational Math (`100/100`):** `Add3:`/`Sub3:` (`20/20`), `Alg2:` (`20/20`), `Geom:` (`20/20`), `Calc:` (`20/20`), `Trig:` (`20/20`)

---

## 3. Environment Setup & Verification

### Requirements
* Python `3.11+`
* PyTorch (`CPU` build supported; automatic denormal flushing & thread capping `<= 4` threads by default)

### Run Core Engine Self-Tests
Verifies zero attention modules, CPU thread scheduling, 500-token chunked scan vs. $O(1)$ streaming equivalence, and 2D/3D/1D multimodal U-DiS forward passes:

```powershell
python gutenberg_unified_ssm_v0_4_0.py --mode self-test --threads 4
```

### Verify the Foundational Checkpoint (`140/140`)
Evaluates all 11 locked modules across both Stage 1A base arithmetic and the 100-item Stage 1B suite:

```powershell
python gutenberg_modular_v0_5_1.py --mode eval-suite --threads 4 `
  --init-checkpoint "runs\Models\Unified_Gutenberg_Foundational_Checkpoint.pt" `
  --eval-base-math `
  --eval-suite "C:\Users\JCSagre\Desktop\Training Datasets\stage1b_foundational_math\eval_suite.json"
```

---

## 4. Ways to Train Models

Gutenberg Seed supports **five distinct training workflows**, ranging from zero-forgetting modular LoRA skill expansion (`v0.5.1`) to full from-scratch pretraining and multimodal U-DiS diffusion training (`v0.4.0`).

---

### Method 1: Zero-Forgetting Modular Adapter Training (Recommended for New Skills)
**Script:** `gutenberg_modular_v0_5_1.py --mode train-module`  
**When to use:** Adding a brand-new domain (e.g., `Word:` word problems or `Story:` prose) onto `Unified_Gutenberg_Foundational_Checkpoint.pt` without modifying any frozen Stage 1 weights.

1. **Ensure the prompt prefix is mapped in `PREFIX_TO_BANK`** inside `gutenberg_modular_v0_5_1.py`:
   ```python
   PREFIX_TO_BANK = {
       ("Add:", "Sub:", "Mul:", "Base10:", "Base2:", "Alg:"): "stage1a_arithmetic",
       ("Add3:", "Sub3:"): "stage1b_arithmetic",
       ("Alg2:",): "stage1b_algebra",
       ("Geom:",): "stage1b_geometry",
       ("Calc:",): "stage1b_calculus",
       ("Trig:",): "stage1b_trig",
       ("Word:",): "stage2_word_math",
       ("Story:", "story:"): "stage2_language",
   }
   ```
2. **Train the isolated adapter bank:**
   ```powershell
   python gutenberg_modular_v0_5_1.py --mode train-module --threads 4 `
     --init-checkpoint "runs\Models\Unified_Gutenberg_Foundational_Checkpoint.pt" `
     --module-name "stage2_word_math" `
     --rank 24 --alpha 32.0 --dropout 0.0 `
     --answer-weight 3.0 --freeze-threshold 95.0 `
     --data "C:\Users\JCSagre\Desktop\Training Datasets\stage2_word_math\train.jsonl" `
     --eval-suite "C:\Users\JCSagre\Desktop\Training Datasets\stage2_word_math\eval_word_math.json" `
     --eval-base-math --seq-len 224 --math-replay-ratio 0.0 `
     --steps 400 --batch-size 8 --lr 8e-4 --warmup-steps 20 --log-interval 50
   ```
   * **`--answer-weight 3.0`:** Up-weights loss on tokens following the `|` delimiter so the model prioritizes exact derivations and `Ans:` outputs over prompt memorization.
   * **`--freeze-threshold 95.0`:** Automatically freezes and seals `stage2_word_math` in the saved `runs\Models\TestXX.pt` checkpoint if the eval suite reaches $\ge 95.0\%$.
   * **`--math-replay-ratio 0.0`:** Keep at `0.0` during isolated modular training so Stage 1 traces do not dilute the new domain's adapter bank.

---

### Method 2: Residual Refinement Bank Training (Fixing Weak Sub-Skills)
**Script:** `gutenberg_modular_v0_5_1.py --mode train-module`  
**When to use:** An existing bank is already frozen below `100%` (for example, `stage1b_algebra` at `30%`), and you want to add a residual correction bank (`stage1b_algebra_refine`) that activates alongside it for the same prefix (`Alg2:`).

Because `_domain_from_module_name("stage1b_algebra_refine")` resolves to `"stage1b_algebra"`, any module named `<domain>_refine` automatically sums with `<domain>` during both training and inference while keeping `<domain>` frozen:

```powershell
python gutenberg_modular_v0_5_1.py --mode train-module --threads 4 `
  --init-checkpoint "runs\Models\TestXX.pt" `
  --module-name "stage2_word_math_refine" `
  --rank 16 --alpha 32.0 --dropout 0.0 `
  --answer-weight 4.0 --freeze-threshold 100.0 `
  --data "C:\Users\JCSagre\Desktop\Training Datasets\stage2_word_math\hard_cases.jsonl" `
  --eval-suite "C:\Users\JCSagre\Desktop\Training Datasets\stage2_word_math\eval_word_math.json" `
  --seq-len 224 --steps 250 --batch-size 8 --lr 5e-4 --warmup-steps 10 --log-interval 50
```

---

### Method 3: Natural Language / Story Fluency Adapter Training
**Script:** `gutenberg_modular_v0_5_1.py --mode train-module`  
**When to use:** Training open-ended narrative generation (`Story:` / `story:` or unprefixed fallback prompts) with `--answer-weight 1.0` (uniform token loss across the full narrative).

```powershell
python gutenberg_modular_v0_5_1.py --mode train-module --threads 4 `
  --init-checkpoint "runs\Models\Unified_Gutenberg_Foundational_Checkpoint.pt" `
  --module-name "stage2_language" `
  --rank 32 --alpha 32.0 --dropout 0.05 `
  --answer-weight 1.0 --freeze-threshold 101.0 `
  --data "C:\Users\JCSagre\Desktop\Training Datasets\stories\train.jsonl" `
  --seq-len 256 --math-replay-ratio 0.0 `
  --steps 1000 --batch-size 4 --grad-accum 2 --lr 6e-4 --warmup-steps 40 --log-interval 100
```
*(Setting `--freeze-threshold 101.0` keeps the adapter unfrozen so you can continue training it across multiple checkpoints.)*

---

### Method 4: Base Pure-SSM Pretraining & Single-Adapter LoRA Fine-Tuning
**Script:** `gutenberg_unified_ssm_v0_4_0.py --mode pretrain` (or `--mode train`)  
**When to use:** Training a brand-new base SSM backbone from scratch (with custom `--d-model`, `--layers`, `--vocab-size`, and `--tokenizer bpe|byte`), or fine-tuning a standalone checkpoint with single-adapter LoRA (`--lora-rank`).

#### A. Pretrain a New Base SSM Backbone from Scratch
```powershell
python gutenberg_unified_ssm_v0_4_0.py --mode pretrain --threads 4 `
  --tokenizer bpe --vocab-size 2048 --seq-len 500 `
  --d-model 256 --layers 4 --state-size 16 --heads 8 --chunk-size 16 `
  --data "C:\Users\JCSagre\Desktop\Training Datasets\my_corpus" `
  --math-replay-ratio 0.20 `
  --steps 2000 --batch-size 4 --grad-accum 2 --lr 3e-4 --warmup-steps 50 --log-interval 100
```
*(Omit `--data` to pretrain directly on the built-in Stage 1/2 symbolic arithmetic & algebra curriculum.)*

#### B. Continue Training or Single-LoRA Fine-Tune a Base Checkpoint
```powershell
python gutenberg_unified_ssm_v0_4_0.py --mode train --threads 4 `
  --init-checkpoint "runs\Models\Test03.pt" `
  --lora-rank 16 --lora-alpha 32.0 --lora-targets all `
  --data "C:\Users\JCSagre\Desktop\Training Datasets\domain_data.jsonl" `
  --seq-len 256 --math-replay-ratio 0.15 `
  --steps 500 --batch-size 8 --lr 5e-4 --warmup-steps 20 --log-interval 50
```

---

### Method 5: Pure-SSM Multimodal U-DiS Diffusion Pilot Training
**Script:** `gutenberg_unified_ssm_v0_4_0.py --mode train-diffusion`  
**When to use:** Cold-start training of the 2D/3D Vision-Mamba U-DiS engine (`UDiSSpatialTemporalEngine`) using multi-bucket latent synthesis (`narrow_128x416`, `mid_192x384`, `standard_256x384`) and Rectified Flow velocity + endpoint loss.

```powershell
python gutenberg_unified_ssm_v0_4_0.py --mode train-diffusion --threads 4 `
  --steps 64 --lr 6e-6 --seed 1001 --output-root "runs"
```

---

## 5. Dataset Format Reference

Both `v0.4.0` and `v0.5.1` accept `.jsonl`, `.jsonl.gz`, `.json`, `.txt`, `.md`, `.parquet`, and `.arrow` files or directories. Supported JSON record schemas:

| Format | Example JSON Object | Extracted Training Text |
| :--- | :--- | :--- |
| **Prefixed Symbolic / Word Math** | `{"text": "Word: A rover starts at 2m with velocity 3m/s... \| Eq: Calc: ... -> Ans: v1=5,x1=6"}` | Exact string in `"text"` |
| **Story / Prose** | `{"story": "Story: Beneath the copper sky, the clockwork observatory hummed."}` | Exact string in `"story"` |
| **Instruction / Response** | `{"instruction": "Solve for x", "input": "2x + 4 = 10", "output": "x = 3"}` | `Instruction: ...\nInput: ...\nResponse: ...` |
| **Chat Messages** | `{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}` | `user: Hi\nassistant: Hello` |

---

## 6. Inference & Bank Management CLI

### Interactive / Single-Prompt Generation (Modular Routing)
```powershell
python gutenberg_modular_v0_5_1.py --mode generate --threads 4 `
  --init-checkpoint "runs\Models\Unified_Gutenberg_Foundational_Checkpoint.pt" `
  --prompt "Calc: x0=8, v0=5, a=-2, dt=1 |" `
  --max-new-tokens 180
```

### Promote, Rename, and Seal an Existing Adapter Bank
```powershell
python gutenberg_modular_v0_5_1.py --mode promote-bank --threads 4 `
  --init-checkpoint "runs\Models\TestXX.pt" `
  --old-module-name "stage2_word_math_draft" `
  --module-name "stage2_word_math" `
  --eval-suite "C:\Users\JCSagre\Desktop\Training Datasets\stage2_word_math\eval_word_math.json"
```

---

## 7. Key Hyperparameter & CPU Tuning Guidelines

* **CPU Threading (`--threads`):** Auto-detects CPU topology and caps at `<= 4` threads by default to prevent L3 cache thrashing on consumer Ryzen/Core CPUs. Explicitly pass `--threads 4` for consistent throughput.
* **Sequence Length (`--seq-len`):** The architecture supports arbitrary sequence lengths up to `500` tokens (`DEFAULT_SEQ_LEN = 500`). For structured math (`Add3:`, `Calc:`, `Word:`), `--seq-len 160` to `224` maximizes step throughput while keeping complete derivations unsplit inside packed blocks.
* **Dataset Caching (`--cache-dir`):** Tokenized and block-packed datasets are hashed by file modification time, seed, sequence length, and tokenizer signature into `runs/cache/blocks_<hash>.pt`. Pass `--no-cache` if you overwrite a dataset file within the same second.
