# Agent Workflow Memory — Mind2Web Offline

## 1. Project overview

This project implements an adapted reproduction and experimental investigation of the offline Agent Workflow Memory (AWM) method on the Mind2Web benchmark.

Agent Workflow Memory enables web agents to extract reusable workflows from previous experiences and incorporate these workflows into their memory to improve subsequent action prediction.

Our implementation replaces the original proprietary language models with the open-weight **Qwen3.5-9B** model using 4-bit quantization, allowing experiments to be conducted with the limited computational resources available through Google Colab.

The main objectives are to:

- Implement offline workflow induction from training demonstrations.
- Evaluate the contribution of workflow memory against a baseline without induced workflows.
- Investigate generalization across tasks, websites and domains.
- Analyze potential workflow rigidity.
- Investigate flexible workflow augmentation.
- Explore workflow-guided candidate element reranking.
- Isolate the contribution of abstract workflows through a workflows-only ablation.
- Investigate the trade-off between action prediction performance and prompt token consumption.
- Verify experimental comparability through task alignment and actual prompt composition analysis.

## 2. Original paper and implementation

This work is based on:

**Agent Workflow Memory**  
Zora Zhiruo Wang, Jiayuan Mao, Daniel Fried and Graham Neubig (2024).

- Paper: https://arxiv.org/abs/2409.07429
- Original implementation: https://github.com/zorazrw/agent-workflow-memory
- Mind2Web benchmark: https://github.com/OSU-NLP-Group/Mind2Web
- Dataset: https://huggingface.co/datasets/osunlp/Mind2Web
- Language model: https://huggingface.co/Qwen/Qwen3.5-9B

The original implementation has been adapted to support local quantized model inference, restricted computational resources and additional experimental investigations.

## 3. Repository structure

```text
mind2web/
├── configs/
├── data/
│   ├── memory/
│   └── metadata/
│       └── cross_generalization/
├── prompt/
├── results/
│   └── workflows_only/
│       ├── pilot_imdb/
│       ├── extended_cross_task/
│       ├── cross_website/
│       ├── cross_domain/
│       └── analysis/
├── utils/
│   ├── data.py
│   ├── env.py
│   ├── llm.py
│   ├── model_loader.py
│   └── qwen_backend.py
├── workflow/
│   ├── offline_experiments/
│   └── retrieve.py
├── memory.py
├── offline_induction.py
├── prepare_data.py
├── run_offline.py
├── requirements.txt
├── AWM_Offline.ipynb
├── AWM_Workflows_Only.ipynb
└── README.md
```

| Component | Description |
|---|---|
| `configs/` | Experimental configurations and evaluation coverage information |
| `data/memory/` | Concrete demonstration memory |
| `data/metadata/` | Dataset selection manifests and workflow assignments |
| `prompt/` | Workflow induction instructions and demonstrations |
| `results/` | Original aggregate experimental results, independent IMDb reproducibility validation and workflows-only ablation results |
| `utils/` | Data processing, model initialization and language model utilities |
| `workflow/` | Induced workflows and flexible workflow variants |
| `memory.py` | Core agent evaluation and metric computation |
| `offline_induction.py` | Offline workflow induction implementation |
| `prepare_data.py` | Dataset downloading and evaluation data preparation |
| `run_offline.py` | Standalone offline inference and evaluation runner |
| `AWM_Offline.ipynb` | Complete experimental methodology, development procedures and additional experimental investigations |
| `AWM_Workflows_Only.ipynb` | Workflows-only ablation implementation, experimental methodology, prompt verification and token efficiency analysis |

## 4. Environment and installation

### Experimental environment

The original experiments were conducted using:

- Google Colab
- NVIDIA Tesla T4 GPU with approximately 15 GB of available GPU memory
- Python 3.13
- PyTorch
- Hugging Face Transformers
- BitsAndBytes
- Qwen3.5-9B with 4-bit NF4 quantization

No language model fine-tuning was performed.

### Installation

Clone the repository and select the offline development branch:

```bash
git clone --branch mind2web-offline https://github.com/coulibalyadama/agent-workflow-memory.git
cd agent-workflow-memory/mind2web
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

A CUDA-compatible PyTorch installation and an appropriate NVIDIA GPU are required for Qwen inference.

Dataset preparation and candidate reranking can be performed on CPU.

The dependency file records the package versions collected during the project. Installation and end-to-end IMDb pilot inference were successfully validated in a fresh Google Colab environment using Python 3.13 and an NVIDIA Tesla T4 GPU.

The original `workflow/retrieve.py` module is retained for reference. It uses legacy LangChain imports that are incompatible with the validated environment. This module is not required by the adapted offline evaluation pipeline.

## 5. Dataset preparation

The experiments use the official Mind2Web dataset and its pretrained candidate element ranking scores.

Three evaluation settings are considered:

| Setting | Dataset split | Evaluated tasks | Evaluated actions |
|---|---|---:|---:|
| Cross-task | `test_task` | 44 | 259 |
| Cross-website | `test_website` | 177 | 1,373 |
| Cross-domain | `test_domain` | 471 | 3,003 |
| **Total** | | **692** | **4,635** |

The initial IMDb pilot contains five tasks and 17 actions and is included in the extended cross-task evaluation.

The cross-task evaluation uses nine selected websites across the Entertainment, Shopping and Travel domains.

The cross-website evaluation uses the complete test split.

The cross-domain evaluation uses a reproducible website-stratified subset, selected using approximately 50% of the tasks from each website, rounded upward.

### Prepare all evaluation datasets

```bash
python prepare_data.py --experiment all
```

Alternatively, prepare individual experimental datasets:

```bash
python prepare_data.py --experiment extended_cross_task
python prepare_data.py --experiment cross_website
python prepare_data.py --experiment cross_domain
```

The preparation script downloads `test.zip` and `scores_all_data.pkl` from the official Mind2Web Hugging Face dataset repository, extracts the required evaluation tasks and attaches the candidate ranking scores.

Prepared datasets are stored under `data/prepared/`.

Large dataset files, model weights and generated inference logs are excluded from version control.

## 6. Offline workflow induction

Offline workflow induction extracts reusable procedures from training demonstrations before evaluation.

The induced workflows describe common website interaction patterns using natural-language descriptions and executable action representations.

The original induction procedure is implemented in `offline_induction.py` and uses the instructions and demonstrations stored in `prompt/`.

For the extended cross-task experiment, workflows were induced from 131 training tasks distributed across nine websites.

The resulting workflow memories are provided under:

```text
workflow/offline_experiments/
├── pilot_imdb/
├── extended_cross_task/
└── flexible_cross_task/
```

These workflows remain fixed during offline evaluation.

For cross-website evaluation, workflows are assigned from source websites belonging to the same domain.

For cross-domain evaluation, workflows are assigned from the available source workflow pool without a same-domain restriction.

Workflow assignments are fixed using a random seed and stored in the repository metadata.

The standalone evaluation runner uses the provided induced workflows. Regenerating these workflows from the original training demonstrations is not currently automated by the standalone reproduction scripts.

## 7. Experimental configurations

## 7. Experimental configurations

The experimental investigation considers three main memory configurations:

### Baseline (`baseline`)

The agent uses concrete retrieved demonstrations without induced workflow memory.

### Standard AWM Offline (`awm`)

The agent uses the same concrete demonstration retrieval mechanism, augmented with induced workflow memory.

### Workflows-only AWM (`awm_only`)

The agent uses the same induced workflow memory as standard AWM, but concrete demonstration retrieval is disabled by setting `retrieve_top_k = 0`.

| Configuration | Concrete demonstration retrieval | Abstract workflow memory |
|---|---|---|
| Baseline | Enabled | No |
| Standard AWM | Enabled | Yes |
| Workflows-only AWM | Disabled | Yes |

All three configurations use the same language model, candidate filtering settings and evaluation tasks within each experimental setting.

The three-way comparison enables the investigation of:

- **Baseline vs. standard AWM:** the contribution of adding abstract workflows to concrete demonstrations.
- **Standard AWM vs. workflows-only AWM:** the contribution of retaining concrete demonstrations alongside abstract workflows.
- **Baseline vs. workflows-only AWM:** the effect of replacing concrete demonstrations with abstract workflows.

The third comparison is conceptually closer to the original paper's replacement of retrieved examples with workflows, although differences in models, datasets and experimental protocols prevent an exact replication.

### Shared inference settings

| Parameter | Value |
|---|---|
| Model | Qwen/Qwen3.5-9B |
| Quantization | 4-bit NF4 |
| Temperature | 0.0 |
| Top candidate elements | 5 |
| Previous candidate elements | 3 |
| Maximum retrieved concrete demonstrations | 1 for baseline and standard AWM; 0 for workflows-only AWM |
| Random seed | 42 |
| Seed reset | Per evaluation task |
| Prompt token budget | 8,192 |

Model revision:

```text
c202236235762e1c871ad0ccb60c8ee5ba337b9a
```

The model initialization procedure is implemented in `utils/model_loader.py`.

## 8. Reproducing the main experiments

All commands below should be executed from the `mind2web/` directory after installing dependencies and preparing the corresponding evaluation datasets.

### 8.1. IMDb pilot

The IMDb pilot is a small-scale experiment containing five tasks and 17 actions.

```bash
python prepare_data.py --experiment extended_cross_task

python run_offline.py --experiment pilot_imdb --configuration baseline

python run_offline.py --experiment pilot_imdb --configuration awm
```

### 8.2. Extended cross-task evaluation

```bash
python prepare_data.py --experiment extended_cross_task

python run_offline.py --experiment extended_cross_task --configuration baseline

python run_offline.py --experiment extended_cross_task --configuration awm
```

### 8.3. Flexible workflow evaluation

```bash
python run_offline.py --experiment extended_cross_task --configuration awm_flexible
```

This configuration uses the provided flexible workflow variants.

### 8.4. Cross-website evaluation

```bash
python prepare_data.py --experiment cross_website

python run_offline.py --experiment cross_website --configuration baseline

python run_offline.py --experiment cross_website --configuration awm
```

### 8.5. Cross-domain evaluation

```bash
python prepare_data.py --experiment cross_domain

python run_offline.py --experiment cross_domain --configuration baseline

python run_offline.py --experiment cross_domain --configuration awm
```

### 8.6. Workflows-only ablation

The workflows-only configuration uses the same induced workflows and evaluation settings as standard AWM, with concrete demonstration retrieval disabled.

Prepare the corresponding evaluation datasets as described in Section 5, then execute:

```bash
python run_offline.py --experiment pilot_imdb --configuration awm_only

python run_offline.py --experiment extended_cross_task --configuration awm_only

python run_offline.py --experiment cross_website --configuration awm_only

python run_offline.py --experiment cross_domain --configuration awm_only
```

The IMDb pilot uses the dataset prepared for the extended cross-task experiment.

The baseline and standard AWM commands described above can be used to reproduce the three-way comparison.

The original aggregate ablation results and token efficiency analysis are available under `results/workflows_only/`.

### 8.7. Generated results

The standalone runner saves reproduced results under:

```text
results/reproduced/
```

These include individual task evaluation logs and aggregate evaluation metrics.

Previously completed valid task results can be recovered when restarting an interrupted experiment.

The original aggregate experimental results are stored separately and are not overwritten by the standalone runner.

## 9. Evaluation metrics

Following the Mind2Web evaluation methodology, four metrics are considered:

- **Element Accuracy (EA):** percentage of steps for which the correct target element is predicted.
- **Action F1 (AF1):** token-level F1 score between the predicted and reference action representations.
- **Step Success Rate (SSR):** percentage of steps for which both the element and action are correctly predicted.
- **Task Success Rate (TSR):** percentage of tasks for which every step is correctly predicted.

The evaluation uses recorded website observations and ground-truth action history rather than live autonomous website navigation.

Consequently, task success measures correctness across recorded evaluation steps, not successful execution on a live website.

## 10. Main experimental results

All metrics are reported as percentages.

| Experiment | Configuration | EA | AF1 | SSR | TSR |
|---|---|---:|---:|---:|---:|
| IMDb pilot | Baseline | 35.29 | 55.88 | 29.41 | 0.00 |
| IMDb pilot | Standard AWM | 47.06 | 52.94 | 41.18 | 0.00 |
| IMDb pilot | Workflows-only AWM | 41.18 | 47.06 | 41.18 | 0.00 |
| Extended cross-task | Baseline | 44.40 | 56.16 | 36.68 | 2.27 |
| Extended cross-task | Standard AWM | 50.19 | 57.93 | 42.08 | 2.27 |
| Extended cross-task | Workflows-only AWM | 40.15 | 49.85 | 33.20 | 0.00 |
| Cross-website | Baseline | 30.74 | 40.23 | 23.38 | 1.13 |
| Cross-website | Standard AWM | 30.88 | 40.08 | 23.53 | 0.56 |
| Cross-website | Workflows-only AWM | 26.44 | 36.02 | 20.98 | 0.00 |
| Cross-domain | Baseline | 31.37 | 41.71 | 25.81 | 0.64 |
| Cross-domain | Standard AWM | 30.30 | 40.30 | 25.31 | 0.42 |
| Cross-domain | Workflows-only AWM | 28.27 | 37.72 | 24.34 | 0.00 |

### Step success rate comparison

| Evaluation setting | Baseline | Standard AWM | Workflows-only AWM | Standard AWM vs. baseline | Workflows-only vs. baseline |
|---|---:|---:|---:|---:|---:|
| IMDb pilot | 29.41% | 41.18% | 41.18% | +11.76 pp | +11.76 pp |
| Extended cross-task | 36.68% | 42.08% | 33.20% | +5.41 pp | -3.47 pp |
| Cross-website | 23.38% | 23.53% | 20.98% | +0.15 pp | -2.40 pp |
| Cross-domain | 25.81% | 25.31% | 24.34% | -0.50 pp | -1.47 pp |

Percentage-point differences are calculated using unrounded metric values.

Standard AWM provides its clearest benefit when the induced workflows originate from the same websites as the evaluation tasks.

The improvement becomes negligible in the cross-website setting and slightly negative in the cross-domain setting.

Workflows-only AWM achieves the same step success rate as standard AWM in the small IMDb pilot. However, it underperforms both baseline and standard AWM across all four evaluation metrics in the three larger evaluation settings.

These results suggest that concrete demonstrations remain valuable when combined with abstract workflow memory under the evaluated conditions. Abstract workflows alone do not consistently compensate for the removal of concrete demonstrations. This finding is specific to our experimental setup and should not be generalized to other language models without further investigation.

## 11. Additional experimental investigations

### 11.1. Candidate filtering limitations

The original candidate filtering mechanism retains only the five highest-ranked elements for each action.

In the extended cross-task evaluation, at least one correct target element is retained for 175 of the 259 actions, corresponding to a coverage rate of 67.57%.

The remaining 84 actions cannot be successfully completed through the retained candidate set.

Among covered actions, AWM improves step success from 54.29% to 62.29%.

### 11.2. Workflow rigidity analysis

A paired comparison of baseline and AWM predictions was conducted on the extended cross-task experiment.

| Transition | Number of actions |
|---|---:|
| Correct in both configurations | 92 |
| Corrected by AWM | 17 |
| Regressed with AWM | 3 |
| Incorrect in both configurations | 147 |

Qualitative inspection identified individual cases consistent with overly rigid workflow following.

However, the aggregate results do not establish that workflow rigidity systematically degrades action prediction.

### 11.3. Flexible workflow augmentation

Additional instructions were appended to the induced workflows to encourage the agent to adapt workflow steps to the current observation, skip unnecessary actions and prioritize task-specific requirements.

| Configuration | EA | AF1 | SSR | TSR |
|---|---:|---:|---:|---:|
| Baseline | 44.40 | 56.16 | 36.68 | 2.27 |
| Standard AWM | 50.19 | 57.93 | 42.08 | 2.27 |
| Flexible AWM | 48.65 | 58.39 | 41.31 | 2.27 |

Flexible workflow augmentation produces a small improvement in Action F1 compared with standard AWM, but does not improve overall step success.

### 11.4. Workflow-guided candidate reranking

An additional candidate reranking approach was investigated using the `cross-encoder/ms-marco-MiniLM-L6-v2` model.

The approach retrieves relevant workflow steps and combines their semantic relevance scores with the original MindAct candidate scores.

The experimental configuration uses:

- Three retrieved workflow steps.
- Fifty original candidate elements.
- Five retained candidate elements.
- Original candidate score weight: 0.7.
- Workflow relevance score weight: 0.3.

| Configuration | Covered actions | Coverage |
|---|---:|---:|
| Original candidate ranking | 175/259 | 67.57% |
| Workflow-guided reranking | 172/259 | 66.41% |

The proposed reranking method does not improve candidate coverage under the evaluated configuration.

This experiment evaluates candidate coverage only. Downstream language model inference using the reranked candidates was not conducted.

### 11.5. Prompt token efficiency analysis

Prompt token consumption was measured directly from inference logs using identical evaluation tasks, inference positions and non-memory context across the three configurations.

| Evaluation setting | Baseline (avg. tokens) | Standard AWM (avg. tokens) | Workflows-only (avg. tokens) | Savings vs. standard AWM |
|---|---:|---:|---:|---:|
| IMDb pilot | 723.17 | 1,412.17 | 1,155.17 | 18.20% |
| Extended cross-task | 1,798.10 | 2,447.21 | 1,497.62 | 38.80% |
| Cross-website | 2,511.99 | 3,095.04 | 1,695.83 | 45.21% |
| Cross-domain | 1,557.59 | 2,173.83 | 1,503.06 | 30.86% |

Across the three main evaluation settings, excluding the overlapping IMDb pilot, workflows-only AWM reduces total prompt token consumption by **36.67% compared with standard AWM** and **15.84% compared with baseline**.

For the quantized Qwen3.5-9B model, these savings come at the expense of predictive performance, revealing a trade-off between prompt efficiency and action prediction accuracy.

These results quantify token savings rather than direct GPU memory or latency improvements.

Detailed token consumption and experimental verification results are available under `results/workflows_only/analysis/`.

## 12. Reproducibility

The repository provides:

- Source code for the adapted offline implementation.
- Recorded dependency versions.
- A pinned Qwen model revision.
- Fixed random seeds.
- Experimental configurations.
- Evaluation dataset manifests.
- Fixed workflow assignments.
- Induced workflow memories.
- Original aggregate experimental results.
- Standalone dataset preparation and inference scripts.
- Experimental notebooks documenting the offline implementation, additional investigations and workflows-only ablation.

The original experiments were developed and executed progressively in Google Colab.

The standalone scripts were subsequently adapted from the experimental implementation to simplify reproduction.

The standalone scripts target the main inference experiments using the provided workflows. Workflow regeneration, detailed rigidity analysis and candidate reranking are not fully automated through these scripts.

The Mind2Web dataset download currently uses the official dataset repository without pinning a specific dataset revision.

Exact numerical reproducibility across different hardware and software environments is not guaranteed.

### Independent end-to-end reproducibility validation

The IMDb pilot experiment was independently reproduced in a fresh Google Colab environment using the GitHub repository at commit `8ae4f00`, without accessing the original experimental Google Drive environment.

The validation included:

- Cloning the repository.
- Installing the recorded dependencies.
- Validating the required module imports and command-line interfaces.
- Automatically downloading and preparing the evaluation dataset.
- Downloading and initializing the pinned Qwen3.5-9B model.
- Executing both baseline and AWM offline configurations.
- Comparing the reproduced aggregate metrics against the original experimental results.

Both configurations independently evaluated five tasks and 17 actions, without reusing previously generated inference results.

| Metric | Original baseline | Reproduced baseline | Original AWM | Reproduced AWM |
|---|---:|---:|---:|---:|
| Element Accuracy | 35.294118 | 35.294118 | 47.058824 | 47.058824 |
| Action F1 | 55.882353 | 55.882353 | 52.941176 | 52.941176 |
| Step Success Rate | 29.411765 | 29.411765 | 41.176471 | 41.176471 |
| Task Success Rate | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

All eight aggregate metric values were reproduced exactly to the reported numerical precision.

The reproduced aggregate results are available under:

`results/pilot_imdb/reproducibility_validation/`

The independent validation was limited to the IMDb pilot experiment. The larger cross-task, cross-website and cross-domain experiments were not independently rerun. Matching aggregate metrics does not necessarily establish identical individual action predictions or guarantee reproducibility across different hardware and software environments.

### Experimental notebooks

The [AWM_Offline.ipynb](AWM_Offline.ipynb) notebook documents the complete experimental development of the adapted offline implementation, including:

- Dataset exploration and preparation.
- Local language model initialization.
- Offline workflow induction.
- Cross-task, cross-website and cross-domain evaluations.
- Workflow rigidity analysis.
- Flexible workflow augmentation.
- Workflow-guided candidate reranking.

The [AWM_Workflows_Only.ipynb](AWM_Workflows_Only.ipynb) notebook documents the workflows-only ablation, three-way performance comparisons, experimental verification and prompt token efficiency analysis.

Both notebooks preserve the original experimental methodology and historical development procedures. Cell outputs have been removed from the public versions.

Some cells retain historical Google Drive paths and environment-specific operations. Consequently, the notebooks are intended primarily as methodological documentation rather than standalone notebooks executable sequentially in a fresh environment.

For reproducible execution of the inference experiments using the provided workflows, the standalone scripts and commands described in Section 8 are recommended.

## 13. Limitations and differences from the original paper

This project is an adapted reproduction rather than an exact replication of the original Agent Workflow Memory experiments.

The main differences and limitations include:

- Qwen3.5-9B with 4-bit quantization instead of the original proprietary language models.
- Limited computational resources.
- Selected cross-task websites and a stratified cross-domain subset.
- A restricted source workflow pool.
- Concrete demonstration retrieval retained in the baseline and standard AWM configurations but disabled in the workflows-only ablation.
- Evaluation using recorded observations and ground-truth action history.
- A single experimental random seed.
- No statistical significance testing across independent experimental runs.

The reported improvements and regressions should therefore be interpreted as descriptive results under the evaluated experimental conditions.

The workflows-only ablation provides a comparison conceptually closer to the original paper's replacement of concrete demonstrations with abstract workflows. Nevertheless, the findings remain specific to the quantized Qwen3.5-9B model and the evaluated experimental conditions. Their generalizability to other language models remains unverified.

## 14. Conclusion

## 14. Conclusion

Standard offline AWM improves action prediction in the evaluated cross-task setting, but its benefits do not consistently transfer to unfamiliar websites and domains.

Flexible workflow augmentation and workflow-guided candidate reranking do not provide additional overall improvements under the investigated configurations.

For the quantized Qwen3.5-9B model, removing concrete demonstrations from workflow-augmented memory reduces predictive performance across the three main evaluation settings, despite reducing aggregate prompt token consumption by 36.67% compared with standard AWM.

These findings highlight the importance of workflow relevance, candidate filtering and the trade-off between memory efficiency and predictive performance.

## 15. Citation and acknowledgment

This implementation builds upon the original Agent Workflow Memory repository and the Mind2Web benchmark.

```bibtex
@article{wang2024agent,
  title={Agent Workflow Memory},
  author={Wang, Zora Zhiruo and Mao, Jiayuan and
          Fried, Daniel and Neubig, Graham},
  journal={arXiv preprint arXiv:2409.07429},
  year={2024}
}
```

We acknowledge the original authors for providing the research methodology, source code and benchmark resources that made this experimental investigation possible.

The original repository license is preserved at the root of this project.
