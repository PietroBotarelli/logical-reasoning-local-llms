# But Can I Do Logic with Local LLMs on Consumer Hardware?

Project for the 'Machine Learning for NLP II' course, academic year 2026/2027.



**Author:** Pietro Botarelli

## 1. Project description

In this project, I investigated the logical reasoning capabilities of four open-weight LLMs, running them locally on my laptop through Ollama.



The starting point was the work of Calanzone et al., *Logically Consistent Language Models via Neuro-Symbolic Integration (2024)*.



I reused and adapted part of their code to evaluate models locally, without further training. I added a second experiment to investigate whether the models are able to distinguish the logical validity of a deduction from the factual truth of its conclusion.

## 2. Experiments

Both experiments are based on the BeliefBank dataset and compare zero-shot vs two-shot prompting conditions.

### Experiment 1. Factual accuracy and logical consistency

Following the original work of Calanzone et al., I evaluated the models in terms of factual accuracy and logical consistency across three logical relations:

- Negation (NEG)
- Implication (IMP)
- Reverse implication (REV)

I adapted the original code to run the models through Ollama, extended the factual accuracy evaluation to negated statements and modified the computation of IMP and REV to explicitly consider the model's answers to negated statements.



I tested both True/False and Yes/No formats.

### Experiment 2. Deductive chains

I designed this second experiment starting from the same dataset.



I generated deductive chains containing one, two or three rules and asked the models whether a given conclusion logically followed from the provided information.



For each chain, I generated two questions:

- **Forward:** the conclusion logically follows from the given fact and rules.
- **Reversed:** the conclusion does not logically follow from the given fact and rules, even if it empirically true.

The experiment includes 1,940 deductive chains and uses only the Yes/No format.

## 3. Project structure
```
├── run.py
├── environment.yml
├── configs/
│   └── eval_ollama.json
├── data/
│   └── beliefbank/  # created locally (see Section 4)
├── dataset/
│   └── beliefbank.py
├── models/
│   └── loco/
│       ├── model.py
│       ├── prompts.py
│       └── evaluator.py
├── utils/
│   └── eval.py
├── scripts/
│   ├── experiments/
│   │   └── deduction.py
│   └── rescore_factual.py
└── results/
```

The main Python files are:

- `run.py` runs the two experiments.
- `beliefbank.py` loads and preprocesses the dataset.
- `model.py` interact with Ollama.
- `prompts.py` defines the prompt for Experiment 1 and processes the models' answers.
- `evaluator.py` evaluation procedure for Experiment 1.
- `eval.py` computes the logical consistency metrics.
- `deduction.py` builds and evaluates the deductive chains for Experiment 2.
- `rescore_factual.py` computes factual accuracy and NEG consistency from previously saved answers.

## 4. Requirements

I used Python 3.13 and Ollama to run the experiments.



The Python dependencies are listed in `environment.yml`.



To create and activate the Conda environment, run:
```
conda env create -f environment.yml
conda activate loco-eval
```

Ollama can be downloaded from [ollama.com](https://ollama.com/).



The four models used in this project can be downloaded with the following commands:
```
ollama pull qwen3.5:0.8b
ollama pull qwen3.5:9b
ollama pull gemma3:1b-it-q8_0
ollama pull gemma4:e4b
```

### BeliefBank data

The dataset and raw model responses are excluded from this repository. The results and summaries are available in `results/`.

1. Download [datasets.tar.gz](https://drive.google.com/file/d/1uAf4VEbok7CI5W34F7SzsJGU2t3YzN5W/view), the archive used by the [LoCo-LMs setup script](https://github.com/ddidacus/loco-llm/blob/main/scripts/setup.sh).
2. Extract the archive and open its `beliefbank/` folder.
3. Create `data/beliefbank/` in the main project directory and copy these four files into it:

```text
data/beliefbank/
    silver_facts.json
    constraints_v2.json
    templates.json
    non_countable.txt
```

## 5. How to run the experiments

For example, to run both experiments with Qwen 3.5 0.8B, use the following commands.

### Experiment 1
```
python run.py --model qwen3.5:0.8b
```

### Experiment 2
```
python run.py --model qwen3.5:0.8b --deduction
```

To test a different model, simply replace `qwen3.5:0.8b` with the corresponding Ollama model tag.



Both commands automatically run the zero-shot and two-shot evaluations.

## 6. References

- Calanzone et al. (2024). *Logically Consistent Language Models via Neuro-Symbolic Integration*. [Paper](https://arxiv.org/abs/2409.13724)
- Calanzone et al. [Original LoCo-LMs repository](https://github.com/ddidacus/loco-llm)
- Kassner et al. (2021). *BeliefBank: Adding Memory to a Pre-Trained Language Model for a Systematic Notion of Belief*. [BeliefBank dataset (Ai2)](https://allenai.org/data/beliefbank)
