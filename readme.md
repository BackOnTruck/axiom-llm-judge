# AXIOM: Benchmarking LLM-as-a-Judge for Code

This is the open-source repository for paper `AXIOM: Benchmarking LLM-as-a-Judge for Code via Rule-Based Perturbation and Multisource Quality Calibration`.


## Directory Structure

* `axiombench`: Contains all 1962 programs of **AXIOMBench**. Each line in the `*.jsonl` files can be loaded into the following class:

```python
# from `src/datamodels/samples_verified.py`
class Sample(BaseModel):
    lang: str  # Programming language: cpp/java/python
    score: int # Score: 0, 1, 2, 3, 4, 5
    inst: str  # Functional requirement in natural language
    code: str  # Code implementation
```

* `src`: Contains the source code of **AXIOM**.
  * `metrics`: Rule-based metrics: ChrF++, CodeBLEU, Edit Similarity.
  * `stats`: Utilities to generate statistics.
    * `bench.py`: Benchmark statistics: program count, LoC, CC, token count, etc.
    * `meta.py`: Meta-evaluation. Meta-metrics include Spearman's $\rho$, Kendall's $\tau$, and Krippendorff's $\alpha$.
  * `data`: Data source of **AXIOMBench**. Can be downloaded from their corresponding open-source repositories.
  * Stage 1 of **AXIOM**: Rule-Guided Perturbation
    * `a_alt.py`: Exemplar Augmentation; 5-point reference -> alternative 5-point programs
    * `b_mutate.py`: Deteriorative Perturbation; 5-point programs -> 1-4 point programs
    * `c_disrupt.py`: Context disruption; generates 0-point programs
  * Stage 2 of **AXIOM**: Multisource Quality Calibration
    * `d_convert.py`: Representative Candidate Selection
    * (Multisource-Informed Score Calibration: Conducted manually)
  * `mutation_rules.json`: Perturbation rules. Can be loaded into a `list[Rule]`:

```python
# from `src/datamodels/rule.py`
class Rule(BaseModel):
    desc: str                # Description of perturbation, i.e., how the code should be transformed
    from_scratch: bool=False # Whether to generate brand new solutions instead of perturbing; True in 1 rule and False in other 44 rules
    level: int               # Score ceiling
```

## Commandline Arguments

Configurable in `src/config.py`:

* `-s <dir>`: Data source directory.
* `-f`: Whether to continue the current step for more data instead of restarting.
