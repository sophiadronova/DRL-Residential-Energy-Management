# Reinforcement Learning for Energy Management
CSCE 642 – Deep Reinforcement Learning Project  
Texas A&M University | Fall 2026

## Overview
This project investigates the use of deep reinforcement learning for residential energy management. The objective is to minimize electricity costs by learning when to charge, discharge, or leave a household battery idle in response to changing electricity prices, household demand, and renewable energy availability.

We compare discrete and continuous reinforcement learning algorithms against traditional baseline policies. Additional experiments investigate the effects of battery degradation and grid export on battery scheduling decisions.

## Implemented Algorithms
| Algorithm | Action Space |
|---|---|
| Deep Q-Network (DQN) | Discrete |
| Double DQN (DDQN) | Discrete |
| Proximal Policy Optimization (PPO) | Continuous |
| Soft Actor-Critic (SAC) | Continuous |

The algorithms are evaluated against idle, random, discrete rule-based, and continuous rule-based policies.

## Data
The project uses hourly electricity data from the [Open Power System Data (OPSD)](https://data.open-power-system-data.org/time_series/) time-series dataset, specifically `time_series_60min_singleindex.csv`.

The processed dataset includes:

- Electricity load and load forecasts
- Solar and wind power generation
- Current and day-ahead electricity prices
- Timestamps

The data is split chronologically:

| Dataset | Period |
|---|---|
| Training | 2015–2017 |
| Validation | 2018 |
| Testing | 2019 |

## Getting Started

### Installation
Python 3.12 is recommended.

1. Create a virtual environment:
```bash
python3.12 -m venv .venv
```

2. Activate the virtual environment:
```bash
source .venv/bin/activate
```

3. Install the required dependencies:
```bash
python -m pip install -r requirements.txt
```

### Repository Structure
```text
├── agents/          # DRL agents and baseline policies
├── configs/         # Experiment configurations
├── data/            # Dataset files
├── eda/             # Exploratory data analysis
├── energy_env/      # Residential energy environment
├── evaluation/      # Evaluation utilities
├── harness/         # Training and experiment harnesses
├── results/         # Experiment results
├── tests/           # Unit tests
├── ppo_sweep.py     # PPO hyperparameter sweep
├── run_degradation.sh
├── run_export.sh
├── run_test.sh
├── requirements.txt
└── README.md
```

### Data Preparation
The original Great Britain OPSD dataset was processed to create a realistic household-level energy dataset. Data preparation included:

- Exploratory data analysis (EDA).
- Cleaning missing values and handling extreme electricity prices.
- Scaling national electricity load and renewable generation to household levels.
- Preparing hourly household electricity data covering 2015–2019.

To reproduce the processed dataset:

1. Download `time_series_60min_singleindex.csv` from [Open Power System Data](https://data.open-power-system-data.org/time_series/).
2. Place the downloaded file in the `data/` directory.
3. Run the following notebooks in order:
    - [02 - Great Britain Initial EDA](eda/02_gb_initial_eda.ipynb)
    - [03 - Great Britain Detailed EDA](eda/03_gb_detailed_eda.ipynb)
4. The final processed dataset will be saved as `data/gb_household.csv`.

The `eda/01_initial_eda.ipynb` notebook contains preliminary exploratory data analysis and is not required to reproduce the final household dataset.

## Usage
All commands should be executed from the root directory of the repository.

### Baseline Policies
```bash
python -m harness baselines
```

### Training DRL Agents
```bash
python -m harness dqn
python -m harness ddqn
python -m harness ppo
python -m harness sac
```
Each DRL algorithm is trained using five random seeds. The best checkpoint for each seed is selected based on performance on the 2018 validation dataset. Experiment configurations and hyperparameters are stored in configs/.

### Test Evaluation
Evaluate the trained DRL agents and baseline policies on the held-out 2019 test dataset.

Trained model checkpoints are not included in the repository. Users must first train the DRL agents before running the test evaluation.

After training, update the run IDs in [`run_test.sh`](run_test.sh) to match the corresponding training runs:

```bash
DQN_RUN_ID="<dqn_run_id>"
DDQN_RUN_ID="<ddqn_run_id>"
PPO_RUN_ID="<ppo_run_id>"
SAC_RUN_ID="<sac_run_id>"
```

Then run:

```bash
bash run_test.sh
```

The evaluation compares policies using the following metrics:

- Electricity cost
- Percentage savings relative to the idle policy
- Grid electricity imports
- Renewable energy utilization
- Equivalent full battery cycles

Results are aggregated across random seeds where applicable, with means and standard deviations reported for comparison.

Evaluation results, aggregated metrics, and comparison plots are saved in `results/test_eval/`.

## Additional Experiments

### Battery Degradation
A battery degradation penalty is introduced into SAC's reward function to investigate the trade-off between electricity cost savings and battery usage.

Five degradation coefficients are evaluated: 0.000, 0.005, 0.010, 0.015, and 0.020 GBP/kWh.

#### Training
The original SAC training run with no degradation penalty (0.0) is used as the reference.

To train SAC with the remaining degradation coefficients, run:

```bash
bash run_degradation.sh
```

The script automatically updates `configs/algorithms/sac.json` for each degradation coefficient, trains SAC, and restores the original configuration upon completion.

#### Validation Evaluation
Compare the trained policies on the 2018 validation dataset. Replace each run ID with the corresponding training run:

```bash
python -m harness.run_degradation \
    --run "0.0=<run_id>" \
    --run "0.005=<run_id>" \
    --run "0.01=<run_id>" \
    --run "0.015=<run_id>" \
    --run "0.02=<run_id>"
```

#### Test Evaluation
Evaluate the trained policies on the held-out 2019 test dataset:

```bash
python -m harness.test_degradation \
    --run "0.0=<run_id>" \
    --run "0.005=<run_id>" \
    --run "0.01=<run_id>" \
    --run "0.015=<run_id>" \
    --run "0.02=<run_id>"
```

The evaluation examines electricity costs, degradation costs, total costs, and equivalent full battery cycles across different penalty strengths.

### Grid Export
The environment is extended to allow electricity to be sold back to the grid at 50% of the current electricity purchase price. This experiment investigates how grid export affects electricity costs, renewable energy utilization, and battery scheduling.

Two configurations are evaluated using solar generation only:

- **No Export:** Excess electricity is curtailed.
- **Export:** Excess electricity can be sold back to the grid.

#### Training
Train SAC under both grid export configurations:

```bash
bash run_export.sh
```

The script automatically updates `configs/shared.json`, trains SAC with grid export disabled and enabled, and restores the original configuration upon completion.

#### Test Evaluation
After training, evaluate the saved models on the held-out 2019 test dataset. Replace each run ID with the corresponding training run:

```bash
python -m harness.test_export \
    --run "false=<run_id>" \
    --run "true=<run_id>"
```

The evaluation compares:

- Net electricity cost
- Cost reduction relative to the idle policy
- Equivalent full battery cycles
- Grid electricity imports and exports
- Renewable energy curtailment
- Renewable energy utilization
- Renewable energy self-consumption

Results are aggregated across random seeds, with means and standard deviations reported for each configuration.

Evaluation results, aggregated metrics, and comparison plots are saved in `results/grid_export/test/`:

- `per_seed.csv`
- `comparison.csv`
- `export_cost.png`
- `export_cycles.png`
- `export_energy.png`

## Unit Tests
Run the unit tests from the root directory of the repository:

​`python -m pytest tests/​`

## Results
The main findings on the held-out 2019 test dataset are:

- **DQN and DDQN:** Approximately 15–17% lower electricity costs compared to the discrete rule-based baseline.
- **PPO and SAC:** Approximately 34–39% lower electricity costs compared to the continuous rule-based baseline.
- **SAC:** Best overall performance, achieving approximately 49% electricity cost savings relative to the idle policy.
- **Battery Degradation:** Increasing the degradation penalty reduced battery cycling by 29.7–94.3% but increased electricity costs.
- **Grid Export:** Enabling grid export reduced SAC's net electricity costs by 15.6%, reduced battery cycling by 21.7%, and eliminated renewable energy curtailment.

## Project Report and Video
- [Final Project Report](Deep%20RL%20for%20Residential%20Energy%20Management%20Final%20Report.pdf)
- [Project Presentation Video](https://youtu.be/JKYItc7o4OU)

## Contributors
- Sophia Dronova
- Michael Morris

## Support
For questions or issues related to this project, please open an issue in this repository.