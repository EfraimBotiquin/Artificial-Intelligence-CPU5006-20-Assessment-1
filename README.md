# Rule-Based AI Classification: Adult Income Dataset (CPU5006-20)

## Overview

This repository contains the Python implementation for a comparative experiment evaluating two rule-based systems on the Adult Census Income dataset. The task is to predict whether a record’s income is `<=50K` or `>50K`.

1. **Algorithm 1 (Manual Rule System):** Uses two ordered IF-THEN rules based on education level and capital gain.
2. **Algorithm 2 (OneR Rule Learner):** Learns rules from the training data using one of three candidate features: education level, grouped weekly hours, or grouped capital gain. It selects the feature with the lowest training error.

A majority-label baseline is also evaluated for comparison. The experiment uses a stratified 70/30 train-test split with random seed 42 and reports accuracy, precision, recall, F1 scores, and confusion matrices.

## Repository Structure

- `adult_rule_based_experiment.py` – Python source code for data preparation, both rule systems, the baseline, and evaluation metrics.
- `adult.csv` – Adult Census Income dataset used in the experiment.
- `requirements.txt` – Python package dependencies.
- `experiment_results.txt` – Saved output from running the experiment.

## How to Run

1. Install Python and the required packages:

   ```bash
   pip install -r requirements.txt
   ```

2. Create the results folder if it does not exist:

   ```bash
   mkdir results
   ```

3. Run the experiment and save its output:

   ```bash
   python adult_rule_based_experiment.py > experiment_results.txt
   ```

The script expects `adult.csv` to be in the same folder as the Python file. The results file will contain the dataset summary, learned OneR rules, and test-set evaluation results.

## Dataset

The experiment uses the Adult Census Income dataset. It contains 32,561 records and 15 columns, including the income target. The data source used for this project is the [Kaggle Adult Census Income dataset, version 2](https://www.kaggle.com/datasets/uciml/adult-census-income/versions/2).

## AI Assistance Declaration

ChatGPT was used to support code review and clarification of the rules. The report also acknowledges its use for code development and explanation, and for proofreading. An AI-use comment is included in the Python source code.

## Video Link

https://drive.google.com/drive/folders/1cvLOa8DzMrtQ9LTBC4WkfoVNd2ex1hJk?usp=sharing
