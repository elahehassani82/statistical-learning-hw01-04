# Statistical Learning — Homework 01 & 02

Python implementations of introductory statistical learning concepts and exercises for a graduate-level Artificial Intelligence course.

## Course Information

- **Course:** Fundamentals of Statistical Learning
- **Program:** M.Sc. in Artificial Intelligence
- **Semester:** 1
- **University:** Islamic Azad University
- **Language:** Python

## Overview

This repository contains solutions to the homework assignments, covering basic classification concepts, probability, descriptive statistics, Bayes' rule, covariance, correlation, distance metrics, information gain, statistical testing, and feature selection.

## Homework 01 — Classification and Feature Analysis

Topics covered:

- Rule-based classification
- Classification error analysis
- Feature comparison
- Two-dimensional feature visualization
- Scatter plot using Matplotlib

### Visualization

![Fish Classification Scatter Plot](hw1/hw1_scatter.png)

## Homework 02 — Probability and Descriptive Statistics

Topics covered:

- Sample space and events
- Set operations and event intersections
- Probability calculations
- Conditional probability
- Mean
- Sample variance
- Sample standard deviation

## Homework 03 — Probability, Bayes' Rule and Distance Metrics

Topics covered:

- Discrete probability distribution (PMF) and cumulative distribution (CDF)
- Conditional probability and Bayes' rule
- Sample covariance and Pearson correlation
- Effect of linear scaling on covariance and correlation
- L1, L2 and L∞ distance metrics

### Visualization

![Q2 Scatter Plot](hw3/PR_HW03_Q02_scatter.png)

## Homework 04 — Feature Selection

Topics covered:

- Shannon entropy and Information Gain (in bits)
- Welch's independent t-test and Welch–Satterthwaite degrees of freedom
- Feature redundancy (Pearson correlation for X3 = 2·X2)
- Optional XOR challenge: joint Information Gain and 2-feature rule

### Visualizations

![Information Gain of Features](hw4/PR_HW04_Q01_IG.png)

![Absolute t statistic](hw4/PR_HW04_Q02_Ttest.png)

![X2 versus X3](hw4/PR_HW04_Q02_Pearson.png)

![XOR Pattern](hw4/PR_HW04_Q03_XOR.png)

## Project Structure

```text
statistical-learning-hw01-02/
├── README.md
├── requirements.txt
├── .gitignore
├── hw1/
│   ├── hw1.py
│   ├── hw1_output.txt
│   └── hw1_scatter.png
├── hw2/
│   ├── hw2.py
│   └── hw2_output.txt
├── hw3/
│   ├── PR_HW03.py
│   └── PR_HW03_Q02_scatter.png
└── hw4/
    ├── PR_HW04.py
    ├── PR_HW04_Q01_IG.png
    ├── PR_HW04_Q02_Ttest.png
    ├── PR_HW04_Q02_Pearson.png
    └── PR_HW04_Q03_XOR.png
```

## Requirements

- Python 3.10+
- Matplotlib
- NumPy

## Installation

```bash
git clone https://github.com/elahehassani82/statistical-learning-hw01-02.git

cd statistical-learning-hw01-02

pip install -r requirements.txt
```

## Running the Exercises

Run Homework 01:

```bash
python hw1/hw1.py
```

Run Homework 02:

```bash
python hw2/hw2.py
```

Run Homework 03 (inside `hw3/` so the plot is saved there):

```bash
cd hw3
python PR_HW03.py
```

Run Homework 04 (inside `hw4/` so all plots are saved there):

```bash
cd hw4
python PR_HW04.py
```

## Notes

This repository is an academic coursework project created for educational purposes.

The solutions and outputs are provided for learning, documentation, and reproducibility.

## License

This repository is intended for academic and educational use.
