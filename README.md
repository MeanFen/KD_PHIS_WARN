# Research on Knowledge Distillation Techniques for Phishing Email Detection

## 1. Title & Overview

- **Project title:** Research on Knowledge Distillation Techniques for Phishing Email Detection.
- **Related document:** Student Research Project Proposal for 2027.
- **Research objective:** Investigate knowledge distillation from a large Teacher model to a lightweight Student model for phishing email detection; compare soft-probability distillation and quality-controlled explanations to identify trade-offs among detection performance, explainability, and inference cost.
- **Project duration:** 12 months; scheduled from January to December 2027.
- **Host institution:** Ho Chi Minh City University of Technology and Engineering.
- **Context:** Student research at the Faculty of Information Technology.

The project addresses the need to detect traditional phishing emails and AI-generated emails while considering latency, computational costs, and the risk of exposing email content when using LLMs through external APIs. The expected contribution is a controlled comparison of different distillation signals, an analysis of the impact of explanation quality, and a joint evaluation of detection performance and inference cost.

## 2. Data & Methodology

### Data Sources and Collection

Email data will be collected and standardized from open sources that permit its use. The research covers traditional emails and AI-generated emails; the inclusion of cross-source or AI-generated email test sets depends on the available data sources.

**List of specific data sources:**
- Phishing pot: https://github.com/rf-peixoto/phishing_pot
-

### Labeling, Cleaning, and Data Protection

- Standardize labels into phishing and legitimate emails, avoiding the conflation of advertising spam with phishing emails.
- Normalize character encoding, extract subjects and bodies, and handle sensitive information where present.
- Check for duplicates and near-duplicates; split by original email groups and data sources to limit leakage between training, validation, and test sets.
- Retain provenance information and data split lists for reproducibility.

### Planned Research Methodology

1. Review the literature on phishing email detection and knowledge distillation.
2. Conduct pilot experiments to select a Teacher–Student pair suitable for the available hardware.
3. Generate supervision signals from the Teacher: two-class probabilities and short explanations supported by evidence in the email; develop an explanation quality filter.
4. Compare Student configurations: hard-label learning, soft-probability distillation, learning from unfiltered explanations, learning from filtered explanations, and a control using a randomly selected equal number of explanations. Keep the data, Student architecture, initialization, and evaluation protocol fixed.
5. Evaluate Precision, Recall, F1-score, false negative rate, false positive rate, explanation quality, model size, and processing time on the same device; analyze stability across multiple runs and cross-source generalization.
6. Build a locally running demonstration application, complete the reproducibility documentation, and prepare a research paper.

## 3. File & Folder Structure

## 4. Variables & Data Dictionary

## 5. Environment, Setup & How to Run

- **Planned technology stack:** Python, PyTorch, Transformers.

### Specific Operating System and Hardware Configuration

### Language and Library Versions

### Installation and Execution Commands in Order

### Expected Output of Each Command
