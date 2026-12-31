# Day 2: Scam SMS Filter That Never Blocks an OTP

> Catches scam texts while letting real OTPs through.

**Stage:** Core machine learning  
**Status:** Planned

## About

Most spam filters are judged on accuracy alone. Here the two mistakes have very different costs: missing a scam is bad, but blocking a bank OTP is worse. The project trains a text classifier and then tunes its decision point around that rule.

## Concepts covered

- Classification
- Text as word counts (TF-IDF)
- Precision and recall
- Choosing a threshold

## Tools

NLP, scikit-learn

## Data

SMS Spam Collection, plus extra OTP-style messages

## Builds on

- [Day 1: Cab Fare Estimator](../day-01-cab-fare-estimator)

---

Setup steps and results will be added here when the project is complete.

[Back to all projects](../README.md)
