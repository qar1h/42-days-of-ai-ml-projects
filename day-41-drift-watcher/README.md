# Day 41: Model That Notices the World Changed

> Catches a model going out of date and updates it safely.

**Stage:** Expert level  
**Status:** Planned

## About

A delay model trained on 2019 flights knows nothing about 2020. This project replays that period month by month, detects when the world has changed, retrains the model, and releases the new version only if it is better.

## Concepts covered

- Data drift
- Concept drift
- Model registry
- Automatic retraining
- Safe rollout and rollback

## Tools

MLflow, Docker, GitHub Actions

## Data

Public US flight records, 2019 to 2020

## Builds on

- [Day 9: Flight Delay API](../day-09-delay-predictor-api)

---

Setup steps and results will be added here when the project is complete.

[Back to all projects](../README.md)
