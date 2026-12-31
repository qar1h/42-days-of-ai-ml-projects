# Day 40: Cheap Model First

> Sends only hard questions to the big model.

**Stage:** Expert level  
**Status:** Planned

## About

Most questions don't need the most expensive model. This project sends easy ones to a small model and hard ones to a large one, reuses answers to questions that mean the same thing, and measures how much is saved without hurting quality.

## Concepts covered

- Model routing
- Meaning-based cache
- Cost against quality

## Tools

LLMs, Redis, FastAPI

## Data

Questions collected on Day 29

## Builds on

- [Day 29: Rulebook Helper, Live](../day-29-rulebook-helper-live)
- [Day 31: Shrink It and Serve It](../day-31-shrink-and-serve)

---

Setup steps and results will be added here when the project is complete.

[Back to all projects](../README.md)
