# TF-CSR-PM25-Reconstruction

## Project Overview

This repository contains the Python implementation of the TF-CSR framework for reliability-guided spatiotemporal reconstruction of missing PM2.5 observations.

## Dataset

The study uses hourly PM2.5 observations from 22 monitoring stations in Tamil Nadu for April 2025.

## Project Structure

- `data/` – Raw and processed datasets
- `src/` – Python implementation modules
- `tests/` – Test documentation and scripts
- `requirements.txt` – Required Python packages

## Methodology

1. Data preprocessing
2. Quality control
3. Missingness analysis
4. Temporal interpolation
5. Spatial IDW
6. Candidate error prediction
7. TF-CSR reconstruction
8. Performance evaluation

## Installation

```bash
pip install -r requirements.txt
