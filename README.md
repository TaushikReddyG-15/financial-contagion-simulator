# Financial Contagion Monitor
### 33 Real Indian Banks · GNN + Monte Carlo · Explainable AI · Live NSE Data
**M.S. Ramaiah Institute of Technology | Department of AI & ML | AIP67 | 2026**

---

## What This Is

A research-grade financial intelligence platform that models systemic risk propagation across 33 real Indian banks using a Graph Neural Network trained on 1,205,490 rows of synthetic-but-calibrated financial data spanning 2015–2024. The system integrates real-time NSE/BSE stock feeds, a multi-user role-based access control system, a live shared alert network, Monte Carlo stress testing, explainable AI, and a dual-mode dashboard that switches between historical crisis replay and live market monitoring.

**Total cost: ZERO. Runs entirely on your local machine. No cloud, no API fees.**

---

## Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/<your-team>/financial-contagion-monitor.git
cd financial-contagion-monitor

# 2. Create environment (Python 3.12.3 works — no need for 3.11.9)
conda create -n contagion python=3.12.3 -y
conda activate contagion

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Install PyTorch (CPU — works on all laptops)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# 5. Check your torch version, then install PyG to match
python -c "import torch; print(torch.__version__)"
# Example output: 2.2.0+cpu
# Replace 2.2.0 below with your actual version:
pip install torch_geometric
pip install torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.2.0+cpu.html

# 6. Install Ollama (system app — required for LLM reports)
#    Windows: download from https://ollama.com/download
#    Linux:   curl -fsSL https://ollama.com/install.sh | sh
#    Then pull the model (one-time, ~4GB download):
ollama pull mistral:7b       # if 16GB RAM (recommended)
# or:
ollama pull llama3.2:3b      # if 8GB RAM

# 7. Place your CSV source files
cp /path/to/data_part1_800k.csv data/raw/
cp /path/to/data_part2_405k.csv data/raw/

# 8. Create .env file
cp .env.example .env
# Edit .env — set JWT_SECRET to a random 64-character string:
python -c "import secrets; print(secrets.token_hex(32))"
# Paste the output as JWT_SECRET in .env

# 9. Run the data pipeline (one time only — takes ~5-15 minutes)
python main.py

# 10. Start the dashboard
python dashboard/app.py

# 11. Open in browser
#     Local:       http://localhost:8050
#     Other devices on same WiFi: http://<server-ip>:8050
```

---

## Default Login Credentials

| Role | Username | Password | Access |
|---|---|---|---|
| RBI SuperAdmin | `rbi_superadmin` | `RBI@SuperAdmin#2026!` | Full system |
| SBI Admin | `sbi_admin` | `SBI@Admin#FCM2026!` | SBI + system read |
| ICICI Admin | `icici_admin` | `ICICI@Admin#FCM2026!` | ICICI + system read |
| Yes Bank | `yes_user` | `Yes@Sub#FCM2026!` | Yes Bank only |
| Demo | `demo_user` | `Demo@ReadOnly#2026!` | Read-only all |

**Full credentials for all 35 users:** see `credentials.txt` (gitignored — do not commit)

---

## Project Structure

```
financial_contagion_monitor/
├── main.py                    # Run this FIRST — generates all data files
├── requirements.txt
├── .env.example               # Copy to .env and fill JWT_SECRET
├── credentials.txt            # All 35 user passwords (gitignored)
│
├── src/
│   ├── data/
│   │   ├── loader.py          # RealDataLoader — merges CSV, injects 9 crises
│   │   ├── live_loader.py     # LiveDataLoader — yfinance parallel fetch
│   │   └── cache.py           # SQLite cache for live data
│   ├── graph/
│   │   └── builder.py         # GraphBuilder — PyG Data object, 3D positions
│   ├── gnn/
│   │   ├── model.py           # FinancialGCN — 14→64→32→2
│   │   ├── trainer.py         # 3-fold CV training, early stopping
│   │   ├── inference.py       # GNNInferenceEngine — live predictions
│   │   └── explainer.py       # GNNBankExplainer — feature importance
│   ├── simulation/
│   │   ├── contagion.py       # ContagionSimulator — cascade propagation
│   │   └── montecarlo.py      # MonteCarloStressTester — 1000 runs + CI
│   ├── replay/
│   │   └── engine.py          # ReplayEngine — seek/step over 3653 days
│   ├── ews/
│   │   └── detector.py        # EarlyWarningDetector — NORMAL/ELEVATED/CRITICAL
│   ├── security/
│   │   ├── auth.py            # AuthManager — 10-layer OWASP security
│   │   └── roles.py           # Role enforcement — SUPERADMIN/ADMIN/SUBADMIN/DEMO
│   ├── alerts/
│   │   └── manager.py         # AlertManager — shared real-time alert bus
│   └── reports/
│       ├── generator.py       # ReportGenerator — Ollama + template fallback
│       ├── llm_client.py      # OllamaClient — local LLM HTTP client
│       └── pdf_export.py      # PDFExporter — A4 professional PDF
│
├── dashboard/
│   ├── app.py                 # Entry point — Flask + Dash init
│   ├── layout.py              # Complete UI — all 12 sections
│   └── callbacks.py           # All 18 callbacks
│
├── tests/
│   ├── conftest.py            # Shared fixtures
│   ├── test_loader.py         # 20 tests
│   ├── test_graph.py          # 20 tests
│   ├── test_simulation.py     # 10 tests
│   ├── test_montecarlo.py     # 10 tests
│   ├── test_gnn.py            # 10 tests
│   ├── test_replay.py         # 10 tests
│   ├── test_security.py       # 10 tests
│   ├── test_alerts.py         # 10 tests
│   └── test_live_loader.py    # 10 tests
│
├── assets/
│   └── style.css              # Black Bloomberg/Palantir theme
│
└── data/
    ├── raw/                   # Generated by main.py (gitignored except graph files)
    └── security/              # users.db, audit.log (gitignored)
```

---

## Running Tests

```bash
# Full test suite
pytest tests/ -v --tb=short

# Expected: 100 passed, 0 failed

# Individual modules
pytest tests/test_loader.py -v      # 20 tests — data pipeline
pytest tests/test_security.py -v    # 10 tests — auth + lockout
pytest tests/test_simulation.py -v  # 10 tests — cascade
```

---

## What main.py Does (One-Time Setup)

```
Step 1: Load + merge data_part1_800k.csv + data_part2_405k.csv → 1,205,490 rows
Step 2: Validate COVID spike (2020-03-15 vulnerability >= 0.92)
Step 3: Pre-compute SRI series for all 3,653 trading days → sri_series.csv
Step 4: Build interbank graph → graph.pt + node_mapping.csv + node_positions.json
Step 5: Train FinancialGCN (3-fold CV, 200 epochs max) → gnn_model.pt
Step 6: Initialize 35 user accounts → data/security/users.db
Step 7: Initialize live data cache → data/cache.db
```

**Do not re-run main.py** unless you want to retrain the GNN or reset all users.

---

## Key Features

### Feature 1 — Calendar Date Jump
Jump to any date from 2015-01-01 to 2024-12-31. Opens on COVID peak (2020-03-15) by default.

### Feature 2 — 3D Node Click Chain Highlight
Click any bank node to highlight its 1-hop contagion chain. Optional 2nd-degree chain toggle. Non-connected nodes dim to near-invisible.

### Feature 3 — Shock Simulation Playground
Select any of 33 banks as shock origin, magnitude (10–100%), shock type (Liquidity/Capital/NPL/Market), and cascade steps. Watch cascade in step-by-step animation. RBI intervention flag fires if a D-SIB enters the chain.

### Feature 4 — LLM Report System
Click GENERATE REPORT for a 6-section formal RBI crisis analysis. Uses local Ollama (mistral:7b or llama3.2:3b). Falls back to template engine if Ollama is offline. Export as professional A4 PDF.

### Feature 5 — 33-User Role System
Every Indian bank has its own login. SUPERADMIN (RBI), ADMIN (5 D-SIBs), SUBADMIN (28 periphery), DEMO. Role enforcement at JWT level — not just UI.

### Feature 6 — Shared Real-Time Alert Network
The multi-screen demo: three laptops on the same WiFi. RBI force-alerts Yes Bank → Yes Bank screen goes red within 3 seconds. SBI screen stays normal. All alerts in RBI priority queue.

### Feature 7+8 — Dual Mode + Live Stock Data
Toggle between Historical Replay (2015–2024 CSV) and Live Market (real NSE data via yfinance). Contradiction panel shows live GNN output vs 2024 historical benchmark side by side.

### Feature 9 — PDF Export
Professional A4 PDF with black header, risk metrics tables, contagion chain, all 6 report sections. Generated by reportlab locally.

---

## Multi-Device Demo Setup (3 Laptops)

```bash
# On the server laptop — find your LAN IP:
# Windows: ipconfig → look for IPv4 under WiFi adapter
# Linux:   hostname -I

# Add your LAN IP to .env before starting:
# ALLOWED_ORIGINS=http://localhost:8050,http://192.168.1.105:8050

# Start dashboard on server laptop:
python dashboard/app.py

# On other laptops — open browser:
# http://192.168.1.105:8050   (replace with your server IP)

# Login assignments for alert demo:
# Laptop 1: yes_user        (Yes Bank — will go red)
# Laptop 2: sbi_admin       (SBI — should stay normal)
# Laptop 3: rbi_superadmin  (RBI — fires the alert)
```

---

## Team

| USN | Name | Primary Role |
|---|---|---|
| 1MS23AI027 | Kushagra Bhatt | Graph + Data + Security + Replay |
| 1MS23AI020 | Dhruv Narwat | Contagion Simulation + Labels |
| 1MS23AI011 | Ayush Jain | Monte Carlo + SRI Metrics |
| 1MS23AI067 | Taushik Reddy G | GNN + 3D Dash + LLM + EWS + Alerts |

---

## Technology Stack

All free and open-source. Total cost: **ZERO**.

| Layer | Technology |
|---|---|
| Data | pandas, numpy, scipy |
| Live Market | yfinance (NSE/BSE) |
| Graph ML | PyTorch, torch-geometric, scikit-learn |
| Network | networkx |
| Dashboard | Plotly Dash, dash-bootstrap-components |
| LLM | Ollama (mistral:7b / llama3.2:3b) — local CPU |
| Security | bcrypt, PyJWT, SQLite WAL |
| Reports | reportlab, kaleido |
| Testing | pytest |

---

## Troubleshooting

**`main.py` exits with "CSV source files missing"**
→ Place `data_part1_800k.csv` and `data_part2_405k.csv` in `data/raw/`

**`dashboard/app.py` exits with "Required files missing"**
→ Run `python main.py` first

**GNN AUC below 0.70**
→ Check that both CSV files are complete (run `wc -l data/raw/data_part*.csv`)
→ Try increasing `max_epochs` to 300 in `main.py`

**Ollama not running**
→ Start with `ollama serve` in a separate terminal
→ Dashboard will still start — reports use template fallback

**yfinance rate limited in Live Mode**
→ The cache handles this — dashboard shows last known data with STALE badge
→ Wait 5 minutes for the cache to refresh

**Alert demo not working on LAN**
→ Verify `ALLOWED_ORIGINS` in `.env` includes the server laptop's LAN IP
→ Check that all laptops are on the same WiFi network
→ Restart `dashboard/app.py` after editing `.env`

---

*Financial Contagion Monitor · AIP67 · M.S. Ramaiah Institute of Technology · 2026*
