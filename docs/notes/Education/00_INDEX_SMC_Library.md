# 📚 Smart Money Concepts (SMC) Educational Library
### The Centralized Study Hub

Welcome to your study library. All core concepts, playbooks, and diagnostic fixes are indexed here in sequential order:

---

## 🗂️ Sequential Library Index

### 01. [Master SMC Strategy & Core Concepts Guide](file:///e:/backtest/notes/Education/01_MASTER_SMC_GUIDE.md)
* **Filename:** `01_MASTER_SMC_GUIDE.md`
* **Purpose:** The single source of truth for market structure, bias determination, and trade execution.
* **Key Topics:** 
  * The 4 Core Market Laws (Regimes, Body Closes vs. Wicks, $ERL \rightleftarrows IRL$, Range Subordination).
  * The 3-Step Daily Bias Engine (Draw on Liquidity, Daily SFP filter).
  * The Centralized Strategy: "The Liquidity Transfer Model" (4H ➔ 15M).
  * Stop-Loss Liquidity Buffer Law (protecting stops from stop hunts).
  * The 5-Point Pre-Trade Checklist & Operational Session Windows.

---

### 02. [Range Hierarchy & Sweep Exhaustion Playbook](file:///e:/backtest/notes/Education/02_Range_Hierarchy_and_Sweep_Exhaustion.md)
* **Filename:** `02_Range_Hierarchy_and_Sweep_Exhaustion.md`
* **Purpose:** Step-by-step blueprint for navigating multiple overlapping ranges and multi-wick stop hunts.
* **Key Topics:**
  * The Range Hierarchy (subordinating internal ranges to the master range).
  * The Multiple Sweep Trap (why price wicks higher multiple times before dropping).
  * The Max 2 Attempts Rule (preventing account blowup in a trending market).

---

### 03. [Wick Selection & Boundary Rules Guide](file:///e:/backtest/notes/Education/03_Wick_Selection_and_Boundary_Rules.md)
* **Filename:** `03_Wick_Selection_and_Boundary_Rules.md`
* **Purpose:** Guide for choosing the exact range highs/lows and handling wick clusters.
* **Key Topics:**
  * The Principle of the Absolute Extreme (never drawing lines at lower wicks).
  * The Wick Zone Method (Highest candle body close to highest wick tip).
  * HTF Context alignment (12H/1D verification).

---

### 04. [Trader Diagnostics & Mistake Fixes](file:///e:/backtest/notes/Education/04_Trader_Diagnostics_and_Mistake_Fixes.md)
* **Filename:** `04_Trader_Diagnostics_and_Mistake_Fixes.md`
* **Purpose:** Analysis of past personal slip-ups and psychological traps.
* **Key Topics:**
  * The Stop-Loss Timeframe Trap (mixing 15M stops with 4H targets).
  * Regime Blindness (shorting in strong bull trends / buying in strong bear trends).
  * The Pre-Flight Diagnostic Checklist.

---

### 05. [System Implementation & Engineering Masterclass](file:///e:/backtest/notes/Education/05_System_Implementation_and_Engineering_Masterclass.md)
* **Filename:** `05_System_Implementation_and_Engineering_Masterclass.md`
* **Purpose:** Complete breakdown of the dual trading models, prop firm risk mathematics, and React + Python architecture.
* **Key Topics:**
  * CISD Engine (Displacement $>1.2\times$ ATR, OBs, FVGs, SFPs).
  * Liquidity Transfer Model (4H Anchor $\rightarrow$ 15M MSS $\rightarrow$ 50% Consequent Encroachment Retest).
  * Prop Firm Risk Laws ($6\%$ max trailing floor, $8\%$ weekly limit, daily trade caps).
  * Position Management Formulas (Break-even at $1.5R$, 50% partial exit at $2.0R$).
  * Full-stack Architecture (Vite proxy, schema adapters, TradingView Lightweight Charts v4 lifecycle).

---

### 06. [Full-Stack React & Python Engineering Mastery](file:///e:/backtest/notes/Education/06_Fullstack_React_and_Python_Engineering_Mastery.md)
* **Filename:** `06_Fullstack_React_and_Python_Engineering_Mastery.md`
* **Purpose:** Deep-dive study guide on every React 19, TypeScript, and Python architectural pattern used in this project.
* **Key Topics:**
  * React 19 Container / Orchestrator Pattern (`App.tsx`) and Decoupled State Routing.
  * Server State & Polling with `@tanstack/react-query`.
  * The Imperative-to-Declarative Canvas Bridge (TradingView Lightweight Charts v4 Split Hook Pattern).
  * Schema Adapter Pattern for Heterogeneous APIs (`snake_case` vs. `PascalCase`).
  * Accessible Modals, Focus Control & Financial Numeric Tokens (`tabular-nums`).
  * Python Zero-Dependency `http.server` & In-Memory TTL Cache Engine.
  * Multi-Process Supervisor (`subprocess` + Threads) & Atomic File Persistence (`os.replace`).

---

*Last Updated: November 06, 2026 — Centralized and numbered for instant navigation.*
