# 🎓 06. Full-Stack React & Python Engineering Mastery
### Deep-Dive Architecture & Implementation Study Guide

This document breaks down every major software engineering concept, design pattern, and architectural decision used in this trading system. It is structured as an educational reference covering both the **React 19 + TypeScript frontend** and the **Python multi-process backend**.

---

## 📑 Curriculum Navigation

1. [High-Level System Topology](#1-high-level-system-topology)
2. [React 19 & TypeScript Concepts](#2-react-19--typescript-concepts)
   - [2.1 Pure Orchestration & Container Pattern (`App.tsx`)](#21-pure-orchestration--container-pattern-apptsx)
   - [2.2 Server-State Management & Polling (`@tanstack/react-query`)](#22-server-state-management--polling-tanstackreact-query)
   - [2.3 The Imperative-to-Declarative Canvas Bridge (`CandleChart.tsx`)](#23-the-imperative-to-declarative-canvas-bridge-candlecharttsx)
   - [2.4 Decoupled State & Event Routing](#24-decoupled-state--event-routing)
   - [2.5 Schema Adapter Pattern & Data Normalization](#25-schema-adapter-pattern--data-normalization)
   - [2.6 URL-Synchronized State Persistence](#26-url-synchronized-state-persistence)
   - [2.7 Accessible Modals & Focus Control](#27-accessible-modals--focus-control)
   - [2.8 Financial UI Tokens & Tabular Numerics](#28-financial-ui-tokens--tabular-numerics)
   - [2.9 Production Dead-Code Elimination (DCE)](#29-production-dead-code-elimination-dce)
   - [2.10 Modern Testing Architecture (Vitest & Strict Types)](#210-modern-testing-architecture-vitest--strict-types)
3. [Python Backend & Quantitative Engine Concepts](#3-python-backend--quantitative-engine-concepts)
   - [3.1 Zero-Dependency HTTP Server (`http.server`)](#31-zero-dependency-http-server-httpserver)
   - [3.2 In-Memory TTL Cache Pattern](#32-in-memory-ttl-cache-pattern)
   - [3.3 Multi-Process Fleet Supervision (`subprocess` + Threads)](#33-multi-process-fleet-supervision-subprocess--threads)
   - [3.4 Atomic State Persistence (`os.replace`)](#34-atomic-state-persistence-osreplace)
   - [3.5 Dual-Storage Strategy (Mutable State vs. Immutable Ledger)](#35-dual-storage-strategy-mutable-state-vs-immutable-ledger)
   - [3.6 Parameterized Strategy Dispatcher](#36-parameterized-strategy-dispatcher)
4. [Morning Study Checklist & Self-Quiz](#4-morning-study-checklist--self-quiz)

---

## 1. High-Level System Topology

The system operates across three distinct tiers:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        BROWSER / CLIENT TIER                           │
│  React 19 + TypeScript + Vite + Tailwind CSS + TradingView Charts v4   │
└────────────────────────────────────▲───────────────────────────────────┘
                                     │ Vite Proxy (/api ➔ :8000)
                                     ▼
┌────────────────────────────────────────────────────────────────────────┐
│                          API SERVER TIER                               │
│        api_server.py (Python http.server, Port 8000, In-Memory TTL)    │
└───────────────▲────────────────────────────────────────▲───────────────┘
                │ Reads State / Logs                     │ Fetches Candles
                │                                        ▼
┌───────────────┴────────────────────────┐    ┌──────────────────────────┐
│         BOT FLEET EXECUTION            │    │    BINANCE PUBLIC API    │
│  run_challenge_fleet.py (Supervisor)   │    │    (ccxt live OHLCV)     │
│    ├── Process 1: CISD Bot             │    └──────────────────────────┘
│    └── Process 2: Liquidity Bot        │
└────────────────────────────────────────┘
```

---

## 2. React 19 & TypeScript Concepts

### 2.1 Pure Orchestration & Container Pattern (`App.tsx`)
* **What it is**: Dividing components into **Containers (Orchestrators)** and **Presentational Components**.
* **How it is used here**: [`src/App.tsx`](file:///e:/backtest/frontend/src/App.tsx) does not render raw DOM tables or directly call `fetch()`. It coordinates:
  - Fetches data via custom hooks (`useModelStatus`, `useCandles`).
  - Holds active session state (`activeTab`, `timeframe`, `selectedTradeId`, `selectedSymbol`).
  - Passes read-only props down to presentational components: `<AppHeader />`, `<StatsBar />`, `<TradeSidebar />`, `<CandleChart />`, `<CompareView />`.
* **Why**: Prevents "prop drilling" bugs and keeps components easily testable in isolation without mocking the entire network.

---

### 2.2 Server-State Management & Polling (`@tanstack/react-query`)
* **What it is**: Distinguishing between *Client State* (UI toggles, selected filters) and *Server State* (remotely fetched data that can change outside the browser).
* **How it is used here** in [`src/hooks/useModelStatus.ts`](file:///e:/backtest/frontend/src/hooks/useModelStatus.ts) and [`src/hooks/useCandles.ts`](file:///e:/backtest/frontend/src/hooks/useCandles.ts):
  ```typescript
  export function useModelStatus(modelId: string) {
    return useQuery<ChallengeStatus, Error>({
      queryKey: ['challenge', modelId],
      queryFn: () => fetchModelStatus(modelId),
      refetchInterval: 5_000, // Polls every 5s for live bot status
      staleTime: 4_000,       // Considers cache fresh for 4s
    });
  }
  ```
* **Why**:
  - Automatically manages background polling without messy `setInterval` + `clearInterval` boilerplate.
  - Automatically deduplicates network requests if two components ask for the same data.
  - Binds the cache key strictly to `modelId` so switching tabs never displays stale cached data from another strategy.

---

### 2.3 The Imperative-to-Declarative Canvas Bridge (`CandleChart.tsx`)
* **What it is**: Bridging a non-React imperative library ([TradingView Lightweight Charts](https://tradingview.github.io/lightweight-charts/)) with React’s declarative lifecycle.
* **The Problem**: Canvas libraries cannot be repeatedly created and destroyed on every React render; doing so causes CPU spikes, memory leaks, and flickering.
* **The Solution — The Split-Hook Pattern**:
  In [`src/features/chart/CandleChart.tsx`](file:///e:/backtest/frontend/src/features/chart/CandleChart.tsx), we split chart management across **three decoupled `useEffect` hooks**:
  1. **Mount Hook (Runs Once)**:
     ```typescript
     useEffect(() => {
       const chart = createChart(containerRef.current, { ...options });
       const series = chart.addCandlestickSeries({ ...colors });
       chartRef.current = chart;
       seriesRef.current = series;

       const ro = new ResizeObserver(() => chart.applyOptions({ ... }));
       ro.observe(containerRef.current);

       return () => {
         ro.disconnect();
         chart.remove(); // Prevents memory leak on unmount
       };
     }, []); // Empty deps = run strictly once
     ```
  2. **Data Hook (Runs on New Candles)**:
     Pushes new OHLCV data imperatively using `series.setData(sortedCandles)` without recreating the chart.
  3. **Overlay Hook (Runs on Trade Selection)**:
     Draws horizontal price lines using `series.createPriceLine()` for **Entry**, **Stop Loss**, and **Take Profit**, and cleans them up with `series.removePriceLine()` when the user switches trades or markets.

---

### 2.4 Decoupled State & Event Routing
* **What it is**: Preventing two distinct user intents from sharing a single state variable.
* **The Problem We Fixed**:
  - *Intent A*: "I want to select a trade to see its entry and SL on the chart."
  - *Intent B*: "I want to open the deep trade diagnostic audit modal."
  - When both relied on a single `selectedTrade` variable, clicking a trade opened a full-screen modal that covered the chart!
* **The Architecture**:
  - `selectedTradeId`: Stores which trade is active on the chart.
  - `selectedSymbol`: Stores which market is currently being viewed.
  - `inspectingTrade`: Dedicated state for opening the modal.
  - Clicking the trade card selects it for the chart; clicking the dedicated **Audit/Info icon** opens the modal without interrupting chart inspection.

---

### 2.5 Schema Adapter Pattern & Data Normalization
* **What it is**: Transforming raw backend API responses into clean, strongly-typed internal TypeScript interfaces.
* **How it is used here**:
  - CISD outputs `snake_case` keys: `trade_id`, `pnl_usd`, `entry_price`.
  - Liquidity Transfer historically outputs `PascalCase` CSV keys: `Timestamp`, `Entry`, `SL`, `Exit Price`.
  - In [`src/api/adapters/cisd.ts`](file:///e:/backtest/frontend/src/api/adapters/cisd.ts) and [`src/api/adapters/liquidityTransfer.ts`](file:///e:/backtest/frontend/src/api/adapters/liquidityTransfer.ts), adapters normalize both shapes into a single unified `Trade` interface:
  ```typescript
  export interface Trade {
    id: string;
    symbol: string;
    direction: 'LONG' | 'SHORT';
    entryPrice: number;
    slPrice: number;
    tpPrice: number;
    pnlUsd: number;
    result: 'WIN' | 'LOSS' | 'OPEN';
    openedAt: string;
    closedAt?: string;
  }
  ```
* **Why**: The UI components never have to write ugly conditionals like `trade.entry_price ?? trade.Entry`. The adapter boundary insulates the frontend from backend changes.

---

### 2.6 URL-Synchronized State Persistence
* **What it is**: Syncing primary UI state with browser URL search parameters without page reloads.
* **How it is used here** in [`App.tsx`](file:///e:/backtest/frontend/src/App.tsx):
  ```typescript
  const [activeTab, setActiveTab] = useState<string>(() => {
    const params = new URLSearchParams(window.location.search);
    return params.get('model') ?? DEFAULT_MODEL_ID;
  });

  const handleSelectTab = (tab: string) => {
    setActiveTab(tab);
    const url = new URL(window.location.href);
    url.searchParams.set('model', tab);
    window.history.replaceState({}, '', url.toString());
  };
  ```
* **Why**:
  - The user can bookmark `http://localhost:5173/?model=liquidity_transfer` or `?model=compare` and reload directly into that view.
  - Using `window.history.replaceState` updates the URL without pushing unnecessary browser back-button history entries.

---

### 2.7 Accessible Modals & Focus Control
* **What it is**: Designing modals according to W3C WAI-ARIA modal accessibility guidelines.
* **How it is used here** in [`src/features/sidebar/TradeDetailModal.tsx`](file:///e:/backtest/frontend/src/features/sidebar/TradeDetailModal.tsx):
  - `role="dialog"`, `aria-modal="true"`, and `aria-labelledby="trade-detail-title"`.
  - **Escape Key Listener**: Pressing `ESC` triggers `onClose()`.
  - **Backdrop Dismissal**: Checks `e.target === e.currentTarget` so clicking the dark backdrop closes the modal, but clicking inside the modal content does not trigger close.

---

### 2.8 Financial UI Tokens & Tabular Numerics
* **What it is**: Styling numbers in financial dashboards so rapidly changing values do not cause layout shifting or jitter.
* **How it is used here**:
  - **JetBrains Mono**: Used for all prices, percentages, timestamps, and balance figures.
  - **CSS `tabular-nums`**: Enforces equal character widths for all digits (0–9), so a price changing from `98.11` to `98.00` never jitters horizontally.
  - **Semantic Color Coding**:
    - Emerald (`#10b981`) for profits and long setups.
    - Rose (`#f43f5e`) for losses, stop losses, and short setups.
    - Sky (`#38bdf8`) for execution entries.

---

### 2.9 Production Dead-Code Elimination (DCE)
* **What it is**: Ensuring developer-only diagnostics tools do not bloat production bundles or expose internal state to external users.
* **How it is used here** in [`src/features/debug/DebugPanel.tsx`](file:///e:/backtest/frontend/src/features/debug/DebugPanel.tsx):
  ```typescript
  if (!import.meta.env.DEV) {
    return null;
  }
  ```
* **Why**: Modern bundlers (Vite / Rollup) evaluate `import.meta.env.DEV` as `false` during `npm run build` and automatically prune the entire AST branch from the final JavaScript output.

---

### 2.10 Modern Testing Architecture (Vitest & Strict Types)
* **What it is**: Testing math formulas, query polling, and schema transformations in isolation.
* **How it is used here**:
  - [`src/lib/__tests__/math.test.ts`](file:///e:/backtest/frontend/src/lib/__tests__/math.test.ts): Tests R-multiple formulas, win rates, and equity curve generators.
  - [`src/api/__tests__/adapters.test.ts`](file:///e:/backtest/frontend/src/api/__tests__/adapters.test.ts): Verifies normalization of CISD and Liquidity Transfer schemas.
  - **Zero Type Loopholes**: Strict TypeScript configuration (`"noImplicitAny": true`, `"strict": true`) ensuring no `any` types slip through.

---

## 3. Python Backend & Quantitative Engine Concepts

### 3.1 Zero-Dependency HTTP Server (`http.server`)
* **What it is**: Using Python’s built-in standard library `http.server.BaseHTTPRequestHandler` instead of heavy web frameworks like Flask or FastAPI.
* **How it is used here** in [`api_server.py`](file:///e:/backtest/api_server.py):
  ```python
  class ChallengeAPIHandler(BaseHTTPRequestHandler):
      def do_GET(self):
          parsed = urlparse(self.path)
          path = parsed.path.rstrip("/")
          ...
  ```
* **Why**:
  - Runs in any standard Python environment without needing `pip install uvicorn fastapi`.
  - Zero startup latency (< 50ms) and minimal memory footprint (< 15MB RAM).
  - Explicit control over HTTP headers and CORS (`Access-Control-Allow-Origin: *`).

---

### 3.2 In-Memory TTL Cache Pattern
* **What it is**: Storing frequently accessed third-party exchange data in RAM with a short Time-To-Live (TTL) expiration timestamp.
* **The Problem**: Multiple browser tabs polling `GET /api/live_candles` every 15 seconds would quickly trigger Binance’s HTTP 429 (Too Many Requests) IP ban.
* **How it is used here** in [`api_server.py`](file:///e:/backtest/api_server.py):
  ```python
  _CANDLE_CACHE = {} # (symbol, tf) -> (timestamp, data)
  _CANDLE_TTL = 10   # seconds

  def fetch_candles_json(symbol: str, tf: str):
      now = time.time()
      cache_key = (symbol, tf)
      if cache_key in _CANDLE_CACHE:
          cached_time, cached_data = _CANDLE_CACHE[cache_key]
          if now - cached_time < _CANDLE_TTL:
              return cached_data # Return cached data instantly
      ...
  ```
* **Why**: Guarantees that no matter how many frontend clients or tabs are active, the backend never queries Binance more than once every 10 seconds per symbol/timeframe.

---

### 3.3 Multi-Process Fleet Supervision (`subprocess` + Threads)
* **What it is**: Supervising multiple autonomous bot processes simultaneously from a single parent terminal.
* **How it is used here** in [`run_challenge_fleet.py`](file:///e:/backtest/run_challenge_fleet.py):
  ```python
  proc = subprocess.Popen(
      [sys.executable, "challenge_trader.py", "--model", model_id],
      stdout=subprocess.PIPE,
      stderr=subprocess.STDOUT,
      text=True,
      bufsize=1,
  )
  ```
* **Tagged Console Multiplexing**:
  Spawns background daemon threads to read stdout line-by-line and prepend colored tags (`[CISD]` vs `[LIQUIDITY]`) so you can monitor both bots side-by-side in one terminal window.
* **Graceful Teardown**:
  Traps `SIGINT` (Ctrl+C) to terminate both child processes cleanly without leaving orphaned Python processes running in the background.

---

### 3.4 Atomic State Persistence (`os.replace`)
* **What it is**: Writing data to a temporary file first, then atomically swapping it into place.
* **The Problem**: If a bot process is terminated (or power is lost) while writing to `challenge_state.json`, the file will be truncated and corrupted.
* **How it is used here** in [`challenge_trader.py`](file:///e:/backtest/challenge_trader.py):
  ```python
  tmp_file = STATE_FILE + ".tmp"
  with open(tmp_file, "w") as f:
      json.dump(state, f, indent=2)
  os.replace(tmp_file, STATE_FILE) # POSIX / Windows atomic swap
  ```
* **Why**: The operating system guarantees that `os.replace` either completes fully or does not execute at all. The live state file is never left half-written.

---

### 3.5 Dual-Storage Strategy (Mutable State vs. Immutable Ledger)
* **What it is**: Separating transient runtime state from historical audit logs.
* **How it is used here**:
  1. **JSON (`exports/challenge_state_<model>.json`)**:
     Stores the *current mutable state*: current balance, peak balance, scan count, and list of currently open positions. Rewritten on every update.
  2. **CSV (`exports/challenge_trades_<model>.csv`)**:
     Acts as an *immutable append-only ledger*: records closed trades with entry, exit, PnL, duration, and regime. Lines are only appended, never overwritten.

---

### 3.6 Parameterized Strategy Dispatcher
* **What it is**: Reusing a single unified trading execution engine across different algorithmic models.
* **How it is used here** in [`challenge_trader.py`](file:///e:/backtest/challenge_trader.py):
  ```python
  parser.add_argument("--model", choices=["cisd", "liquidity_transfer"], default="cisd")
  ```
  Calling `python challenge_trader.py --model cisd` dynamically rebinds:
  - `STATE_FILE = "exports/challenge_state_cisd.json"`
  - `TRADE_LOG  = "exports/challenge_trades_cisd.csv"`
  - `EVENT_LOG  = "exports/challenge_events_cisd.log"`
* **Why**: Eliminates copy-pasted trader code. Both models share the exact same risk checks, order execution logic, and break-even rules.

---

## 4. Morning Study Checklist & Self-Quiz

Use these questions when reviewing this morning to test your mental model:

1. **React State Flow**: If you click a button in a child component and nothing updates on screen, what are the three checkpoints you trace to find the break?
2. **Canvas Lifecycle**: Why do we separate the TradingView `createChart()` initialization from the `series.setData()` updates into two different `useEffect` hooks?
3. **Adapter Design**: What is the advantage of using the Adapter Pattern in `src/api/adapters/` instead of handling raw backend property names directly inside JSX components?
4. **Rate Limiting**: How does the in-memory TTL cache in `api_server.py` protect the system from getting banned by Binance's rate limiter?
5. **Atomic Writes**: Why is writing to a `.tmp` file and calling `os.replace()` safer than directly writing to `challenge_state.json` with `open("w")`?
6. **URL State**: Why did we use `window.history.replaceState` instead of `window.history.pushState` when switching model tabs?

---

*Document Created: November 06, 2026*  
*Repository: `e:\backtest`*
