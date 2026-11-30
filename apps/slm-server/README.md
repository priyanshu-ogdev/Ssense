# Ssense SLM Server — Architecture & Deployment Guide

> **Enterprise-Grade, On-Premise Small Language Model (SLM) Server for DPDP Act 2023 Compliance Auditing & Privacy Copilot**

The **Ssense SLM Server** provides private, local compliance intelligence. It executes the legal evaluation pipeline for the **Ssense Chrome Extension**, performing automated privacy policy compliance audits against the Indian **Digital Personal Data Protection (DPDP) Act 2023**, generating structured violation reports, and powering real-time RAG-augmented legal chat — **100% on your own infrastructure with zero external API dependencies or data leakage**.

---

## Table of Contents

1. [System Architecture](#system-architecture)
   - [Architectural Principles](#architectural-principles)
   - [End-to-End System Topology](#end-to-end-system-topology)
   - [Core Subsystem Breakdown](#core-subsystem-breakdown)
2. [Project Layout](#project-layout)
3. [Hardware Profiles & Requirements](#hardware-profiles--requirements)
4. [Step-by-Step Setup Walkthrough](#step-by-step-setup-walkthrough)
   - [Step 1: Host Prerequisites](#step-1-host-prerequisites)
   - [Step 2: Environment Configuration](#step-2-environment-configuration)
   - [Step 3: Launching the Server (Build Once, Start Instantly)](#step-3-launching-the-server)
   - [Step 4: Health Check & Telemetry Verification](#step-4-health-check--telemetry-verification)
   - [Deploying on Another Computer or AWS EC2](#deploying-on-another-computer-or-aws-ec2)
5. [Worldwide Global Accessibility & Cloudflare Setup](#worldwide-global-accessibility--cloudflare-setup)
   - [Workflow A: Quick Zero-Config Tunnel (Ephemeral Domain)](#workflow-a-quick-zero-config-tunnel-ephemeral-domain)
   - [Workflow B: Named Cloudflare Tunnel (Bought Custom Domain)](#workflow-b-named-cloudflare-tunnel-bought-custom-domain)
   - [Workflow C: Direct Nginx TLS / LAN Access](#workflow-c-direct-nginx-tls--lan-access)
   - [Verifying Public Cloudflare Edge Connectivity](#verifying-public-cloudflare-edge-connectivity)
6. [Extension Handshake & Client Registration](#extension-handshake--client-registration)
7. [API Reference](#api-reference)
   - [Public Endpoints](#public-endpoints)
   - [Authenticated Endpoints (HMAC-SHA256)](#authenticated-endpoints-hmac-sha256)
   - [Admin Endpoints](#admin-endpoints)
8. [Database Schema & Persistence](#database-schema--persistence)
   - [Dual Database Architecture](#dual-database-architecture)
   - [Live Backups & Zero-Downtime Migration](#live-backups--zero-downtime-migration)
   - [Multi-Instance Synchronization](#multi-instance-synchronization)
9. [Environment Variables Reference](#environment-variables-reference)
10. [Verification & Testing Suite](#verification--testing-suite)
11. [NVIDIA Jetson AGX Spark Optimization Guide](#nvidia-jetson-agx-spark-optimization-guide)
12. [Production Deployment Checklist & Operations](#production-deployment-checklist--operations)

---

## System Architecture

### Architectural Principles

The server is engineered around five fundamental design invariants:

1. **Zero-Hop In-Process Inference**: FastAPI and the vLLM engine run in a single unified process. By avoiding gRPC, IPC sockets, or HTTP hops between the web server and inference engine, Time-To-First-Token (TTFT) is minimized.
2. **Multi-LoRA Dynamic Multiplexing**: A single base model (`Qwen2.5-Coder-7B-Instruct`) simultaneously serves two low-rank adapters (`audit_lora` for structured DPDP extraction and `chatbot_lora` for conversational legal guidance) with zero memory swapping overhead.
3. **Hybrid RAG (Dense BGE + Sparse BM25 + RRF)**: Combines exact lexical matching (for statutory section numbers, legal clauses, and statutory citations) with dense vector semantic search (for conceptual privacy violations and paraphrased policies). Merged via Reciprocal Rank Fusion.
4. **Adaptive Admission & Coalescing**: Prevents out-of-memory (OOM) crashes under heavy load through an adaptive queue. Duplicate in-flight audit requests for the same domain are automatically coalesced, running inference once and broadcasting results across all waiting clients.
5. **Zero-Trust Cryptographic Shield**: Every request is authenticated using HMAC-SHA256 signatures, sliding-window timestamps, nonce replay checks, Shannon entropy prompt-injection filters, and ChatML delimiter sanitization.

### End-to-End System Topology

```mermaid
flowchart TB
    subgraph ClientLayer["Client Layer (Remote Laptops Worldwide)"]
        Ext["Ssense Chrome Extension
(MV3 Service Worker + Sidepanel UI)"]
    end

    subgraph IngressLayer["Ingress & Transport Layer"]
        CF["Cloudflare Tunnel
(cloudflared daemon)"]
        Nginx["Nginx Reverse Proxy
(TLS Termination + SSE Streaming)"]
    end

    subgraph SecurityLayer["Security Shield (security.py)"]
        HMAC["HMAC-SHA256 Signature Validator
(X-Ssense-Signature / Nonce / Timestamp)"]
        Entropy["Shannon Entropy Filter
(Adversarial / Injection Detection)"]
        Sanitize["ChatML Delimiter Guard
(Tag Stripping & Schema Repair)"]
    end

    subgraph OrchestrationLayer["Concurrency & Memory Orchestrator (memory_orchestrator.py)"]
        Admission["Adaptive Admission Queue
(Load Shedding + Backpressure)"]
        Coalesce["In-Flight Request Coalescer
(De-duplicates identical domain audits)"]
        RateLimit["Sliding Window Rate Limiter
(Redis backed with In-Memory fallback)"]
    end

    subgraph CoreEngine["Unified In-Process Inference & RAG"]
        subgraph Engine["vLLM Async Engine (engine.py)"]
            BaseModel["Qwen2.5 Base Model
(PagedAttention KV-Cache)"]
            AuditLoRA["audit_lora (Structured DPDP)"]
            ChatLoRA["chatbot_lora (Legal Assistant)"]
        end
        subgraph RAG["Hybrid RAG Engine (rag_engine.py)"]
            Dense["BGE Embeddings (safetensors mmap)"]
            Sparse["BM25 Lexical Index"]
            RRF["Reciprocal Rank Fusion (RRF)"]
        end
    end

    subgraph PersistenceLayer["Dual Database Persistence (Host Bind-Mount ./data/db)"]
        AuditDB[("ssense_audit_cache.db
(WAL Mode, 90-Day TTL, LRU)")]
        UserDB[("ssense_users.db
(WAL Mode, Users, Devices, Dynamic IPs)")]
        DBSync["db_sync.py
(WAL-Safe Snapshot Sync & Migration)"]
    end

    Ext -->|"HTTPS (No port forwarding)"| CF
    Ext -->|"Direct HTTPS / LAN"| Nginx
    CF -->|"Reverse Proxy :8000"| SecurityLayer
    Nginx -->|"Proxy Pass :8000"| SecurityLayer

    SecurityLayer --> HMAC --> Entropy --> Sanitize --> OrchestrationLayer
    OrchestrationLayer --> Admission --> Coalesce --> RateLimit --> CoreEngine

    CoreEngine <--> RAG
    CoreEngine --> AuditDB
    SecurityLayer --> UserDB
    AuditDB <--> DBSync
    UserDB <--> DBSync
```

### Core Subsystem Breakdown

| Subsystem | Source File | Core Responsibilities |
|---|---|---|
| **API & Lifespan** | `main.py` | FastAPI application, lifecycle hooks, SSE streaming endpoints, admin tools, Prometheus metrics. |
| **Inference Engine** | `engine.py` | vLLM `AsyncLLMEngine` initialization, Multi-LoRA multiplexing, per-profile KV-cache tuning, prompt caching. |
| **Security Shield** | `security.py` | HMAC-SHA256 signature verification, replay protection (timestamp + nonce), Shannon entropy scanner, ChatML sanitization, JSON schema auto-repair. |
| **Memory Orchestrator** | `memory_orchestrator.py` | Admission queue with backpressure, concurrency throttling, in-flight request coalescing, task lifecycle management. |
| **Hybrid RAG** | `rag_engine.py` | DPDP Act 2023 section retrieval, in-memory BM25 lexical search + dense BGE vector search (`safetensors` zero-copy mmap), reciprocal rank fusion. |
| **Audit Cache Store** | `audit_store.py` | SQLite audit result cache, 90-day TTL, SHA-256 policy text hashing, in-memory LRU fast path, WAL journaling. |
| **User & Device Registry** | `user_store.py` | User onboarding, Google account linking, API key & HMAC secret provisioning, device registration, dynamic IP roaming history. |
| **Database Sync** | `db_sync.py` | Safe WAL vacuum snapshot generation, automatic startup import for fresh instances, zero-downtime backups. |
| **Policy Ingestion** | `policy_fetcher.py` | Async streaming HTTP fetcher, HTML boiler-plate stripping, main-content extraction, privacy policy text normalization. |
| **Session Manager** | `multi_user_session.py` | Multi-turn conversational context buffers, per-user session isolation, LRU eviction. |
| **Distributed Limiter** | `redis_limiter.py` | Redis-backed sliding-window rate limiting with automatic, seamless fallback to in-memory tracking. |

---

## Project Layout

```
apps/slm-server/
|-- main.py                     # FastAPI application entry point, lifespan, all REST/SSE endpoints
|-- engine.py                   # In-process vLLM async engine, Multi-LoRA manager, KV-cache tuning
|-- security.py                 # HMAC verification, Shannon entropy filter, schema auto-repair
|-- rag_engine.py               # Hybrid RAG engine (BM25 + BGE safetensors mmap + RRF)
|-- memory_orchestrator.py      # Admission queue, in-flight request coalescer, concurrency manager
|-- audit_store.py              # SQLite audit cache (WAL mode, 90-day TTL, LRU hot cache)
|-- user_store.py               # SQLite user/device registry, credential provisioning, IP tracker
|-- db_sync.py                  # WAL-safe DB snapshot export/import for multi-instance sync
|-- policy_fetcher.py           # Async privacy policy HTML fetcher and clean text extractor
|-- multi_user_session.py       # Per-user conversational multi-turn chat session memory
|-- redis_limiter.py            # Redis distributed rate limiter with automatic in-process fallback
|-- sitecustomize.py            # Runtime bootstrapping (UTF-8 encoding, platform workarounds)
|
|-- Dockerfile.gpu              # Discrete NVIDIA CUDA base + vLLM (Datacenter / Workstation)
|-- Dockerfile.jetson           # NVIDIA L4T base + vLLM for Jetson AGX Spark / Orin (JetPack 6)
|-- Dockerfile.cpu              # Python slim base + vLLM CPU backend with OpenMP / AVX-512
|-- docker-compose.yml          # Multi-profile orchestration (gpu, jetson, cpu, tunnel, redis)
|-- docker-entrypoint.sh        # Container init: ownership validation, profile detection, gosu drop
|-- .env.example                # Comprehensive template of all configuration variables
|
|-- nginx/
|   |-- nginx.gpu.conf          # Nginx configuration tuned for GPU profile (high worker limits)
|   |-- nginx.jetson.conf       # Nginx configuration tuned for Jetson AGX unified memory
|   |-- nginx.cpu.conf          # Nginx configuration tuned for CPU thread allocation
|   |-- certs/                  # SSL certificate mount directory (ssense.crt, ssense.key)
|
|-- scripts/
|   |-- generate_keys.sh        # Server-side cryptographic key generator (API keys, HMAC, admin token)
|   |-- deploy.sh               # Bash deployment script with hardware auto-detection (Linux/macOS)
|   |-- deploy.ps1              # PowerShell deployment script for Windows environments
|   |-- run.sh                  # Lifecycle management & automated cryptographic key generator
|   |-- start_lab_tunnel.py     # Zero-config Cloudflare Quick Tunnel & auto .env synchronizer
|   |-- backup_db.sh            # Live non-disruptive WAL-safe database backup utility
|   |-- migrate_db.sh           # Cross-host database migration utility via rsync
|   |-- install_torch.sh        # Platform-specific PyTorch / CUDA wheel installer helper
|   |-- test_e2e_audit.py       # End-to-end audit smoke test client
|   |-- batch_test.py           # Concurrent multi-site compliance evaluation harness
|
|-- schemas/
|   |-- dpdp_schema.json        # Official DPDP Act 2023 JSON Schema for audit validation
|   |-- dpdp_act_tree.json      # Structured hierarchical section tree for RAG indexing
|
|-- data/
|   |-- db/                     # Host bind-mount directory for SQLite databases
|       |-- ssense_audit_cache.db
|       |-- ssense_users.db
|
|-- tests/
|   |-- test_server_security.py # Unit tests for HMAC, replay window, entropy, schema repair
|   |-- test_user_store_and_auth.py # Unit tests for UserStore, registration, handshake, dynamic IP
|   |-- test_clean_report.py    # Unit tests for audit report cleansing & validation
```

---

## Hardware Profiles & Requirements

The server includes a **Universal Dynamic Partitioning Engine** that adapts to any deployment topology. All profiles execute the **exact same** base model (`Qwen2.5-7B-Instruct`) and dual LoRA adapters without quantization loss:

| Profile | Target Hardware | Engine Backend | Memory Strategy | Concurrency Ceiling |
|---|---|---|---|---|
| **`gpu`** | High-VRAM NVIDIA Datacenter GPUs (A100, H100, RTX 3090/4090, L40S $\ge 16\text{ GB}$) | vLLM `AsyncLLMEngine` | 100% in VRAM with PagedAttention KV pool | 220 slots, 20,000 queue depth |
| **`hybrid`** | Discrete GPUs with $< 16\text{ GB}$ VRAM (RTX 3060 12GB, RTX 3070/4060 8GB) | HuggingFace + `accelerate` | Dynamic layer partitioning: ~70% on CUDA, ~30% in host RAM, dedicated VRAM reserved for KV cache | 32 slots, 1,000 queue depth |
| **`jetson`** | NVIDIA Jetson AGX Spark / Orin (JetPack 6, L4T r36.x unified memory) | vLLM or Unified Partitioned HF | Unified LPDDR5 memory pool with safety headroom cap | 14 slots, 500 queue depth |
| **`cpu`** | Cloud CPU VMs, Intel Xeon, AMD EPYC (no GPU acceleration) | Native Multi-Threaded HF | 100% host RAM with Prompt Lookup Decoding & KV prefix pre-warm | 7 slots, 300 queue depth |

> 💡 **Automatic Hardware Adaptation (`auto`)**:
> If launched with `SSENSE_COMPUTE_PROFILE=auto` (or `gpu` on an RTX 3060 12GB), the server probes total VRAM at boot. Since a BF16 7B model requires ~15.2 GB, selecting `gpu` on a 12GB card automatically routes to the `hybrid` dynamic partitioner instead of crashing with a VRAM OOM error.

### Hardware Minimums & Recommendations

* **Discrete NVIDIA GPU Server (Full VRAM)**:
  * Minimum: 16 GB VRAM (RTX 4080 / RTX 3090 / A4000).
  * Recommended: 24 GB+ VRAM (RTX 3090/4090, A5000, A100).
* **Workstation / Laptop GPU (Dynamic Hybrid Partitioning)**:
  * Minimum: 8 GB or 12 GB VRAM (RTX 3060, RTX 4060/4070) + 24 GB host RAM.
  * Dynamically partitions weights between VRAM and system RAM while strictly reserving ~2.4 GB VRAM for the KV cache.
  * Tunable via `SSENSE_GPU_MAX_MEMORY` (e.g. `9.2GiB`) and `SSENSE_CPU_MAX_MEMORY` (e.g. `24GiB`).
* **NVIDIA Jetson AGX Spark / Orin (Unified Memory)**:
  * Minimum: 32 GB 128-bit LPDDR5 unified memory.
  * Recommended: 64 GB unified memory.
  * Storage: NVMe SSD with at least 50 GB free space for base weights and cache.
* **Pure CPU Server**:
  * Minimum: 8 physical x86_64 cores with AVX2/AVX-512 support, 32 GB DDR4/DDR5 RAM.
  * Recommended: 16+ cores (Intel Sapphire Rapids or AMD EPYC 9004), 64 GB RAM.

---

## Step-by-Step Setup Walkthrough

### Step 1: Host Prerequisites

Ensure your host machine has Docker 24.0+ and the Docker Compose v2 plugin installed.

* **On Linux / AGX Spark**:
  ```bash
  docker --version
  docker compose version
  ```
  For NVIDIA GPUs / Jetson, verify the NVIDIA Container Runtime:
  ```bash
  # For discrete GPUs:
  nvidia-smi
  docker run --rm --gpus all nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi

  # For Jetson (AGX Spark):
  cat /etc/nv_tegra_release
  docker run --rm --runtime nvidia nvcr.io/nvidia/l4t-base:r36.2.0 nvidia-smi
  ```

### Step 2: Environment Configuration

Navigate to the `apps/slm-server` directory:

```bash
cd apps/slm-server
```

You can automatically generate or complete your `.env` file with secure cryptographic server-side keys by running:

```bash
chmod +x generate_keys.sh
./generate_keys.sh
```

*(You can also run `./generate_keys.sh --force` to rotate keys, or `./generate_keys.sh --show` to display existing keys.)*

The script automatically detects if `.env` or any server-side keys (`SSENSE_API_KEYS`, `SSENSE_HMAC_SECRET`, `SSENSE_ADMIN_TOKEN`) are missing or empty, generates cryptographically secure urlsafe secrets, safely updates `.env` in-place, and prints out the connection details to share with friends or paste into the Chrome Extension.

Alternatively, you can copy `.env.example` manually:

```bash
cp .env.example .env
```

Generate two high-entropy cryptographic keys and paste them into `.env`:

```bash
# Generate SSENSE_API_KEYS (32-byte urlsafe secret)
python3 -c "import secrets; print(secrets.token_urlsafe(32))"

# Generate SSENSE_HMAC_SECRET (48-byte urlsafe secret)
python3 -c "import secrets; print(secrets.token_urlsafe(48))"
```

Configure your initial `.env` variables:
```ini
SSENSE_ENV=production
SSENSE_API_KEYS=your_generated_api_key_here
SSENSE_HMAC_SECRET=your_generated_hmac_secret_here
SSENSE_ALLOWED_ORIGINS=*
SSENSE_ALLOW_REGISTRATION=true
```

> **Security Note**: Never commit `.env` to git. In production, restrict `SSENSE_ALLOWED_ORIGINS` to your extension's Chrome Extension ID (`chrome-extension://<id>`).

### Step 3: Launching the Server (Build Once, Start Instantly)

The Ssense Docker stack is architected around a **Build-Once & Instant Start** workflow:
* **First Run / Fresh Machine**: Docker Compose automatically builds the local project image (e.g. `slm-server-slm-server-cpu`) using BuildKit pip caching.
* **Subsequent Launches**: Running `docker compose up -d` starts the containers in **< 1 second** directly from the local cached build.
* **Live Code Reloading**: The repository code is bind-mounted directly (`.:/app:rw`), so changes to Python files take effect immediately inside the container **without rebuilding**.
* **Zero Remote Registry Dependencies**: The configuration relies purely on local image builds. It **never** pulls from Docker Hub, eliminating `pull access denied for ssense-slm-server` or `docker login` errors.

#### Method A: Automated Hardware Detection (Recommended)

The deployment script auto-detects whether your system is an NVIDIA Jetson AGX, a discrete GPU host, or a CPU machine:

* **On Linux / Jetson / macOS**:
  ```bash
  chmod +x scripts/deploy.sh
  ./scripts/deploy.sh          # Instant start using local cached build
  ./scripts/deploy.sh --build  # Rebuild image (only if dependencies change)
  ```
* **On Windows (PowerShell)**:
  ```powershell
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
  .\scripts\deploy.ps1         # Instant start using local cached build (< 1s)
  .\scripts\deploy.ps1 -Build  # Rebuild image (only if dependencies change)
  ```

#### Method B: Explicit Profile Launch via Docker Compose

To start a specific profile directly:

```bash
# CPU-Only Host (Intel / AMD / Cloud VPS):
docker compose --profile cpu up -d

# NVIDIA Discrete GPU (Datacenter / Workstation):
docker compose --profile gpu up -d

# NVIDIA Jetson AGX Spark / Orin:
docker compose --profile jetson up -d
```

> **Note on Rebuilding**: Only pass `--build` when you modify `requirements*.txt` or a `Dockerfile`:
> ```bash
> docker compose --profile cpu up --build -d
> ```

### Step 4: Health Check & Telemetry Verification

Wait for initial weight loading into memory (typically 30–60 seconds on first model load). Verify the health endpoint:

```bash
curl -s http://localhost:8000/health | python3 -m json.tool
```

**Expected Healthy Response**:
```json
{
  "status": "online",
  "engine_ready": true,
  "compute_profile": "cpu",
  "backend": "transformers",
  "rag_ready": true,
  "models_dir": "/app/models",
  "active_inferences": 0,
  "queue_depth": 0,
  "audit_cache": {
    "total_cached_domains": 11,
    "memory_cached": 11
  },
  "uptime_seconds": 45.2
}
```

---

## Deploying on Another Computer or AWS EC2

Setting up Ssense SLM Server on a new developer workstation, an AWS EC2 instance (e.g. `c6i.2xlarge` for CPU or `g5.xlarge` for GPU), or an on-premise server takes less than 3 minutes:

### 1. Prerequisites on Target Host
Ensure Git and Docker (with Docker Compose v2) are installed:
```bash
# Ubuntu / Debian
sudo apt-get update && sudo apt-get install -y git docker.io docker-compose-v2
sudo usermod -aG docker $USER && newgrp docker
```
*(For GPU instances on AWS, also install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).)*

### 2. Clone Repository
```bash
git clone https://github.com/priyanshu-ogdev/Ssense.git
cd Ssense/apps/slm-server
```

### 3. Generate Cryptographic Environment Keys
Run the zero-dependency key generator to initialize your `.env`:
```bash
chmod +x scripts/generate_keys.sh
./scripts/generate_keys.sh
```
This automatically provisions `SSENSE_API_KEYS`, `SSENSE_HMAC_SECRET`, and `SSENSE_ADMIN_TOKEN`.

### 4. Launch the Server
```bash
# On CPU instances (e.g. t3.xlarge, c6i.2xlarge, general Linux):
docker compose --profile cpu up -d

# On GPU instances (e.g. EC2 g4dn, g5 with NVIDIA GPU):
docker compose --profile gpu up -d
```
Docker Compose builds the local image once and starts the microservice. No `docker login` is required.

### 5. Verify & Connect
```bash
curl http://127.0.0.1:8000/health
```
All persistent audit data and user accounts are safely stored in `./data/db` on the host filesystem and survive reboots and container upgrades.

---

## Worldwide Global Accessibility & Cloudflare Setup

When running the server in your lab, home, or cloud instance, client laptops and the Ssense Chrome Extension worldwide need to connect securely over HTTPS. You can use an **ephemeral random domain** for testing, or a **bought custom domain** for production. The Docker setup includes a built-in Cloudflare `tunnel` service.

### Workflow A: Quick Zero-Config Tunnel (Ephemeral Domain)

Use this workflow while testing or developing before purchasing a domain. It creates a temporary public HTTPS URL on Cloudflare Edge using the built-in Docker service:

1. **Launch the SLM Server with the Tunnel Profile**:
   Start your hardware profile along with the tunnel (e.g., for GPU):
   ```bash
   docker compose --profile gpu-tunnel up -d
   ```
   *(Use `cpu-tunnel` or `jetson-tunnel` depending on your hardware).*

2. **Extract the Random Domain Name**:
   Cloudflared automatically generates a random `.trycloudflare.com` domain. To find it, view the tunnel container's logs:
   ```bash
   docker logs ssense-cloudflared-tunnel 2>&1 | grep "trycloudflare.com"
   ```
   You will see an output like:
   `https://participated-weighted-desktop-miscellaneous.trycloudflare.com`

3. **Configure the Extension**:
   Copy this URL and set it as `SSENSE_PUBLIC_URL` in your server's `.env`, and as `VITE_SSENSE_SERVER_URL` in the Chrome extension's `.env.production` before building the extension.
   *(Note: This URL changes every time the tunnel container restarts.)*

### Workflow B: Named Cloudflare Tunnel (Bought Custom Domain)

When you purchase a custom domain (e.g. `yourdomain.com` or `api.yourdomain.com`), set up a permanent Cloudflare Named Tunnel that never changes:

1. **Buy and configure domain in Cloudflare**:
   - Purchase your domain from Cloudflare Registrar, Namecheap, GoDaddy, etc.
   - In Cloudflare Dashboard, navigate to **Zero Trust** > **Networks** > **Tunnels** > **Create a Tunnel**.
   - Name the tunnel (e.g., `ssense-production-tunnel`).
   - Copy the Tunnel Token provided by Cloudflare.
   - Under **Public Hostnames**, add:
     - **Subdomain**: `api` (or `slm`)
     - **Domain**: `yourdomain.com`
     - **Service Type**: `HTTP`
     - **URL**: `localhost:8000` (or `127.0.0.1:8000`)

2. **Configure `.env`**:
   In `apps/slm-server/.env`, set:
   ```ini
   CLOUDFLARE_TUNNEL_TOKEN=eyJhIjoi...your_cloudflare_token_here...
   SSENSE_PUBLIC_URL=https://api.yourdomain.com
   ```
   *(When `CLOUDFLARE_TUNNEL_TOKEN` is set, the Docker container automatically switches from Quick Tunnel mode to Named Tunnel mode).*

3. **Launch Docker Stack with Combined Tunnel Profile**:
   ```bash
   # On CPU host:
   docker compose --profile cpu-tunnel up -d

   # On Discrete GPU host:
   docker compose --profile gpu-tunnel up -d

   # On Jetson AGX Spark:
   docker compose --profile jetson-tunnel up -d
   ```
   This starts the SLM server, Redis, Nginx, and the official `cloudflare/cloudflared` container simultaneously.

4. **Verify Your Custom Domain Connection**:
   You can verify the connection is active by pinging the tunnel's health endpoint over the public internet:
   ```bash
   curl -s https://api.yourdomain.com/health
   ```

### Workflow C: Direct Nginx TLS / LAN Access

For local intranet or air-gapped deployments:

1. Generate or place your TLS certificates in `nginx/certs/`:
   ```bash
   openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
     -keyout nginx/certs/ssense.key \
     -out nginx/certs/ssense.crt \
     -subj "/CN=ssense-server.local"
   ```
2. Clients connect directly to `https://<host-ip-or-hostname>`.

### Verifying Public Cloudflare Edge Connectivity

Use the automated verification suite [`scripts/verify_tunnel.py`](scripts/verify_tunnel.py) to check tunnel health at any time:

```bash
# 1. Test random ephemeral trycloudflare.com tunnel:
python scripts/verify_tunnel.py

# 2. Test bought custom domain tunnel:
python scripts/verify_tunnel.py --domain https://api.yourdomain.com
```

---

## Extension Handshake & Client Registration

When a user downloads and installs the Ssense Chrome Extension on their laptop, a seamless, one-time onboarding handshake occurs:

```mermaid
sequenceDiagram
    autonumber
    actor User as User Laptop
    participant Ext as Chrome Extension
    participant Server as Ssense SLM Server
    participant DB as ssense_users.db

    User->>Ext: Installs extension & opens popup
    Ext->>Server: GET /v1/auth/ping
    Server-->>Ext: 200 OK { registration_open: true, public_url: "..." }
    
    User->>Ext: Enters Name or Signs in with Google
    Ext->>Server: POST /v1/auth/register<br/>{ name, email, google_id, avatar_url, device_id, platform }
    Server->>DB: Check invite code & persist user, device, and client IP
    Server->>Server: Generate unique api_key and hmac_secret
    Server-->>Ext: 200 OK { api_key, hmac_secret, user_id, role }
    
    Ext->>Ext: Stores credentials in chrome.storage.local<br/>(ssense_api_key, ssense_hmac_secret, ssense_onboarded=true)
    
    Note over Ext, Server: Subsequent Protected Requests (Audits, Chat)
    Ext->>Server: POST /v1/audit/by-url (Signed with HMAC-SHA256 headers)
    Server-->>Ext: 200 OK (Compliance Report)
    
    Note over Ext, Server: Periodic Background Liveness & Dynamic IP Update
    Ext->>Server: POST /v1/auth/heartbeat (Device ID & client IP updated)
    Server-->>Ext: 200 OK { status: "alive" }
```

### Handshake Guarantees:
- **Zero Manual Key Entry**: Users do not need to copy and paste API keys into extension settings.
- **Dynamic IP Tracking**: When laptops change locations (e.g., home Wi-Fi to campus network), the `/v1/auth/heartbeat` endpoint updates the user's active IP in `ssense_users.db`.
- **Administrative Control**: Registration can be gated by invite codes (`SSENSE_INVITE_CODE`) or closed entirely (`SSENSE_ALLOW_REGISTRATION=false`).

---

## API Reference

### Public Endpoints

No authentication headers required.

#### `GET /health`
Returns complete real-time telemetry including inference engine status, compute profile, RAG index state, active inferences, queue depth, cache size, and server uptime.

#### `GET /v1/status`
Lightweight, memoized 5-second probe designed for high-frequency client polling and extension status indicators.

#### `GET /v1/auth/ping`
Public discovery endpoint. Returns server status, current public URL, version, and whether new client self-registration is enabled.

#### `POST /v1/auth/register`
Onboarding handshake endpoint. Registers new users and client devices.
* **Request Body (`RegisterRequest`)**:
  ```json
  {
    "name": "Jane Doe",
    "email": "jane.doe@university.edu",
    "google_id": "google-oauth2-10823...",
    "avatar_url": "https://lh3.googleusercontent.com/...",
    "device_name": "Jane's MacBook Pro",
    "device_id": "client-uuid-9876",
    "platform": "MacIntel",
    "invite_code": "optional-invite-code"
  }
  ```
* **Response**:
  ```json
  {
    "status": "registered",
    "user_id": "usr_9f8a7b6c",
    "api_key": "ssense_live_...",
    "hmac_secret": "sec_...",
    "role": "user",
    "server_url": "https://..."
  }
  ```

#### `GET /metrics`
Prometheus metrics scrape target for system observability.

---

### Authenticated Endpoints (HMAC-SHA256)

All protected endpoints require the following HTTP headers:

| Header | Description |
|---|---|
| `X-Ssense-API-Key` | API key assigned during registration or pre-shared key |
| `X-Ssense-Signature` | Hex-encoded HMAC-SHA256 of `METHOD:path:timestamp:nonce:body` using the HMAC secret |
| `X-Ssense-Timestamp` | Current UTC Unix millisecond timestamp (valid within 30s window) |
| `X-Ssense-Nonce` | Client-generated UUIDv4 (rejected if reused within replay window) |

#### `POST /v1/auth/heartbeat`
Updates dynamic IP records and refreshes device liveness.
* **Body**: `{"device_id": "client-uuid-9876", "device_name": "Jane's MacBook Pro"}`

#### `GET /v1/auth/me`
Retrieves current user profile, linked Google account data, registered devices, and recent IP history.

#### `POST /v1/audit/by-url`
Performs complete DPDP Act 2023 compliance auditing for a target domain by URL.
* **Body**:
  ```json
  {
    "domain": "example.com",
    "policyUrl": "https://example.com/privacy",
    "force_refresh": false
  }
  ```
* **Behavior**:
  1. Checks `ssense_audit_cache.db` for a valid, non-expired audit (< 90 days old). Returns immediately if cached.
  2. If uncached, checks the in-flight coalescer. If another client is currently auditing the same domain, awaits that inference and returns the shared result.
  3. Otherwise, fetches policy HTML via `policy_fetcher.py`, extracts clean text, runs RAG retrieval against statutory sections, and executes vLLM inference using `audit_lora`.
  4. Stores the structured audit in SQLite and returns the compliance JSON report.

#### `POST /v1/audit`
Legacy audit endpoint accepting raw extracted policy text in the payload body (`AuditByTextRequest`).

#### `GET /v1/audit/{domain}`
Retrieves existing cached compliance audit report for a specific domain.

#### `POST /v1/audit/{domain}/refresh`
Invalidates the cache and forces a fresh audit execution for the specified domain.

#### `POST /v1/chat/stream`
Server-Sent Events (SSE) streaming endpoint for RAG-augmented conversational privacy queries.
* **Body**:
  ```json
  {
    "domain": "example.com",
    "userPrompt": "Does this company sell my personal data to advertisers under the DPDP Act?",
    "responseMode": "concise"
  }
  ```
* **Response Modes**:
  - `concise`: Short, punchy summaries for quick reading in the sidepanel.
  - `detailed`: Comprehensive breakdown with bullet points and risk analysis.
  - `legal`: Formal legal opinion quoting exact statutory sections and penal provisions.

---

### Admin Endpoints

Requires `X-Ssense-Admin-Token: <your_token>` header or admin user role.

#### `GET /v1/admin/users`
Returns a list of all registered users, linked devices, status, and dynamic IP history.

#### `GET /v1/admin/users/export`
Exports the entire user registry as a clean JSON snapshot for administrative auditing or cross-server migration.

---

## Database Schema & Persistence

### Dual Database Architecture

Data is segregated into two SQLite databases operating in **WAL (Write-Ahead Logging)** mode. Both databases reside on a host bind-mount (`./data/db` mapped to `/app/data` in the container) so data persists across container rebuilds and image updates:

```
apps/slm-server/data/db/
|-- ssense_audit_cache.db      # Compliance audits cache (90-day TTL)
|-- ssense_users.db            # User registry, devices, dynamic IP logs
```

#### 1. `ssense_audit_cache.db`
* **`audit_cache` Table**:
  - `domain` (TEXT PRIMARY KEY): Normalized target domain (e.g., `zomato.com`).
  - `audit_json` (TEXT): Full structured DPDP compliance report.
  - `chat_context` (TEXT): Synthesized legal context used for chat grounding.
  - `policy_hash` (TEXT): SHA-256 hash of the ingested policy text.
  - `created_at` (REAL): Unix timestamp of generation.
  - `expires_at` (REAL): Expiration timestamp (created_at + 90 days).

#### 2. `ssense_users.db`
* **`users` Table**: `user_id`, `email`, `display_name`, `google_id`, `avatar_url`, `api_key`, `hmac_secret`, `role`, `status`, `created_at`, `last_active`.
* **`devices` Table**: `device_id`, `user_id`, `device_name`, `platform`, `user_agent`, `created_at`, `last_seen`.
* **`ip_history` Table**: `id`, `user_id`, `device_id`, `ip_address`, `seen_at`.

---

### Live Backups & Zero-Downtime Migration

#### Live Non-Disruptive Backup
Because SQLite operates in WAL mode, running `cp` directly on the database file can corrupt uncheckpointed transactions. We provide a WAL-safe backup script using SQLite's online backup API:

```bash
# Performs atomic online backup of both databases to ./backups/
./scripts/backup_db.sh
```

#### Server Migration
To move your databases from one server to another without data loss:

```bash
# Flushes WAL safely and syncs to new host:
./scripts/migrate_db.sh user@new-server-ip:/opt/ssense/apps/slm-server/data/db
```

---

### Multi-Instance Synchronization

For clustered setups or automated backups to S3/NFS, enable `db_sync.py`:

1. In `docker-compose.yml`, uncomment the export volume:
   ```yaml
   - ./data/db-export:/app/data-export:rw
   ```
2. In `.env`, set:
   ```ini
   SSENSE_DB_EXPORT_PATH=/app/data-export
   SSENSE_DB_SYNC_INTERVAL_SECONDS=900
   SSENSE_DB_EXPORT_RETAIN=5
   ```
Every 15 minutes, the server generates an atomic vacuum snapshot into `db-export/`. When a new instance boots with an empty database, it automatically imports the latest snapshot.

---

## Environment Variables Reference

| Variable | Required | Default | Description |
|---|---|---|---|
| `SSENSE_ENV` | Yes | `production` | Environment mode (`production` or `development`). |
| `SSENSE_API_KEYS` | Yes | (empty) | Comma-separated pre-shared master API keys. |
| `SSENSE_HMAC_SECRET` | Yes | (empty) | Master secret for HMAC-SHA256 signature verification. |
| `SSENSE_ALLOWED_ORIGINS` | Yes | `*` | Allowed CORS origins. In production, set to `chrome-extension://<extension-id>`. |
| `SSENSE_PUBLIC_URL` | Important | (empty) | Publicly reachable HTTPS URL returned to clients during handshake. |
| `SSENSE_ALLOW_REGISTRATION`| No | `true` | Enables or disables new extension onboarding handshake. |
| `SSENSE_INVITE_CODE` | No | (empty) | Require a specific invite code during user registration. |
| `SSENSE_ADMIN_TOKEN` | No | (empty) | Secret token required to access `/v1/admin/*` endpoints. |
| `SSENSE_MAX_QUEUE_DEPTH` | No | `5000` | Maximum queue depth before returning HTTP 503 backpressure. |
| `SSENSE_MAX_CONCURRENT_INFERENCE` | No | Auto | Maximum simultaneous vLLM inference slots (profile-tuned). |
| `SSENSE_COMPUTE_PROFILE` | No | Auto | Forces `gpu`, `jetson`, or `cpu`. Leave unset for auto-detection. |
| `SSENSE_CPU_THREADS` | No | Auto | Number of OpenMP threads for CPU inference profile. |
| `SSENSE_REDIS_URL` | No | `redis://ssense-redis:6379/0` | Redis instance for distributed rate limiting and replay prevention. |
| `SSENSE_DB_EXPORT_PATH` | No | (empty) | Target directory for automated database snapshots. |
| `SSENSE_DB_SYNC_INTERVAL_SECONDS` | No | `900` | Periodic database snapshot interval in seconds. |
| `SSENSE_DB_EXPORT_RETAIN` | No | `5` | Number of database snapshots to retain before pruning. |
| `SSENSE_RAG_DEVICE` | No | Auto | Force RAG embedding computation to `cpu` or `cuda`. |
| `SSENSE_VLLM_SWAP_SPACE_GB` | No | `4` | Host RAM swap buffer for vLLM KV-cache overflow. |
| `SSENSE_VLLM_MAX_NUM_SEQS` | No | `256` | Maximum simultaneous sequences processed by vLLM engine. |

---

## Verification & Testing Suite

The repository contains automated unit, integration, and end-to-end verification suites:

### 1. Security & Cryptographic Shield Tests
Tests HMAC verification, replay windows, Shannon entropy calculation, and ChatML sanitization:

```bash
# Run inside container or local virtual environment:
python -m unittest apps/slm-server/tests/test_server_security.py
```

### 2. User Store, Dynamic Handshake & Dynamic IP Tests
Validates client registration, Google account linking, dynamic IP roaming, and database synchronization:

```bash
python -m unittest apps/slm-server/tests/test_user_store_and_auth.py
```

### 3. End-to-End Live Audit Smoke Test
Sends a real audit request against a running server instance and verifies the compliance output:

```bash
python scripts/test_e2e_audit.py
```

### 4. Concurrent Batch Evaluation Harness
Tests concurrency, queue admission, and coalescing under simulated multi-user load across 10 websites:

```bash
python scripts/batch_test.py
```

---

## NVIDIA Jetson AGX Spark Optimization Guide

The Jetson AGX Spark / Orin platform features a **Unified Memory Architecture (UMA)** where the CPU and GPU share the same physical LPDDR5 memory pool. Keep the following practices in mind:

1. **Use the `jetson` Profile Exclusively**:
   - Always run with `--profile jetson` (or `--profile jetson-tunnel`).
   - Do **not** use the `gpu` profile on Jetson; discrete GPU passthrough directives differ from Jetson's `runtime: nvidia`.
2. **Pinned L4T Base Image**:
   - `Dockerfile.jetson` is pinned to `nvcr.io/nvidia/l4t-jetpack:r36.4.0` matching JetPack 6. Ensure your host JetPack version matches.
3. **Automatic RAG Memory Management**:
   - The RAG engine (`rag_engine.py`) detects available unified memory on boot. If the vLLM engine consumes most of the memory budget, the RAG embedder automatically switches to CPU execution to avoid out-of-memory errors.
4. **HuggingFace Cache Persistence**:
   - Weights (~15 GB) are stored on the host mount at `~/.cache/huggingface`. Ensure your NVMe drive has sufficient capacity so weights are not redownloaded on container recreation.
5. **Enabling Max-N Performance Mode on Jetson**:
   ```bash
   sudo nvpmodel -m 0
   sudo jetson_clocks
   ```

---

## Production Deployment Checklist & Operations

### Pre-Flight Checklist
- [ ] Fresh `SSENSE_API_KEYS` and `SSENSE_HMAC_SECRET` generated (do not use default values).
- [ ] `SSENSE_ALLOWED_ORIGINS` restricted to extension ID in production.
- [ ] `SSENSE_ADMIN_TOKEN` set for securing `/v1/admin/*` endpoints.
- [ ] Public HTTPS URL configured (`SSENSE_PUBLIC_URL` via Cloudflare Tunnel or Nginx TLS).
- [ ] Host bind-mount directory `./data/db` exists and has read/write permissions.
- [ ] Verified server health: `curl http://localhost:8000/health | jq '.engine_ready'` is `true`.
- [ ] Verified RAG ready: `curl http://localhost:8000/health | jq '.rag_ready'` is `true`.
- [ ] Passed security and auth test suites: `python -m unittest apps/slm-server/tests/test_user_store_and_auth.py`.

### Daily Operations Commands

```bash
# Instant start using local cached build (< 1s):
docker compose --profile cpu up -d
# (or --profile gpu / --profile jetson)

# Start with Cloudflare public tunnel:
docker compose --profile cpu-tunnel up -d
# (or --profile gpu-tunnel / --profile jetson-tunnel)

# Rebuild and restart (only when requirements or Dockerfile change):
docker compose --profile cpu up --build -d

# View live streaming server logs:
docker compose logs -f ssense-slm-server-cpu
# (or ssense-slm-server-gpu / ssense-slm-server-jetson)

# Check status of running containers:
docker compose ps

# Graceful restart:
docker compose restart ssense-slm-server-cpu

# Stop server without losing database data:
docker compose --profile cpu down

# Real-time health monitoring:
curl -s http://localhost:8000/health | python3 -m json.tool

# Verify public Cloudflare connection (ephemeral or custom domain):
python scripts/verify_tunnel.py
python scripts/verify_tunnel.py --domain https://api.yourdomain.com

# Inspect registered users (admin):
curl -s -H "X-Ssense-Admin-Token: YOUR_ADMIN_TOKEN" http://localhost:8000/v1/admin/users | python3 -m json.tool

# Export user database snapshot (admin):
curl -s -H "X-Ssense-Admin-Token: YOUR_ADMIN_TOKEN" http://localhost:8000/v1/admin/users/export > users_backup.json
```

---

*For client extension setup, UI components, and browser installation guides, see [`apps/extension/README.md`](../extension/README.md).*
