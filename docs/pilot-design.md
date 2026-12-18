# Jigsaw Compute — Pilot Design: Sharded LLM Cluster on Desktop-Class Hosts

| | |
|---|---|
| **Status** | Draft for review |
| **Date** | 2026-12-18 |
| **Scope** | 7-VM pilot on one Proxmox server |
| **Workload** | Qwen3-30B-A3B served across hosts, with interactive chat and a batch API |

---

## 1. Summary

Jigsaw Compute is a distributed compute marketplace. Paid individuals offer their
PCs for scheduled time windows, and clients rent the pooled capacity. The broker
(Jigsaw) runs the platform, pays the hosts and keeps a margin.

This pilot tests the hardest part of that vision on hardware we control: **running
one model that is too large for any single host by splitting it across several
desktop-class machines**, and serving it through a real API.

The pilot runs seven Proxmox VMs. Each is sized like a household desktop (4 vCPUs,
8 GB RAM) and runs Ubuntu 24.04. Together they serve **Qwen3-30B-A3B-Instruct-2507**
(Q4_K_M, ~18.6 GB), split by layers across a 5-VM pipeline with **llama.cpp's RPC
backend**. A gateway exposes an OpenAI-compatible **Chat API** and **Batch API**
for a single user. Emulated network profiles (LAN, metro, WAN) show how the design
behaves as hosts move apart, before any real home hosts join.

### What the pilot must answer

1. Can a model that no single host can hold be served reliably across 8 GB hosts?
2. What tokens/s, time to first token and batch throughput do we actually get?
3. How quickly does the cluster recover when a host disappears?
4. How much do metro and WAN latency degrade a sharded model?
5. What does a host need to run (agent, configuration), and what does it cost
   in operations?

### Non-goals for the pilot

- Multi-tenancy, billing, payouts and host onboarding by outside users
- Windows hosts or Windows guests
- GPUs (the pilot hardware has none)
- Isolation from untrusted client code (all machines and workloads are ours)
- Data confidentiality (client data is treated as non-sensitive for now)
- Integration of the disaggregated storage project (local disk is used instead)

---

## 2. Key facts that shape the design

These constraints were worked out during design review and drive most decisions below.

1. **Sharding adds capacity, not speed.** Each generated token passes through every
   stage in turn. A sharded model generates at roughly the speed of one host,
   minus the network cost. The benefit is being able to run a model that no
   single host can hold.
2. **Memory bandwidth sets generation speed; compute sets prompt speed.** On CPUs,
   generating a token means reading the weights used for that token, so speed is
   about *bytes read per token ÷ memory bandwidth*. Processing the prompt
   (prefill) is limited by compute.
3. **Mixture-of-experts (MoE) models suit CPU clusters.** Qwen3-30B-A3B has 30.5B
   parameters (the memory cost) but only ~3.3B active per token (the speed cost).
   It gives large-model quality at small-model speed.
4. **Latency, not bandwidth, limits sharding over a WAN.** Activations between
   stages are ~8 KB per token (hidden size 2048). Each network round trip, though,
   is added to every token.
5. **Tensor parallelism doesn't work over Ethernet.** Only layer (pipeline) splits
   are used.
6. **No workload spans hosts transparently.** A VM or process runs on exactly one
   host. Cross-host work happens through software built for distribution (here,
   llama.cpp RPC; later Slurm/MPI, Ray, distributed databases).

---

## 3. Pilot environment

### 3.1 Physical server

| Item | Value |
|---|---|
| Hypervisor | Proxmox VE |
| CPUs | 2 × Intel Xeon E5-2680 (assumed v4: Broadwell, 14 cores / 28 threads each, AVX2, no AVX-512) |
| RAM | 192 GB in 12 DIMMs (~96 GB per socket) |
| Storage | SSD |

> **Verify in M0:** the E5-2680 *v1/v2* lack AVX2, which would roughly halve
> llama.cpp's CPU performance. M0 records the exact CPU model and flags.

### 3.2 VM roles and sizing

Every VM: **4 vCPUs, 8 GB RAM, Ubuntu Server 24.04 (no desktop).** The sizing
deliberately mirrors a household desktop and must not be enlarged.

| VM | Role | Socket | Disk | Notes |
|---|---|---|---|---|
| `jc-head` | Pipeline head: orchestrates the model, holds stage 1, embeddings and output layer | 0 | 64 GB | Holds the full GGUF file |
| `jc-w1` | RPC worker, stage 2 | 0 | 40 GB | |
| `jc-w2` | RPC worker, stage 3 | 0 | 40 GB | |
| `jc-w3` | RPC worker, stage 4 | 1 | 40 GB | |
| `jc-w4` | RPC worker, stage 5 | 1 | 40 GB | |
| `jc-gw` | Gateway, controller, dashboard; second failover host | 0 (floating cores) | 64 GB | Only VM reachable from outside the cluster |
| `jc-s1` | Hot standby: can replace any stage, including the head | 1 | 64 GB | Full GGUF and a warm RPC cache |

---

## 4. Model and memory budget

### 4.1 Model

| Item | Value |
|---|---|
| Model | Qwen3-30B-A3B-Instruct-2507 (non-thinking variant: shorter outputs, faster on CPU) |
| License | Apache 2.0 (commercial use allowed) |
| Architecture | MoE, 48 layers, 128 experts with 8 active, hidden size 2048, 4 KV heads × 128 dims |
| Format | GGUF, Q4_K_M, ~18.6 GB |
| Context | 32K tokens per request |

### 4.2 Memory budget

KV cache per token (full precision) = 2 (K, V) × 48 layers × 4 heads × 128 dims × 2 bytes
≈ **96 KB**, so ~3.0 GB per 32K-token slot. Stored at 8-bit (`q8_0`, needs flash
attention), that drops to ~1.6 GB.

| Item | Total | Per worker stage (~10 layers) |
|---|---|---|
| Weights (Q4_K_M) | ~18.6 GB | ~3.8 GB |
| KV cache: 2 slots × 32K, `q8_0` | ~3.2 GB | ~0.7 GB |
| Compute buffers | ~1–1.5 GB | ~0.3–0.5 GB |
| **Total** | **~23 GB** | **~4.8–5.0 GB** |
| Available | ~27.5 GB (5 × ~5.5 GB) | ~5.5 GB |

The head carries fewer layers (~8) because it also holds the embedding table,
the output layer and the logits buffer (151,936-token vocabulary).

**Starting layer split:** head 8, w1–w4 10 each (48 total). M1 tunes it from
measured memory use and per-stage timing. The slowest VM gets fewer layers.

**If memory is too tight** (OOM, or no headroom), fall back in this order:
1. Reduce to 1 slot (chat and batch share it).
2. Switch to IQ4_XS (~16.4 GB).
3. Add `jc-s1` as a sixth stage and run without a hot standby.

### 4.3 Expected performance (estimates, `lan` profile)

| Metric | Estimate | Why |
|---|---|---|
| Generation, one request | **~3–6 tokens/s** | ~2 GB read per token; a 4-vCPU VM pulls ~20–30 GB/s; plus RPC overhead |
| Prompt processing (prefill) | **~15–40 tokens/s** | 4 Broadwell cores per stage, AVX2 only |
| Time to first token, 200-token prompt | ~5–15 s | Prefill-bound |
| Time to first token, 32K-token prompt | ~15–35 min | Why the batch API caps prompt size (§6.3) |
| Network per token | ~8 KB per stage boundary | Hidden size 2048 |

Chat stays usable because llama-server keeps earlier turns cached in the slot,
so each new turn only processes the new message.

> **Assumption to check in M1:** that stages run one at a time. llama.cpp can
> overlap prompt micro-batches across devices in some configurations; if that
> works over RPC, prefill improves.

---

## 5. Proxmox and VM configuration

### 5.1 CPU and NUMA placement

28 physical cores; 7 VMs × 4 vCPUs = 28. Leaving cores for Proxmox means the
gateway VM (light load) floats instead of being pinned.

Example pinning (confirm the host's core numbering with `lscpu -e` in M0;
hyperthread siblings are usually 28–55):

| VM | Host cores | NUMA node (memory bound with `policy=bind`) |
|---|---|---|
| Proxmox host | 0–1, 14–15 | — |
| `jc-head` | 2–5 | 0 |
| `jc-w1` | 6–9 | 0 |
| `jc-w2` | 10–13 | 0 |
| `jc-w3` | 16–19 | 1 |
| `jc-w4` | 20–23 | 1 |
| `jc-s1` | 24–27 | 1 |
| `jc-gw` | Floating (host cores and their siblings) | 0 |

Hyperthread siblings of pinned cores stay unused, so each stage gets 4 real cores.

### 5.2 Per-VM settings

| Setting | Value | Reason |
|---|---|---|
| `cpu` | `host` | Exposes AVX2/FMA/F16C to llama.cpp |
| `numa` | `1`, with `numa0: cpus=0-3,hostnodes=<N>,memory=8192,policy=bind` | Keeps memory on the socket that runs the VM |
| `affinity` | Host cores from §5.1 | Dedicated physical cores |
| `hugepages` | `1024` (1 GB pages) | Less memory-translation overhead |
| `balloon` | `0` | Ballooning would reclaim RAM from the model unpredictably |
| Network | virtio-net with multiqueue = 4 | Low overhead |
| Disk | VirtIO SCSI single, iothread, discard on | SSD performance |
| Guest agent | `qemu-guest-agent` | Clean shutdown, IP reporting |

**Host preparation:** reserve 1 GB hugepages per NUMA node (node 0: ≥32, node 1:
≥24, plus headroom) on the kernel command line, and set the host CPU governor to
`performance`.

### 5.3 Networks

| Bridge | Purpose | Attached VMs |
|---|---|---|
| `vmbr0` | Management, internet, client access | All (only `jc-gw` exposes a service) |
| `vmbr1` | Cluster traffic (no physical uplink) | All |

The network-profile shaping (§8) applies to `vmbr1` traffic only.

### 5.4 Guest OS preparation (Ubuntu Server 24.04)

- Minimal install, no desktop (saves ~1 GB RAM).
- Swap disabled and removed (`swapoff -a`, delete `swap.img`, drop it from `/etc/fstab`).
  A stage that swaps stalls the whole pipeline.
- `LimitMEMLOCK=infinity` on the llama.cpp services so model memory can be locked.
- nftables firewall (§9).
- Time sync (chrony) for consistent metrics.
- **llama.cpp built from one pinned release on every VM** with `GGML_RPC=ON` and
  native CPU flags. The RPC protocol requires identical versions on all nodes.

---

## 6. Software architecture

```
              Client (single user, API key)
                         │ HTTPS :443
                         ▼
┌────────────────────────────────────────────────────────┐
│ jc-gw                                                  │
│  Gateway: Chat API, Batch API, priority queue, usage   │
│  Controller: cluster config, health checks, failover   │
│  Dashboard + metrics store                             │
└───────────────┬────────────────────────────────────────┘
                │ HTTP (OpenAI-compatible)          vmbr1
                ▼
┌──────────────────┐   RPC    ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐
│ jc-head          │◄────────►│ jc-w1  │ │ jc-w2  │ │ jc-w3  │ │ jc-w4  │
│ llama-server     │◄────────►│ rpc-   │ │ rpc-   │ │ rpc-   │ │ rpc-   │
│ stage 1, embed,  │◄────────►│ server │ │ server │ │ server │ │ server │
│ output, sampling │◄────────►│ L9–18  │ │ L19–28 │ │ L29–38 │ │ L39–48 │
└──────────────────┘          └────────┘ └────────┘ └────────┘ └────────┘
                                   jc-s1: hot standby (GGUF + warm RPC cache)

Every VM runs jigsaw-agent (reports health and metrics, applies its assigned role).
```

### 6.1 Inference layer (llama.cpp)

- **`jc-head`** runs `llama-server` with the workers listed as RPC devices. It owns
  tokenization, the embeddings, sampling, the KV slots and the OpenAI-compatible
  endpoint (cluster network only).
- **Workers** run `rpc-server` with its **local tensor cache** enabled, so after the
  first load their weights come from local SSD instead of ~15 GB over the network.
- llama-server settings: `--parallel 2`, total context 64K (32K per slot), KV cache
  `q8_0`, flash attention on, `--mlock`, 4 threads.
- **RPC topology:** llama.cpp's RPC backend is hub-and-spoke. The head drives each
  worker and moves activations between stages itself. Each token therefore costs at
  least one round trip per worker. This doesn't matter on a LAN, but it dominates
  over a WAN (§8).
- **Decided in M1:** whether the head also runs a local `rpc-server` so its RAM holds
  a regular stage, or holds layers directly in the llama-server process.

### 6.2 Agent (`jigsaw-agent`, every VM)

A single static binary run as a systemd service. Go is suggested because the same
agent will later be installed on consumer PCs; one dependency-free binary keeps
installation simple.

- **Pull model:** the agent polls the controller for its assigned role (`head`,
  `worker`, `standby`, `gateway`) and configuration. Nothing connects in to the
  agent, which is the same pattern that will work behind home NAT later.
- Starts, stops and restarts its llama.cpp process for the assigned role.
- Checks the model file against its SHA-256 and keeps the RPC cache warm.
- Reports a heartbeat every 2 s with CPU, RAM, swap (must be 0), process state and
  stage timings.
- Applies the network profile (§8) when told to.

### 6.3 Gateway and controller (`jc-gw`)

**Chat API (OpenAI-compatible)**
- `POST /v1/chat/completions` with streaming (SSE)
- `GET /v1/models`
- Bearer-token auth with one API key
- Chat uses slot 0; its conversation prefix stays cached between turns

**Batch API (follows the OpenAI Batch API)**
- `POST /v1/files`: upload a JSONL file, one request per line
- `POST /v1/batches`: create a job from the file
- `GET /v1/batches/{id}`: status and progress
- `GET /v1/files/{id}/content`: download results JSONL (and an errors file)
- Limits: **≤ 8K prompt tokens per item** (configurable), up to 50,000 items per job
- Each item is retried independently, up to 3 times; results keep the client's `custom_id`
- Jobs and results are stored on local disk on `jc-gw`

**Scheduling and priority**
- Batch work uses slot 1 and runs **one item at a time**, so chat always has a free slot.
- **Chat comes first:** while a chat request is running, the gateway stops dispatching
  new batch items, and resumes when chat is idle. Two concurrent requests share the
  same CPUs, so this keeps chat as fast as possible. It can be turned off to raise
  batch throughput.
- Every request is logged (prompt tokens, output tokens, times) to rehearse future billing.

**Controller**
- Holds the cluster definition (`cluster.yaml`): VMs, roles, layer split, model,
  network profile.
- Health-checks every agent and the head's endpoint every 2 s.
- Runs failover (§7.2).
- Brings the whole cluster up or down with one command.

**Dashboard**
- Per-VM health, RAM, CPU; tokens/s; time to first token; queue depth; batch progress;
  active network profile; failover events.
- Prometheus (metrics) and Grafana (dashboard) on `jc-gw`, or a minimal built-in page.

---

## 7. Operations

### 7.1 Bring-up

1. The controller assigns roles and pushes `cluster.yaml` to the agents.
2. Workers start `rpc-server` (weights come from the local RPC cache when warm).
3. The head starts `llama-server` against the workers and loads the model.
4. The gateway waits for the head's health endpoint, then opens the APIs.

Targets: **< 5 minutes** with warm caches, **< 15 minutes** cold (first load sends
~15 GB over `vmbr1`).

### 7.2 Failure handling

| Failure | Detection | Response | Target recovery |
|---|---|---|---|
| A worker VM dies or hangs | 3 missed heartbeats (~6 s), or head RPC errors | Mark instance down; give the stage to `jc-s1`; restart llama-server with the new worker list | **< 3 min** |
| The head dies | Head health endpoint down | `jc-s1` becomes head (it has the full GGUF); workers keep running | **< 3 min** |
| A second failure | As above | `jc-gw` can take a stage, at the cost of a degraded gateway, or the instance waits for repair | Best effort |
| Gateway dies | — | No automatic recovery in the pilot; restart it manually | Manual |

While the instance is down:
- Chat requests get `503` with `Retry-After`.
- Running batch items return to the queue and run again (idempotent, by `custom_id`).
- In-flight chat generations are lost; the client retries.

### 7.3 Updates

All VMs must run the same llama.cpp version. The upgrade procedure: drain the
gateway queue, stop the instance, upgrade every VM, bring the instance back up.

---

## 8. Network profiles (WAN emulation)

`tc netem` (with `tbf` for rate limits) shapes each VM's egress on `vmbr1`.
Egress shaping on both ends means each side adds half the target round trip.

| Profile | Emulates | Rate | RTT | Jitter / loss |
|---|---|---|---|---|
| `raw` | Proxmox bridge, no shaping | multi-Gbit | < 0.1 ms | — |
| `lan` | Household PCs on wired 1 GbE | 1 Gbit/s | ~0.2–0.4 ms | — |
| `metro` | Home internet within one city | 100 Mbit/s | ~10 ms | ±2 ms / 0% |
| `wan` | Home internet across a country | 50 Mbit/s | ~45 ms | ±10 ms / 0.1% |

**Expected effect on generation** (4 workers, hub-and-spoke RPC, about 1–2 round
trips per worker per token):

| Profile | Added time per token | Expected tokens/s (from ~3–6 on `lan`) |
|---|---|---|
| `lan` | ~1–3 ms | ~3–6 |
| `metro` | ~40–80 ms | ~2.5–5 |
| `wan` | ~180–360 ms | ~1.5–3 |

Bandwidth stays under 1% of the link even on `wan`. The table shows that over a WAN,
round trips matter. Two later improvements follow from this: fewer, larger stages
per instance, and a stage-to-stage (chained) pipeline instead of hub-and-spoke
(§11).

---

## 9. Security (pilot level)

| Concern | Pilot control |
|---|---|
| llama.cpp RPC has no authentication | `rpc-server` binds only to `vmbr1`; nftables allows the RPC port only from the head (and `jc-s1`) |
| API access | Only `jc-gw` listens on `vmbr0`; TLS (self-signed or internal CA) and a bearer API key |
| Agent ↔ controller | On `vmbr1` only; shared token in the pilot, replaced by per-host credentials later |
| Model integrity | SHA-256 check of the GGUF before each load |
| Client data | Non-sensitive by policy for the pilot; stored unencrypted on `jc-gw` |

Before outside hosts join, this list must be extended: per-host identity,
WireGuard overlay, sandboxing (microVMs), encrypted storage, abuse controls.

---

## 10. Telepathi (Phase 2 data distribution)

The Telepathi protocol (a separate project) deduplicates 4 KB blocks against a
per-connection cache and compresses new blocks with deflate.

| Traffic | Telepathi fit |
|---|---|
| Stage-to-stage activations | **Not used.** Unique float data that never repeats; adds delay to a latency-bound path |
| GGUF model distribution | Little benefit today: quantized weights are high-entropy, and the cache resets per session |
| VM and container images, OS updates to home hosts | **Good fit**, once the cache persists across sessions |
| Storage project replication | **Its designed purpose** |

It runs *inside* the future WireGuard tunnel (compress before encrypting), and
WireGuard supplies the encryption Telepathi lacks.

**Pilot experiment (in M5):** send the GGUF and an Ubuntu VM image through Telepathi
under the `wan` profile and record savings and throughput.

**Phase 2 changes that would make it a core component:**
1. A persistent, disk-backed chunk store on each host
2. Peer-to-peer fetching within a cell, so a model crosses the internet once per city
3. Content-defined chunking (for example FastCDC) instead of fixed 4 KB blocks
4. Full-length hashes or per-chunk verification
5. zstd instead of deflate
6. A smaller in-memory cache (256 MB is a lot on an 8 GB host)

---

## 11. Milestones

| # | Milestone | Deliverables | Exit criteria |
|---|---|---|---|
| **M0** | Environment and baseline | Proxmox host prep; 7 VMs per §5; inventory and benchmark scripts | Recorded for every VM: CPU model and flags, memory bandwidth, disk speed, `vmbr1` latency and throughput. Swap off, hugepages active, pinning verified |
| **M1** | Manual sharded run | llama.cpp build; layer split; runbook | Qwen3-30B-A3B serves chat across 5 VMs on `lan`; tokens/s, prefill speed and per-VM memory recorded; layer split tuned |
| **M2** | Agent and controller | `jigsaw-agent`, `cluster.yaml`, controller | One command brings the cluster up and down; heartbeats and metrics flow |
| **M3** | Gateway | Chat API with streaming, Batch API, priority queue, API key, usage log | OpenAI SDK chat works unchanged; a 100-item batch completes with correct `custom_id` results; chat is not blocked while batch runs |
| **M4** | Failure drills | Automated failover to `jc-s1` | Killing any worker or the head mid-generation recovers in < 3 min; no batch items lost |
| **M5** | Network profiles and Telepathi experiment | Profile tooling; results report | M1 and M3 benchmarks repeated under `metro` and `wan`; Telepathi savings measured |
| **M6** | Dashboard and soak test | Dashboard; 24-hour soak run | 24 h of mixed chat and batch load with no OOM, no swap, no memory growth; results write-up |

### Proposed repository layout

```
docs/                 design documents and results reports
deploy/proxmox/       VM definitions, host preparation, pinning
deploy/guest/         Ubuntu VM preparation, llama.cpp build
bench/                M0 inventory and benchmark scripts, load generators
agent/                jigsaw-agent
gateway/              gateway, batch API, controller
config/               cluster.yaml examples, network profiles
```

---

## 12. Success criteria and measurements

| Metric | How it's measured | Initial target (revised after M0/M1) |
|---|---|---|
| Generation speed | Tokens/s per request, `lan` | ≥ 3 tokens/s |
| Time to first token | 200-token prompt, `lan` | ≤ 15 s |
| Batch throughput | Prompt and output tokens per hour, 1K-token prompts | Measured; sets future pricing |
| Recovery time | Time from killing a stage to first successful request | < 3 min |
| Cold and warm bring-up | Controller logs | < 15 min cold, < 5 min warm |
| Stability | 24 h soak | No OOM, no swap, no memory growth |
| WAN degradation | Same benchmarks on `metro` and `wan` | Measured; decides how sharding is placed in the product |
| Host footprint | Agent RAM and CPU when idle | Agent < 100 MB RAM |

**Optional comparison:** one temporary 32 GB, 16-vCPU VM, for benchmarking only,
running the whole model unsplit. It shows the cost of sharding across five
desktop-class hosts.

---

## 13. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Memory budget too tight on 8 GB VMs | OOM, crashes | Fallback order in §4.2; memory headroom alarms |
| CPU is E5-2680 v1/v2 (no AVX2) | ~2× slower | Check in M0; reset targets if so |
| llama.cpp RPC is documented as experimental | Bugs, version lock-in | Pin one release; failure drills in M4; keep alternatives in view (§14) |
| Slow prefill on 4 Broadwell cores | Long waits for long prompts | Prompt cap in the batch API; prefix caching for chat; publish realistic numbers |
| Single physical server | Not a true failure domain; VMs share memory controllers | Accepted for the pilot; real fault tests come with real hosts |
| Results flattered by the fast Proxmox bridge | Over-optimistic numbers | Always report against `lan`, `metro` and `wan` profiles, never `raw` alone |

---

## 14. After the pilot (roadmap)

1. **City beta:** recruited paid hosts on Linux; installed agent with no reboot
   or dual-boot; WireGuard mesh with NAT traversal; latency cells; microVM
   sandboxing (Firecracker or Cloud Hypervisor) with a container fallback; scheduling
   by host time windows; host payouts.
2. **More workloads:** HPC parameter sweeps (scripts plus a dependency list, with
   images built automatically); small-model replica serving; Slurm/MPI and Ray
   virtual clusters within a cell.
3. **Data layer:** the disaggregated storage project behind its API; Telepathi
   with the Phase 2 changes (§10) for model and image distribution.
4. **Better sharding over WAN:** a chained pipeline instead of hub-and-spoke;
   fewer, larger stages; placement by measured latency. Evaluate other engines
   (for example exo, or Petals-style designs).
5. **Broaden:** GPU hosts (vLLM/SGLang once GPUs are large enough), Windows hosts
   (WSL2/Hyper-V), Windows guests once licensing is settled, distributed databases
   on replicated storage.
6. **Secure tier:** encrypted storage, trusted-host tiers, confidential computing
   where hardware allows.

---

## 15. Open questions

1. **Exact CPU:** E5-2680 v4 (assumed), or an earlier version? (M0 confirms.)
2. **Implementation language:** Go suggested for the agent, gateway and controller
   (one static binary, consistent with Telepathi). Python (FastAPI) is an
   alternative for the gateway.
3. **Dashboard:** Prometheus and Grafana, or a minimal built-in page?
4. **Optional comparison VM (§12):** include it or not?
5. **Client access:** will the single user connect from the local network only, or
   also from the internet (which needs port forwarding or a tunnel to `jc-gw`)?

---

## Appendix A: Estimate formulas

- **KV cache per token** = 2 × layers × KV heads × head dim × bytes per value
  = 2 × 48 × 4 × 128 × 2 = 98,304 bytes ≈ 96 KB (full precision); `q8_0` ≈ 0.53 of that.
- **Generation upper bound** ≈ memory bandwidth ÷ bytes read per token
  ≈ 20–30 GB/s ÷ ~2 GB ≈ 10–15 tokens/s before RPC and other overheads;
  ~3–6 tokens/s expected in practice.
- **Prefill time** ≈ prompt tokens ÷ prefill speed; 32,768 ÷ 15–40 ≈ 14–36 minutes.
- **Network cost per token** ≈ workers × round trips per worker × RTT
  (about 1–2 round trips per worker; M1 measures the exact figure).
- **Activation size** per stage boundary = hidden size × 4 bytes (float32) = 2048 × 4 ≈ 8 KB per token.
