# Phase 5: Self-Hosted Architecture

## Overview

Migrate from external APIs (Groq, Replicate) to a fully self-hosted infrastructure where all models run on owned/rented GPU servers. No external API calls, no subscriptions, full data ownership.

---

## Architecture Diagram

### Current Architecture (API-Based)

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Your Server (CPU)                            │
│                                                                     │
│   ┌──────────┐    ┌──────────────┐    ┌──────────────────────────┐ │
│   │ FastAPI   │    │ rembg        │    │ scipy + Pillow           │ │
│   │ App       │    │ (local)      │    │ (isolation, compositing) │ │
│   └────┬─────┘    └──────────────┘    └──────────────────────────┘ │
│        │                                                            │
└────────┼────────────────────────────────────────────────────────────┘
         │
         │  HTTPS API calls (external dependencies)
         │
    ┌────┴──────────────────────────────────────────────────┐
    │                                                       │
    ▼                                                       ▼
┌──────────────────────┐                    ┌──────────────────────────┐
│   Groq Cloud API     │                    │   Replicate Cloud API    │
│   (groq.com)         │                    │   (replicate.com)        │
│                      │                    │                          │
│  ┌────────────────┐  │                    │  ┌────────────────────┐  │
│  │ Llama 4 Scout  │  │                    │  │ Flux Kontext Max   │  │
│  │ (Vision+EN)    │  │                    │  │ ($0.08/image)      │  │
│  ├────────────────┤  │                    │  ├────────────────────┤  │
│  │ ALLaM 2 7B     │  │                    │  │ Real-ESRGAN        │  │
│  │ (Arabic)       │  │                    │  │ ($0.003/image)     │  │
│  ├────────────────┤  │                    │  └────────────────────┘  │
│  │ Llama 3.3 70B  │  │                    │                          │
│  │ (Fallback)     │  │                    │  Subscription-based      │
│  └────────────────┘  │                    │  Per-image pricing       │
│                      │                    │                          │
│  Free tier           │                    │                          │
│  Rate limited        │                    │                          │
└──────────────────────┘                    └──────────────────────────┘

  Risks: Rate limits, API changes,          Risks: Pricing changes,
  service downtime, data leaves server      vendor lock-in, latency
```

### Self-Hosted Architecture (Phase 5)

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    Your Infrastructure (GPU Server)                      │
│                    No external API calls. Full ownership.               │
│                                                                         │
│   ┌───────────────────────────────────────────────────────────────────┐ │
│   │                      Docker Compose                               │ │
│   │                                                                   │ │
│   │  ┌──────────────┐   ┌──────────────┐   ┌──────────────────────┐ │ │
│   │  │   FastAPI     │   │   rembg      │   │  scipy + Pillow      │ │ │
│   │  │   App         │   │   (local)    │   │  (isolation)         │ │ │
│   │  └──────┬───────┘   └──────────────┘   └──────────────────────┘ │ │
│   │         │                                                        │ │
│   │         │  Local network calls (localhost)                       │ │
│   │         │  No data leaves the server                             │ │
│   │         │                                                        │ │
│   │    ┌────┴────────────────────────┐    ┌────────────────────────┐ │ │
│   │    │                             │    │                        │ │ │
│   │    ▼                             ▼    ▼                        │ │ │
│   │  ┌───────────────────────┐  ┌──────────────────────────────┐  │ │ │
│   │  │  vLLM Server          │  │  ComfyUI Server              │  │ │ │
│   │  │  (OpenAI-compatible)  │  │  (Image Generation)          │  │ │ │
│   │  │                       │  │                              │  │ │ │
│   │  │  ┌─────────────────┐  │  │  ┌────────────────────────┐ │  │ │ │
│   │  │  │ Llama 4 Scout   │  │  │  │ Flux Kontext Dev       │ │  │ │ │
│   │  │  │ 17B (Vision+EN) │  │  │  │ (open-weight)          │ │  │ │ │
│   │  │  ├─────────────────┤  │  │  │                        │ │  │ │ │
│   │  │  │ ALLaM 2 7B      │  │  │  │ Scene generation       │ │  │ │ │
│   │  │  │ (Arabic)        │  │  │  │ with image input       │ │  │ │ │
│   │  │  ├─────────────────┤  │  │  ├────────────────────────┤ │  │ │ │
│   │  │  │ Llama 3.3 70B   │  │  │  │ Real-ESRGAN            │ │  │ │ │
│   │  │  │ (Fallback)      │  │  │  │ (local PyTorch)        │ │  │ │ │
│   │  │  └─────────────────┘  │  │  │ AI upscaling           │ │  │ │ │
│   │  │                       │  │  └────────────────────────┘ │  │ │ │
│   │  │  All open-weight      │  │                              │  │ │ │
│   │  │  HuggingFace models   │  │  All open-weight             │  │ │ │
│   │  └───────────────────────┘  └──────────────────────────────┘  │ │ │
│   │         Port 8001                    Port 8188                 │ │ │
│   └───────────────────────────────────────────────────────────────┘ │ │
│                                                                     │ │
│   GPU: NVIDIA A100 80GB (recommended)                               │ │
│   Alternatives: 2x RTX 4090, H100, A6000                           │ │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## What Changes in the Code

### Minimal code changes — same architecture, different endpoints

```
CURRENT                              SELF-HOSTED
─────────────────────────────        ─────────────────────────────
Groq API                             vLLM (localhost:8001)
  POST groq.com/v1/chat/...    →     POST localhost:8001/v1/chat/...
  Same OpenAI-compatible format       Same OpenAI-compatible format

Replicate API                        ComfyUI (localhost:8188)
  replicate.run("flux-kontext-max")   POST localhost:8188/api/prompt
  Cloud execution                →    Local GPU execution
  $0.08/image                         $0/image (fixed GPU cost)
```

### New environment variables

```env
# Self-hosted mode
SELF_HOSTED=true

# vLLM endpoint (replaces Groq)
VISION_API_BASE=http://localhost:8001/v1
ARABIC_API_BASE=http://localhost:8001/v1

# ComfyUI endpoint (replaces Replicate)
COMFYUI_API_BASE=http://localhost:8188

# Models (same open-weight models, loaded locally)
VISION_MODEL=meta-llama/llama-4-scout-17b-16e-instruct
ARABIC_MODEL=allam-2-7b
IMAGE_GEN_MODEL=black-forest-labs/FLUX.1-Kontext-dev
```

---

## Implementation Steps

### Step 1: Config layer
- Add `SELF_HOSTED` flag and `*_API_BASE` settings to `config.py`
- When `SELF_HOSTED=true`, route API calls to local endpoints

### Step 2: Vision/Text (vLLM)
- Replace `_call_groq()` in `vision.py` to use configurable base URL
- vLLM serves the same OpenAI-compatible API format — **zero prompt changes**
- Load all 3 models (Scout 17B + ALLaM 7B + Llama 70B) via vLLM multi-model serving

### Step 3: Image generation (ComfyUI)
- Replace `_generate_with_replicate()` in `image_gen.py`
- ComfyUI workflow: load Flux Kontext Dev → accepts image + prompt → outputs scene
- Replace Real-ESRGAN Replicate call with local PyTorch inference

### Step 4: Docker Compose
- `docker-compose.yml` with 3 services: app, vllm, comfyui
- Health checks and model warm-up on startup
- Volume mounts for model weights (downloaded once, persisted)

### Step 5: Documentation
- GPU requirements and cloud provider options
- Deployment guide (setup, model download, launch)
- Cost comparison: API vs self-hosted at different volumes

---

## Cost Comparison

| Volume | API Cost (Current) | Self-Hosted (A100) | Self-Hosted (2x 4090) |
|--------|-------------------|--------------------|-----------------------|
| Monthly fixed | $0 | ~$1,500 | ~$600 |
| 100 products | $24 | $0 (included) | $0 (included) |
| 1,000 products | $240 | $0 (included) | $0 (included) |
| 10,000 products | $2,400 | $0 (included) | $0 (included) |
| 50,000 products | $12,000 | $0 (included) | $0 (included) |
| **Break-even** | — | **~6,250 products/mo** | **~2,500 products/mo** |

Beyond the break-even point, every additional product is essentially free.

---

## GPU Requirements

| Component | VRAM Needed | Notes |
|-----------|-------------|-------|
| Llama 4 Scout 17B | ~12 GB | Vision model (FP16) |
| ALLaM 2 7B | ~5 GB | Arabic model (FP16) |
| Llama 3.3 70B | ~40 GB | Fallback (FP16), or ~20 GB (INT8) |
| Flux Kontext Dev | ~24 GB | Image generation |
| Real-ESRGAN | ~1 GB | Upscaling |
| **Total** | **~60-80 GB** | A100 80GB or 2x RTX 4090 |

### Recommended configurations

| Setup | GPUs | Monthly Cost | Best For |
|-------|------|-------------|----------|
| **Cloud A100 80GB** | 1x A100 | ~$1,500 | Production, all models loaded simultaneously |
| **Cloud 2x RTX 4090** | 2x 4090 | ~$600 | Cost-effective, split LLM + image gen |
| **On-premise** | 2x RTX 4090 | ~$3,000 one-time | Long-term, full control |

---

## Future Advantage: Fine-Tuning

Self-hosting enables model fine-tuning — impossible with API services:

1. **Collect** high-quality product scenes from Kontext Max output
2. **Fine-tune** Flux Kontext Dev on your product types and style preferences
3. **Result**: A custom model that produces better results than generic Kontext Max for your specific product categories

This is the long-term competitive advantage of self-hosting — a model trained on your data that no competitor can access.
