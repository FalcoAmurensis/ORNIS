# ORNIS

**Ornithological Recognition Network and Inference System**

ORNIS is an automated bird monitoring platform combining edge-based computer vision, observation management, model research, and ecological visualization. It detects birds from camera input, identifies species using a custom inference engine, and stores observation events for centralized management and visualization.

ORNIS currently identifies [50 bird species](../configs/species-50.json). The available data and computing resources limit how many species we can train the classifier to recognize. The model research below compares ways to train and deploy bird classifiers on resource-constrained devices.

[한국어 사용 안내](../README.ko.md) · [Download the standalone Markdown file](../README.md?raw=1) · [Getting started](#getting-started) · [Model Research](#ornis-model-research)

## Architecture

```mermaid
flowchart TD
    Camera[Camera] --> Edge[Edge runtime]
    Model[Inference engine] --> Edge
    Edge -->|Observations| Server[Management server]
    Server -->|Model packages and configuration| Edge
    Server -->|Observation records| Atlas[ORNIS Atlas]
    Research[Research and data engine] -->|Exported models| Server
```

## Components

### Edge and Inference Engine

The edge runtime handles image capture, detection, classification, event tracking, local storage, and synchronization with the management server. Detection and classification are separated through modular inference interfaces and versioned model packages.

- USB and CSI cameras, video files, and synthetic input.
- PyTorch, ONNX Runtime, and TensorRT inference backends.
- Confidence-based species identification and observation event aggregation.
- Local observation storage, queued uploads, and retry mechanisms.
- Remote model deployment, device configuration, and resource monitoring.
- Hardware-specific deployment configurations for Jetson TX2, Jetson Nano, RTX GPUs, and CPU environments.
- Native C++ adapter for TensorRT 8.2 on legacy Jetson devices.

```mermaid
flowchart LR
    Detect[Detect birds] --> Crop[Classify each crop]
    Crop --> Track[Match detections across frames]
    Track --> Store[Save completed observation]
```

For each track, the edge runtime keeps the crop with the highest species confidence. It saves the observation with an unknown species if that confidence falls below the classifier threshold.

### Management Server

A FastAPI and SQLite-based server provides centralized observation storage, a model registry, device coordination, and a web dashboard.

- Observation history, images, species statistics, and manual review.
- Versioned model registration and distribution.
- Device heartbeat, desired state, and actual deployment state management.
- API token authentication for protected operations.

![BirdCam dashboard with the Atlas link and two synthetic observations awaiting review](assets/readme/dashboard-demo.png)

The integrated demo generated both observations with a mock detector and classifier. The Atlas link opens the map on the same server.

### ORNIS Atlas

Atlas converts observation records into a persistent virtual ecosystem. Species settlement and territory development are influenced by observation frequency, temporal decay, habitat suitability, and competition within a procedurally generated world.

- Seed-based terrain generation and centroid-based piechart-like territory dynamics.
- Species-specific habitat preferences and environmental object lifecycles.
- Weather, time, and seasonal synchronization & visualization.
- SQLite-backed world state, deterministic daily simulation, event history, and replay.
- Pixel-art rendering, bird animations, and world editing tools.
- Read-only integration with the management server's observation database.

Atlas simulates how recorded visits shape territories in a virtual world. Using its maps to estimate real bird populations or territory boundaries would require field validation.

![ORNIS Atlas 2.5 winter replay showing four territories and four simulated visits by three species at the water bowl](assets/readme/atlas-simulation.png)

### Research and Data Engine

The data engine prepares images for training. The research summarized below examined classification accuracy, generalization, and inference efficiency under hardware constraints.

- Image acquisition, review, detection-based cropping, and versioned datasets.
- Classification backbone and input resolution comparisons.
- Knowledge distillation, teacher model evaluation, and factorial experiments.
- Classification diagnostics, latency and memory benchmarking, and model export.
- Training runs in Docker on RunPod.

BirdTrace, BioCLIP, and PlumaDINO are evaluated or used as external research models. They are distinct from the ORNIS inference engine.

## Repository Structure

| Directory | Description |
| --- | --- |
| `Edge/` | Observation runtime, device configuration, and deployment |
| `Model/` | Inference engine, model packages, and export utilities |
| `Atlas/` | Ecological simulation, visualization, and assets |
| `src/bird_data/` | Dataset acquisition and management |
| `src/server/` | Management server and dashboard |
| `src/demo/` | Integrated demonstration |
| `src/compare/` | Inference comparisons |
| `src/tools/` | Training and verification utilities used by model exporters |
| `configs/` | Shared species configuration |
| `docker/` | Server and edge container builds |

## Getting Started

The standard development environment requires Python 3.11 or later. GPU and Jetson deployments require compatible hardware and runtime libraries. Docker and Docker Compose are optional for local development.

### Installation

```bash
git clone https://github.com/FalcoAmurensis/ORNIS.git
cd ORNIS
python -m venv .venv
```

Activate the virtual environment with `source .venv/bin/activate` on Linux or `.\.venv\Scripts\Activate.ps1` in PowerShell. Install the edge and server packages from the repository root.

```bash
python -m pip install -e ".[birdcam-edge,birdcam-server]"
```

Existing package names, CLI commands, and environment variables retain the `birdcam` naming used by the implementation.

### Integrated Demo

The demo runs the server and an edge device together using synthetic frames and mock models. Set `BIRDCAM_API_TOKEN` to a printable ASCII string in the terminal where you will run the demo.

| Shell | Set the token |
| --- | --- |
| PowerShell | `$env:BIRDCAM_API_TOKEN = Read-Host "Demo API token"` |
| Bash | `read -rs -p "Demo API token: " BIRDCAM_API_TOKEN` followed by `export BIRDCAM_API_TOKEN` |

```bash
python -m birdcam.demo
```

Open the [dashboard](http://127.0.0.1:8000/) to review observations. The demo stores its data in `build/birdcam-demo/`. Press Ctrl+C to stop it.

### Server and Edge Deployment

The demo and the Compose server both use port 8000 by default. Stop the demo first, then start the management server with `BIRDCAM_API_TOKEN` set.

```bash
docker compose up --build server
```

For a webcam, place the detector and classifier packages under `models/` and set their paths, the camera source, and the server address in `Edge/configs/local-webcam.toml`. Install the dependencies for your model packages.

- PyTorch and Ultralytics use `python -m pip install -e ".[detector]"`.
- ONNX Runtime uses `python -m pip install -e ".[birdcam-onnx]"`.

Start the edge process in a second terminal with the same API token as the server.

```bash
birdcam-edge --config Edge/configs/local-webcam.toml
```

Platform-specific deployment configurations are available in `compose.jetson-cpu.yaml`, `compose.jetson-trt.yaml`, and `compose.rtx.yaml`. The default Jetson TensorRT configuration uses synthetic input and must be adapted for physical cameras.

The Jetson TensorRT build reads `build/birdcam-jetson-cpu-runtime-aarch64.tar.gz` and `build/birdcam-jetson-native/libbirdcam_trt82.so`. Prepare them with `Edge/tools/pack_jetson_cpu_runtime.py` and `Edge/native/jetson/cross-build.sh`. The Nano 2GB deployment kit uses `Edge/tools/pack_jetson_kit.py` and the `Edge/docker/jetson-nano.compose.yaml` override.

### ORNIS Atlas

The BirdCam server serves the [dashboard](http://127.0.0.1:8000/) at `/` and [Atlas](http://127.0.0.1:8000/atlas/) at `/atlas/`. Both screens link to each other. Atlas uses the BirdCam API token for world edits and stores its world database under the server data directory (`/data/atlas/world.sqlite` in Compose).

Set `BIRDCAM_ATLAS_WORLD_DB` to open an existing world and `BIRDCAM_ATLAS_BIRDCAM_DB` to read BirdCam observations. In Compose, pass these variables to the server container and use paths on its mounted storage. The `compose.atlas-v25.yaml` override pairs a separate Atlas 2.5 world with `/data/birdcam.db`.

Open [Terrarium](http://127.0.0.1:8000/terrarium/) from the dashboard or the Atlas map tools to view the same world as a diorama. The settings panel lets you select a circular map (A) or an island (B) at 35° or 48°. Each browser remembers the view, decoration density and territory borders. The default is B35 with low density and borders off. The map tools also include the original view and a four-way comparison.

To run Atlas on its own, start the local world server from the repository root.

```bash
python Atlas/tools/serve_ornis_atlas.py --init-seed 42
```

Open [http://127.0.0.1:8765/](http://127.0.0.1:8765/). Use `--birdcam-db` to connect an existing observation database. For weather observations, set `KMA_API_KEY` or `KMA_SERVICE_KEY`.

For offline use, the following command validates the packed artwork and writes the map, bird viewer, world gallery, and time simulation to `Atlas/previews/art-v25/`.

```bash
python -m Atlas.tools.ornis.art_v25.build
```

### Data and Model Tools

```bash
bird-data init --workspace ./workspace
bird-data doctor --workspace ./workspace
birdcam-export --help
```

The data commands initialize and check a local workspace. Use `birdcam-export --help` to list export commands and `birdcam-export ce-classifier --help` to see the options for the EfficientNet-B2 classifier.

## Testing

With the [integrated demo](#integrated-demo) running on its default port, check the following in a browser.

1. [Server health](http://127.0.0.1:8000/health) returns `{"status":"ok"}`.
2. The [observations list](http://127.0.0.1:8000/#observations) shows a new record after the synthetic bird leaves the frame.
3. Open [Atlas](http://127.0.0.1:8000/atlas/) from the dashboard and follow the dashboard link back.

## Development Status

The data engine, inference engine, edge runtime, management server, and Atlas simulation have implemented components. Long-term field operation, hardware compatibility, model generalization, and simulation behavior under continuous observations require further validation.

Training datasets, model weights, checkpoints, operational databases, and credentials are maintained outside the repository. The server and Atlas are designed for local or trusted-network use. Public deployment requires additional access controls and a security review.

<a id="ornis-model-research" name="ornis-model-research"></a>

## Model Research

**Once the camera detects a bird, how quickly and accurately can we identify it?** We established a training baseline, chose a backbone and trained it with predictions from a teacher model. We then pursued two goals within the same model family. Atto targeted lower CPU latency. Advanced knowledge distillation (KD) targeted higher accuracy at the same model size.

### Baseline Selection

We varied the number of training photos and how much of MobileNetV2 to fine-tune across 21 species. Validation favored fine-tuning the entire backbone with 1,200 photos per species. That model, trained on 25,200 photos, became **B0**.

### Backbone Selection

Keeping 1,200 photos per species brought the training set to 60,000. The 50-species studies share 4,455 validation photos and 4,451 test photos. We used **validation Macro-F1** to give each species equal weight during checkpoint selection. **Test Top-1** measures the share of photos classified correctly. Evaluating the camera pipeline also requires counting missed detections.

We trained five backbones at 224 × 224 with cross-entropy (CE) and seeds 42, 43 and 44. **ConvNeXt-Tiny (B1)** led with a mean Top-1 of 88.45%, up 5.21 percentage points from MobileNetV2 retrained on 50 species (83.24%).

![Five backbones compared. Dots show training seeds, diamonds show means and bars show 95% intervals from resampling capture groups.](assets/readme/backbone-comparison.png)

Five backbones compared. Dots show training seeds, diamonds show means and bars show 95% intervals from resampling capture groups.

### Resolution & KD Experiment

With BirdTrace (FastViT-MA36) as the teacher, we compared labels alone (KD00) with three additions to CE: logits (KD01), relationships between samples (KD02), or both (KD03). KD03 led on MobileNetV2 in validation. Would it also lead on B1 at either resolution?

| B1 input · seed 42 | KD00 · CE | KD01 · Logits | KD02 · Relations | KD03 · Both |
| --- | ---: | ---: | ---: | ---: |
| 224 × 224 | 88.52% | 90.27% | 88.81% | 90.36% |
| 384 × 384 | 90.86% | **91.89%** | 90.63% | 91.69% |

**Logit distillation at 384 × 384** led on both validation Macro-F1 and test Top-1. At seed 42, raising the resolution alone added 104 correct classifications. Adding logit distillation at that resolution gained another 46. The resulting student, `B1-384-KD01-s42`, became the teacher for Atto.

![Initial MobileNetV2 experiment. Validation selected KD03 (3,783 correct). KD01 led on the test set (3,789).](assets/readme/initial-kd.png)

Initial MobileNetV2 experiment. Validation selected KD03 (3,783 correct). KD01 led on the test set (3,789).

### Atto Experiment

B1 has 27.9 million parameters. ConvNeXt V2 Atto has 3.4 million. We trained Atto from the same initial weights at 384 × 384 and varied the teacher.

| Atto | Teacher | Correct | Test Top-1 |
| --- | --- | ---: | ---: |
| Z00 | None · CE | 3,887 | 87.33% |
| Z01 | BirdTrace | 3,976 | 89.33% |
| **Z02** | **B1 KD01** | **4,005** | **89.98%** |

**Z02**, trained by B1, classified 29 more photos correctly than Z01 trained directly by BirdTrace. It gave up 85 correct predictions relative to B1 while cutting median CPU inference time from 254.57 ms to **69.45 ms**.

### Advanced KD

We returned to ConvNeXt-Tiny as the student and distilled directly from BirdTrace. We tested all 16 combinations of scale-decoupled distillation (SDD), curriculum temperature (CTKD), logit standardization (LS) and entropy-based adaptive distillation (EA-KD), plus a CE control.

| 384 × 384 · seed 42 | Validation Macro-F1 | Test Top-1 | Correct |
| --- | ---: | ---: | ---: |
| CE | 90.38% | 90.81% | 4,042 |
| Vanilla KD | 92.76% | 91.98% | 4,094 |
| KD11001 · SDD + CTKD | **93.21%** | 92.41% | 4,113 |
| KD01001 · CTKD | 93.02% | **92.72%** | 4,127 |
| SDD + CTKD + LS + EA-KD | 90.63% | 90.77% | 4,040 |

Validation selected **KD11001**, which finished two correct predictions behind its teacher. CTKD alone (KD01001) led on the test set among the original 17 students. Combining all four methods cost 54 correct predictions relative to vanilla KD.

![Learning curves for all 17 students. We froze the backbone for 24 epochs and fine-tuned the full model for up to 30 more.](assets/readme/advanced-kd-learning.png)

Learning curves for all 17 students. We froze the backbone for 24 epochs and fine-tuned the full model for up to 30 more.

![Test results for all 17 students. The dotted line marks BirdTrace Top-1.](assets/readme/advanced-kd-test.png)

Test results for all 17 students. The dotted line marks BirdTrace Top-1.

![Main effects and interactions. Averaged over other settings, CTKD added 0.24 percentage points of Top-1 and LS cost 0.62.](assets/readme/advanced-kd-effects.png)

Main effects and interactions. Averaged over other settings, CTKD added 0.24 percentage points of Top-1 and LS cost 0.62.

### KD Head Training

We froze the backbone and trained the classifier head with either CE alone or vanilla KD (CE plus BirdTrace logits at T = 2). For full fine-tuning, each variant used its original recipe with CE and CTKD. KD11001 also used SDD. The last column compares each variant with its own base model on the same 4,451 photos.

| Model | Validation Macro-F1 | Test Top-1 | Test Macro-F1 | Correct | Δ vs. base |
| --- | ---: | ---: | ---: | ---: | ---: |
| KD11001 | **93.21%** | 92.41% | 92.31% | 4,113 | — |
| KD11001-CE | 92.87% | 92.65% | 92.52% | 4,124 | +11 |
| KD11001-Vanilla | 92.60% | 92.50% | 92.38% | 4,117 | +4 |
| KD01001 | 93.02% | 92.72% | 92.60% | 4,127 | — |
| KD01001-CE | 93.02% | 92.54% | 92.35% | 4,119 | −8 |
| **KD01001-Vanilla** | 93.19% | **92.83%** | **92.70%** | **4,132** | +5 |

**KD01001-Vanilla** led on both test metrics. It corrected 41 errors and introduced 36, a net gain of five over KD01001. Vanilla KD also gained four correct predictions for KD11001. CE had opposite effects on the two models, gaining 11 for KD11001 and losing eight for KD01001.

![KD01001 validation curves. Both variants peaked at fine-tuning epoch 13 and stopped at 18.](assets/readme/kd01001-probes.png)

KD01001 variants selected head epoch 4 and fine-tuning epoch 13. Open circles mark the selected checkpoints.

![KD11001 validation curves. The original model had the highest validation Macro-F1.](assets/readme/kd11001-probes.png)

KD11001 retained the highest validation Macro-F1 across all six runs. Both original heads trained for 24 epochs. All four follow-ups stopped after seven.

![Paired differences in test Top-1 and Macro-F1. All four comparisons with the corresponding base model include zero in both 95% intervals.](assets/readme/kd-probe-changes.png)

The Top-1 gain for KD01001-Vanilla was **0.11 percentage points** (95% group bootstrap interval −0.27 to +0.50). These runs used one seed, different GPUs and different head training durations. The SDD cache also differed for KD11001. We will need independent validation before switching models. The Jetson TX2 measurements below cover **KD11001** only.

### KD01001-Vanilla vs. BirdTrace

On the same 4,451 photos with 50 possible species, **KD01001-Vanilla classified 17 more photos correctly** than its teacher. The student alone got 108 right and BirdTrace alone got 91 right.

| Model | Correct | Top-1 | Macro-F1 | Top-3 | Lowest species recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| BirdTrace | 4,115 | 92.45% | 92.37% | 95.80% | 58.89% |
| KD01001-Vanilla | 4,132 | 92.83% | 92.70% | 96.25% | 84.44% |

![Top-1 differences for six students relative to BirdTrace and the contribution of Dusky Thrush to the 17-photo gain.](assets/readme/kd01001-birdtrace.png)

The Top-1 difference was +0.38 percentage points (95% group bootstrap interval −0.23 to +1.02). A post hoc breakdown showed that KD01001-Vanilla identified **80 of 90 Dusky Thrush photos** correctly, compared with 53 for BirdTrace. Across the other 49 species, BirdTrace got 10 more photos right.

### Inference Benchmark

| Model | Teacher | Test Top-1 | Median CPU time | Weights |
| --- | --- | ---: | ---: | ---: |
| Atto Z02 | B1 KD01 | 89.98% | 69.45 ms | 13.0 MiB |
| B1 KD01 | BirdTrace | 91.89% | 254.57 ms | 106.3 MiB |
| KD11001 | BirdTrace | 92.41% | 252.47 ms | 106.3 MiB |
| KD01001-Vanilla | BirdTrace | **92.83%** | 249.82 ms | 106.3 MiB |
| BirdTrace | — | 92.45% | 458.74 ms | 212.1 MiB |

**Atto Z02** was the fastest model in the table on CPU. **KD01001-Vanilla** had a median forward time of 249.82 ms, close to the 252.47 ms recorded for KD11001. We timed the same 256 crops, one at a time on one i5-13600KF thread. Students ran in PyTorch and BirdTrace in ONNX Runtime.

![Validation curves, test Top-1, Macro-F1 and median CPU inference time for the students and their teachers](assets/readme/atto-comparison.png)

Dashed arrows connect teachers to students. Full fine-tuning began at epoch 8 for KD01001-Vanilla and epoch 25 for the other students. Gray segments show decoding and preprocessing. The CPU labels give inference time alone.

![RTX 4070 SUPER comparison of test Top-1, latency, throughput and increase in device memory usage](assets/readme/b1-inference-comparison.png)

On the RTX 4070 SUPER, **KD01001-Vanilla** reached 268.8 images/s with a median FP32 forward pass of 3.31 ms at batch size 1. We measured it in a separate session over five rounds using the same 256 crops.

### Jetson TX2 Benchmark

On the TX2 we timed PNG decoding, preprocessing, transfers, inference and Top-3 output. Capture and detection were outside the timing window. KD11001 ran on TensorRT 8.2.1 at batch size 1, with 16 warm-ups and three passes over the same 256 crops.

Letting TensorRT select FP16 kernels cut median classification time by 22.35%, from 181.99 to **141.31 ms**. Compared with FP32, this cost two correct predictions on 4,451 photos and changed acceptance for eight crops at a confidence threshold of 0.70.

![Mean stage times and throughput by precision on Jetson TX2, comparing inference alone with full crop classification](assets/readme/kd11001-tx2-timing.png)

### Reproducibility

The repository includes the [50-species class order](../configs/species-50.json) and [export tools](../src/tools/). Experiment scripts, data splits, teacher predictions and checkpoints are archived separately under `b1-kd-resolution-factorial`, `atto-384` and `runpod-advanced-kd-50-s42`.

For Atto, Advanced KD and the follow-ups, we computed 95% intervals from 10,000 paired bootstrap samples of 3,248 capture groups. Each study used one training seed, so the intervals reflect uncertainty from test composition only.
