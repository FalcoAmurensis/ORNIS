# ORNIS

**Ornithological Recognition Network and Inference System**

ORNIS is an automated bird monitoring platform combining edge-based computer vision, observation management, model research, and ecological visualization. It detects birds from camera input, identifies species using a custom inference engine, and stores observation events for centralized management and visualization.

ORNIS currently identifies [50 bird species](../configs/species-50.json). The available data and computing resources limit how many species we can train the classifier to recognize. The model research below compares ways to train and deploy bird classifiers on resource-constrained devices.

[한국어 사용 안내](../README.ko.md) · [Download the standalone Markdown file](../README.md?raw=1) · [Getting started](#getting-started) · [Model research and results](#ornis-model-research)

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

## Model Research & Knowledge Distillation

The ORNIS experiments investigated how model architecture, knowledge distillation, and input resolution affect classification accuracy and inference cost on resource-constrained edge devices. The [model progress chart](#model-progress) compares training, accuracy and CPU time. The fixed test measures species classification on 4,451 photos. Evaluating the full camera pipeline also requires counting missed detections.

### Backbone Selection

The backbone study trained five classifiers at 224 × 224 with cross-entropy. MobileNetV2 (B0) was the baseline. ConvNeXt-Tiny (B1) had the highest mean Top-1 across three seeds and the lowest single-image latency on the test GPU.

| Backbone | Mean Top-1 | GMAC/image | Batch 1 p50 / p95 (ms) | Batch 32 images/s | Batch 32 peak GPU memory (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 | 83.24% | 0.300 | 3.63 / 9.87 | 2,704.0 | 380.8 |
| EfficientNet-B0 | 85.43% | 0.385 | 5.26 / 14.09 | 2,262.6 | 386.6 |
| EfficientNet-B2 | 85.49% | 0.658 | 7.63 / 20.09 | 1,535.3 | 400.9 |
| EfficientNet-B3 | 85.89% | 0.961 | 8.85 / 21.83 | 1,105.4 | 570.0 |
| ConvNeXt-Tiny | 88.45% | 4.455 | 3.25 / 7.92 | 1,053.7 | 526.2 |

GMAC counts billions of multiply–accumulate operations in convolutional and linear layers. The benchmark used the seed 42 checkpoints and 256 preprocessed images on an RTX 4070 SUPER. Timing covers the PyTorch FP32 forward pass. Peak memory counts allocated tensors.

![Paired change in fixed-test Top-1 for four backbones relative to MobileNetV2](assets/readme/backbone-comparison.png)

With cross-entropy training, ConvNeXt-Tiny gained an average of 5.21 percentage points over MobileNetV2 on the same 4,451 test photos. Each dot is one training seed (42, 43 or 44), the diamonds show the means, and the bars show 95% intervals from resampling capture groups.

The separate **B2 candidate review** ranked the other four backbones by mean test Top-1. EfficientNet-B3 led that group but required 46.2% more multiply–accumulate operations per image than EfficientNet-B2 for a gain of 0.40 percentage points (95% interval −0.23 to +1.03).

EfficientNet-B3 did not advance to distillation. The project’s B2 designation remains open. The `efficientnet-b2-ce-s42` package used to test model swaps takes its name from the EfficientNet-B2 architecture.

### Knowledge Distillation

BirdTrace (FastViT-MA36) is used as a teacher model for transferring classification knowledge to smaller student architectures. The initial experiments compared four training objectives.

| Experiment | Training objective |
|---|---|
| KD00 | Cross-entropy baseline |
| KD01 | Cross-entropy + logit distillation |
| KD02 | Cross-entropy + relational distillation |
| KD03 | Cross-entropy + logit and relational distillation |

All four objectives use the ground-truth class labels. KD01 through KD03 add supervision from BirdTrace.

![MobileNetV2 validation Macro-F1 by epoch and fixed-test scores for KD00 through KD03](assets/readme/initial-kd.png)

For the 224 × 224 MobileNetV2 student, validation Macro-F1 selected KD03 (asterisk). On the fixed test, KD03 correctly classified 3,783 of 4,451 photos. KD01 had the highest test Top-1 with 3,789 correct.

The B1 study repeated all four objectives at 224 × 224 and 384 × 384. The 384 × 384 logit student (`B1-384-KD01-s42`) had the highest validation Macro-F1. It classified 4,090 photos correctly (91.89%), up from 3,940 (88.52%) for the 224 × 224 cross-entropy baseline with the same seed. This student later served as a teacher for Atto.

### ConvNeXt V2 Atto

The Atto study tested how much of B1’s accuracy a smaller classifier could retain at a lower CPU cost. ConvNeXt V2 Atto has 3.4 million parameters, compared with 27.9 million for ConvNeXt-Tiny. All three Atto runs started from the same ImageNet weights (`convnextv2_atto.fcmae_ft_in1k`) and used 384 × 384 inputs, seed 42 and 24 epochs of classifier training with the backbone frozen.

Z00 used ground-truth cross-entropy (CE) alone. Z01 and Z02 added logit distillation from different teachers, using CE + 0.5 × T² × KL(teacher ‖ student) at T = 2. Validation Macro-F1 selected the fine-tuning epoch for each run and **Z02** as the representative Atto model.

Z02 classified 118 more photos correctly than Z00 (+2.65 percentage points, 95% interval +1.93 to +3.39) and 29 more than Z01 (+0.65 points, +0.02 to +1.27). It trailed its own Tiny teacher by 85 photos (1.91 points).

### Model progress

The three Atto runs share the same test set with two ConvNeXt-Tiny students and their teacher, BirdTrace. **KD11001** is the student selected by validation Macro-F1 in the [Advanced KD study](#advanced-knowledge-distillation). It finished two correct predictions behind BirdTrace. **Z02** was the strongest Atto student, with a median CPU inference time of 69.45 ms.

![Validation curves, test Top-1, test Macro-F1 and CPU time for Atto, B1 Tiny, KD11001 and BirdTrace. Dashed arrows connect BirdTrace to Z01, B1 Tiny and KD11001, and B1 Tiny to Z02.](assets/readme/atto-comparison.png)

Both test panels use the same 4,451 photos and percentage scale. Top-1 gives each photo equal weight. Macro-F1 averages the F1 scores of all 50 species, giving each species equal weight.

Dashed arrows (`KD T->S`) point from teacher to student. BirdTrace taught Z01, B1 Tiny and KD11001 directly. B1 Tiny (`B1-384-KD01-s42`) then taught Z02. Z00 used labels alone. Open circles mark the selected checkpoints. The chart counts epochs from the start of training, while the table counts from the start of fine-tuning.

| Model | Teacher | Selected epoch | Validation Macro-F1 | Correct / 4,451 | Test Top-1 | Test Macro-F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Z00 | None (CE only) | 11 | 87.98% | 3,887 | 87.33% | 87.10% |
| Z01 | BirdTrace | 16 | 89.73% | 3,976 | 89.33% | 89.39% |
| Z02 | B1 Tiny | 28 | 90.15% | 4,005 | 89.98% | 89.87% |
| B1 Tiny | BirdTrace | 12 | 92.74% | 4,090 | 91.89% | 91.70% |
| KD11001 | BirdTrace | 18 | 93.21% | 4,113 | 92.41% | 92.31% |
| BirdTrace | — | — | — | 4,115 | 92.45% | 92.37% |

#### CPU benchmark

Each model ran in a separate process on one Intel Core i5-13600KF thread, with batch size 1, 16 warm-up calls and the same 256 test crops. KD11001 ran in a later session with the same benchmark and reproduced all 256 stored Top-1 predictions. The chart labels show median inference time for the forward pass. Gray segments show decoding and preprocessing separately. Peak resident memory (RSS) includes the runtime.

| Model | CPU runtime | Inference p50 / p95 (ms) | Crops/s | Peak RSS (MiB) | Weights (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Z00 | PyTorch | 66.99 / 71.62 | 14.9 | 757.1 | 13.0 |
| Z01 | PyTorch | 68.30 / 72.25 | 14.6 | 759.5 | 13.0 |
| Z02 | PyTorch | 69.45 / 74.16 | 14.3 | 758.4 | 13.0 |
| B1 Tiny | PyTorch | 254.57 / 260.46 | 3.9 | 859.0 | 106.3 |
| KD11001 | PyTorch | 252.47 / 260.10 | 4.0 | 858.0 | 106.3 |
| BirdTrace | ONNX Runtime | 458.74 / 468.20 | 2.2 | 466.6 | 212.1 |

Z02 used 27.3% of its teacher’s median inference time and 12.2% of its weight storage. Peak RSS fell much less, from 859.0 to 758.4 MiB. These measurements apply to the host CPU. Performance on a Raspberry Pi Zero remains untested.

### Advanced Knowledge Distillation

A full factorial experiment evaluates four additional distillation techniques using an ImageNet-pretrained ConvNeXt-Tiny student at 384 × 384 resolution.

| Method | Description |
|---|---|
| SDD | Scale-Decoupled Distillation using global and regional predictions |
| CTKD | Curriculum Temperature Knowledge Distillation |
| LS | Logit Standardization |
| EA-KD | Entropy-based Adaptive Knowledge Distillation |

All 16 combinations of the four techniques are evaluated alongside an independently trained cross-entropy control, resulting in 17 student configurations.

#### Experimental Setup

| Parameter | Configuration |
|---|---|
| Number of species | 50 |
| Training images | 60,000 |
| Validation images | 4,455 |
| Test images | 4,451 |
| Teacher | BirdTrace FastViT-MA36 |
| Student | ConvNeXt-Tiny |
| Student input resolution | 384 × 384 |
| Initialization | ImageNet pretrained |
| Advanced KD design | Full 2⁴ factorial |
| Random seed | 42 |
| Optimizer | AdamW |
| Classifier head training (backbone frozen) | 24 epochs |
| Fine-tuning | Up to 30 epochs |
| Compute infrastructure | RunPod |
| Training GPUs | RTX 5090, RTX PRO 4500 Blackwell |

Checkpoints and the representative student model are selected using validation Macro-F1. Final comparisons are performed on a fixed test partition after model selection.

![Validation Macro-F1 over head training and fine-tuning for all 17 students](assets/readme/advanced-kd-learning.png)

The left panel covers 24 epochs of classifier-head training with the backbone frozen. The right panel follows fine-tuning. The highlighted lines show cross-entropy (CE), vanilla KD, CTKD and SDD + CTKD.

#### Experimental Results

The factorial study indicates that additional distillation techniques do not consistently improve classification performance. Their effectiveness depends on the combination of training objectives.

| Configuration | Top-1 change vs. vanilla KD |
|---|---:|
| CTKD | +0.74 pp |
| SDD + CTKD | +0.43 pp |
| SDD + CTKD + LS + EA-KD | −1.21 pp |

Validation Macro-F1 selected **KD11001** (SDD + CTKD). **KD01001** (CTKD alone) achieved the highest observed test accuracy, exceeding the BirdTrace teacher by 12 correctly classified images on the fixed test set.

Across the factorial design, CTKD produced an average Top-1 effect of +0.24 percentage points, while Logit Standardization produced an average effect of −0.62 percentage points.

These results suggest that improvements from individual distillation methods are not necessarily additive.

![Fixed-test Top-1 and Macro-F1 for 17 students with BirdTrace Top-1 as a reference line](assets/readme/advanced-kd-test.png)

Each row shows one student’s Top-1 and Macro-F1 on the same photos. The dotted line marks the teacher’s Top-1. On this test, KD11001 classified 108 more photos correctly than [Atto Z02](#convnext-v2-atto), a difference of 2.43 percentage points.

| Model | Validation Macro-F1 | Correct / 4,451 | Test Top-1 | Test Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Cross-entropy control | 90.38% | 4,042 | 90.81% | 90.68% |
| Vanilla KD | 92.76% | 4,094 | 91.98% | 91.79% |
| SDD + CTKD (validation-selected) | 93.21% | 4,113 | 92.41% | 92.31% |
| CTKD (highest test Top-1) | 93.02% | 4,127 | 92.72% | 92.60% |
| SDD + CTKD + LS + EA-KD | 90.63% | 4,040 | 90.77% | 90.63% |
| BirdTrace (teacher) | — | 4,115 | 92.45% | 92.37% |

![Four main effects and eleven interactions on fixed-test Top-1 and Macro-F1](assets/readme/advanced-kd-effects.png)

Each main effect averages the change from enabling one technique across the eight settings of the other three. Interaction rows compare the eight positive-sign and eight negative-sign combinations. Bars show Top-1 change and diamonds show Macro-F1 change, both in percentage points.

#### KD11001 linear probes

Two follow-up runs changed how the classifier head learned while the backbone was frozen. KD11001-CE used only the labels. KD11001-Vanilla added BirdTrace logit distillation at T = 2. All three runs then fine-tuned the full model with CE + SDD + CTKD for up to 30 epochs, stopping after five epochs without a validation Macro-F1 improvement.

| Run | Probe loss | Probe epochs | Fine-tuning epochs (selected) | Validation Macro-F1 | Test Top-1 (correct) | Test Macro-F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| KD11001 | CE + SDD + CTKD | 24 | 23 (18) | 93.21% | 92.41% (4,113) | 92.31% |
| KD11001-CE | CE | 7 | 17 (12) | 92.87% | 92.65% (4,124) | 92.52% |
| KD11001-Vanilla | CE + logit KD | 7 | 19 (14) | 92.60% | 92.50% (4,117) | 92.38% |

![Validation Macro-F1 for the three KD11001 training runs with open circles at the selected fine-tuning checkpoints](assets/readme/kd11001-probes.png)

The original KD11001 retained the highest validation Macro-F1. Both follow-up probes stopped at epoch 7 under a 12-epoch limit with patience 3. The original ran on an RTX 5090, while the follow-ups used an RTX 4070 SUPER and a separately generated SDD cache. These differences limit how much of the result we can attribute to the probe loss alone.

### Evaluation and Statistical Analysis

The studies used the following metrics and comparisons.

- Top-1 and Top-3 accuracy
- Macro-F1 and balanced accuracy
- Per-species recall and confusion matrices
- Expected Calibration Error (ECE)
- Negative Log-Likelihood (NLL)
- Brier score
- Paired prediction comparisons
- Grouped bootstrap confidence intervals
- Factorial main effects and interaction analysis

The Atto, Advanced KD and linear probe comparisons use 10,000 paired bootstrap samples of the 3,248 capture groups. Resampling whole groups keeps related photos together. The intervals describe uncertainty from test-set composition. Each study used one training seed, so variation across training runs remains unmeasured.

On the same 4,451 photos, SDD + CTKD corrected 94 of vanilla KD’s errors and introduced 75 new errors. Its gain of 0.43 percentage points had a 95% interval of −0.16 to +1.00 when the 3,248 capture groups were resampled. For CTKD alone, 95 corrections and 62 new errors gave a gain of 0.74 points (95% interval +0.19 to +1.31).

Compared with the original KD11001, the CE probe corrected 64 errors and introduced 53 (+11 correct, +0.25 points, 95% interval −0.21 to +0.73). The vanilla KD probe corrected 52 and introduced 48 (+4 correct, +0.09 points, −0.34 to +0.53). Both intervals include zero.

### Inference and Deployment

Distillation methods are applied during training and do not introduce additional inference modules into the deployed student architecture.

Selected models are evaluated for CPU and GPU execution, memory consumption, and compatibility with ONNX Runtime and TensorRT. The deployment pipeline is designed to support legacy NVIDIA Jetson hardware as well as general-purpose computing environments.

![Eight B1 checkpoints, KD11001 and BirdTrace on an RTX 4070 SUPER. KD11001 achieved 92.41% Top-1, 3.15 ms median latency, 283.2 images/s and a 268 MiB increase in CUDA memory.](assets/readme/b1-inference-comparison.png)

The B1 study measured eight ConvNeXt-Tiny checkpoints in PyTorch and BirdTrace in ONNX Runtime with CUDA. A later run used the same PyTorch benchmark for the original, validation-selected **KD11001**. It reproduced all 256 stored Top-1 predictions in each of five rounds.

Accuracy uses all 4,451 test photos. Each timed round cycled through the same 256 photos for at least three seconds on an RTX 4070 SUPER at FP32 and batch size 1. Timing covers the forward pass from GPU input to output logits. CUDA memory is the median peak increase over the pre-load baseline across three fresh processes.

#### Jetson TX2 precision

The TX2 study ran the original KD11001 on TensorRT 8.2.1 at batch size 1. Accuracy covers all 4,451 test photos. Each mode processed the same 256 crops three times after 16 warm-up calls per process. The table measures classification from decoding an in-memory PNG through resizing, normalization, device transfers, inference and Top-3 output. Camera capture and detection are outside this timing window.

| Precision | Correct / 4,451 | Test Top-1 | Test Macro-F1 | Classification p50 / p95 (ms) | Crops/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 4,113 | 92.406% | 92.311% | 181.99 / 194.10 | 5.45 |
| FP16 auto | 4,111 | 92.361% | 92.266% | 141.31 / 154.14 | 7.01 |
| Mixed FP16/FP32 | 4,111 | 92.361% | 92.266% | 297.68 / 310.11 | 3.35 |

![Jetson TX2 mean time by processing stage and throughput for inference alone and full crop classification](assets/readme/kd11001-tx2-timing.png)

FP16 auto let TensorRT choose FP16 or FP32 kernels and reduced median classification time by 22.35% relative to FP32. Four Top-1 predictions changed, with two fewer correct. At a confidence threshold of 0.70, eight crops changed acceptance status.

### Reproducibility

The [50-species configuration](../configs/species-50.json) defines the class order. The archived studies are `b1-kd-resolution-factorial`, `atto-384` and `runpod-advanced-kd-50-s42`. The Atto and Advanced KD comparisons use matching photo IDs, capture groups and labels.

Reproducing these studies requires the separately archived experiment scripts, dataset splits, teacher predictions, and checkpoints. The [export utilities](../src/tools/) support model conversion and verification.
