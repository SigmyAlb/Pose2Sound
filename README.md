# Pose2Sound Pose Based Audio Controller

Aicha Teresa Etna (5166361), Lorenzo Ubbiali (5203925)

Pose2Sound turns body movements into music in real time using a webcam. Video is
processed **locally** on the edge device (Python, OpenCV, MediaPipe); the resulting
musical commands drive **Sonic Pi**. The system exists in two flavours:

|Variant|Folder|How it works|Release zip|
|-|-|-|-|
|**Centralized**|[`central/`](central)|Both edge nodes publish events over **MQTT**; **Node-RED** turns them into **OSC** for Sonic Pi and into metrics stored in **InfluxDB**, shown in a **Grafana** dashboard (multi-edge monitoring).|`pose2sound-central.zip`|
|**Standalone melodic**|[`standalone/melodic/`](standalone/melodic)|A single device, no network: the edge script sends **OSC/UDP** directly to Sonic Pi.|`pose2sound-melodic-standalone.zip`|
|**Standalone drums**|[`standalone/drums/`](standalone/drums)|Same, for the virtual drum kit.|`pose2sound-drums-standalone.zip`|

## 

## What is (and is not) in this repository

This repository contains the **source of the project**: the edge nodes, the Sonic Pi
scripts, the Node-RED flow, the Grafana dashboard and the Docker Compose file for the
monitoring stack.

Deliberately **left out** to keep it focused, but available as ready-to-run zips in the
[Releases](../../releases) page (one per variant above):

* **MediaPipe models** (`models/\*.task`, \~14 MB): `pose\_landmarker\_lite.task` and
`gesture\_recognizer.task`, official pretrained models from Google, unmodified. The
scripts load them from `models/` relative to the folder they are run from.
* **Setup scripts** for a fresh machine (generation of local credentials, InfluxDB
initialisation, Grafana provisioning) and Node-RED `settings.js`. Credentials are
generated locally and never committed.
* **Tests** (unit tests with simulated camera/MQTT/OSC, Node-RED flow checks, live checks).

## 

## Requirements

* A recent Python 3 supported by MediaPipe, and a webcam – `pip install -r requirements.txt`
* [Sonic Pi](https://sonic-pi.net/) (listens for OSC on UDP port 4560)
* Centralized variant only: Docker (InfluxDB + Grafana), an MQTT broker such as
Mosquitto on `127.0.0.1:1883`, and Node.js with Node-RED.

## 

## MQTT topics and monitored data (centralized variant)

Each edge publishes under `pose2sound/<device\_id>/`:

* `events` – notes played, drum hits (with volume, effect mix, drum cell)
* `status` – once per second: tracking on/off, frame rate, processing time (ms)
* `presence` – `online`/`offline` (retained; `offline` is also the MQTT last-will, so a crashed node is detected)

Node-RED forwards `events` to Sonic Pi as OSC and writes all three topics to
InfluxDB; Grafana shows connected devices, notes played, percussion hits, frame
rate and processing time per edge, with full history. The edge nodes read the broker
address, device id and camera index from constants at the top of the scripts
(`BROKER`, `DEVICE\_ID`, `CAMERA`).

