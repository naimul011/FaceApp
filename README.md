# FaceApp

Swap faces and whole heads from your Android phone, with the AI models running on **your own computer**. No cloud, no account.

**[Download the APK](dist/FaceApp-1.2.0.apk)** (Android 10 or newer)

| Pick pictures | Tune | Results |
|---|---|---|
| ![](docs/swap.jpg) | ![](docs/more.jpg) | ![](docs/running.jpg) |

*The people in these screenshots are AI-generated and do not exist.*

## What it does

- **Head swap**: replaces the whole head, hair included, and keeps the body, clothes, light and background. Photos only.
- **Face swap**: replaces the face and keeps the original hair. Photos and videos.
- **Image to video**: animates a photo with Wan 2.1 I2V at 480p or 720p. Photos only.
- **One to eight photos of the new person.** Choose how they are used:
  - *Best match* uses the photo whose angle fits best.
  - *Combine all* shows the model up to three photos at once.
  - *One result per photo* makes a result from each, sorted by likeness.
  - *Identity lock* refines the new head using all of the photos.
- **20 models**: swap models offer 10 to 14 options for likeness, restoration, masks and more; image editing and Wan I2V include prompt, quality and seed options.

| Head swap | Face swap |
|---|---|
| FLUX.2 klein 4B + BFS 1.1 / BFS 1 (fast) | InSwapper, HyperSwap 1A/1B/1C, Ghost 1/2/3 |
| Qwen-Image-Edit 2511 + BFS 5 / BFS 5 original (best quality) | SimSwap 256/512, HifiFace, UniFace, BlendSwap |

Image-to-video uses the official Wan 2.1 I2V 14B 480p or 720p model. Models that are not on the computer yet are downloaded from Hugging Face the first time they are used.
Image editing uses Qwen-Image-Edit 2511 (20B) or FLUX.2 klein (4B), with the same local model cache as head swap.

## Set up the computer

You need Linux, an NVIDIA GPU, `ffmpeg`, and two existing Python environments:

1. [FaceFusion](https://github.com/facefusion/facefusion) 3.7 or newer, installed with CUDA.
2. An environment with `torch`, `diffusers` 0.38 or newer, `transformers` and `peft` (for head swap).

```bash
cd server
./setup.sh
cp .env.example .env    # only if your folders differ from the defaults
./run.sh --lan
```

The head swap, image edit and Wan I2V models download from Hugging Face on first use when they are not already cached.
Everything runs fastest with 27 GB (FLUX), 64 GB (Qwen) or 56 GB (Wan) of free GPU memory. With less, parts of the model move to system memory and it gets slower. Wan I2V needs at least 10 GB free for 480p or 15 GB for 720p.

## Connect the phone

1. Install the APK. Android asks you to allow installs from your browser or file manager.
2. Open the app, tap **Scan code** and point it at the QR code in the terminal. You can also paste the link printed under it.

The phone must be able to reach the computer: same Wi-Fi, or a VPN such as Tailscale (`./run.sh --lan --address <VPN address>`).
If it can't connect, allow TCP port 8443 in the computer's firewall.

### When the computer is on another network

If a laptop can reach the computer over SSH (for example through a work VPN) and shares Wi-Fi with the phone, let it relay:

```bash
# on the computer: LAPTOP_IP is the laptop's Wi-Fi address, such as 192.168.1.20
./run.sh --address LAPTOP_IP
# on the laptop: keep this running
ssh -N -L 0.0.0.0:8443:127.0.0.1:8443 USER@COMPUTER
```

The server stays closed to the network, and the app still checks the computer's own certificate.

## Security and privacy

- Traffic is encrypted. The QR code carries the fingerprint of the server's certificate, and the app talks to that computer only.
- Every request needs the token in the QR code, so treat the code like a password. To revoke it, delete `server/data/token`, restart, and scan again.
- Without `--lan`, the server accepts connections from the computer itself only.
- Uploaded pictures are deleted as soon as a swap ends. Results stay in `server/data` until you delete them in the app.

## Use it responsibly

Only use photos of people who have agreed to it. The app asks you to confirm permission each time. Pictures containing nudity are refused using FaceFusion's content check; image edits check the source and result, and Wan I2V checks the source and every generated frame. Results carry an "AI-generated" note in their metadata.

Model licences differ from this code. In particular, InsightFace models such as InSwapper are for non-commercial research use. Check each licence before using results commercially.

## Development

```
server/faceapp/      API, queue and swap pipeline
server/faceapp/catalog.py   every model and option; the app draws its controls from this
server/workers/      GPU processes, each run in the environment its models need
android/             Kotlin and Jetpack Compose app
```

```bash
cd server && .venv/bin/python -m pytest        # no GPU needed
cd android && ./gradlew testDebugUnitTest      # needs JDK 17+ and the Android SDK
./gradlew assembleRelease                      # signed with android/keystore.properties if present
```

Set `FACEAPP_PAIR_LINK` and `FACEAPP_TEST_IMAGES` (a folder with `body.png`, `ref1.png`, `ref2.png`, `ref3.png`) to also run the app's tests against a live server.
