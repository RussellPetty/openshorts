# Multi-stage build for smaller final image
FROM python:3.11-slim AS builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
# Copy and install Python dependencies
COPY requirements.txt constraints.txt ./
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt
# --no-deps: mediapipe declares numpy<2, but the app runs on numpy 2 + OpenCV 5.
# 0.10.21 gives the same face boxes, mouth readings and crop plans as 0.10.14
# there. Releases from 0.10.30 drop mp.solutions, which main.py and
# speaker_reframe.py use. Its runtime dependencies are in requirements.txt.
RUN pip install --no-cache-dir --no-deps mediapipe==0.10.21

# bgutil POT HTTP server — pull the official prebuilt image instead of
# building from source. Image ships /app/{build,node_modules} ready to run
# via `node build/main.js`; we copy /app + its node binary into the final
# stage. Pinned to 1.3.1 to match the Python plugin.
FROM brainicism/bgutil-ytdlp-pot-provider:1.3.1 AS bgutil

# Final stage
FROM python:3.11-slim

WORKDIR /app

# Install FFmpeg, OpenCV deps, and Node.js for yt-dlp's challenge solver.
# bgutil's canvas runtime libs (cairo/pango/jpeg/gif/pixman/rsvg) come along
# for the ride — same packages are also bundled in the brainicism image, but
# having them here lets us run the bgutil binary with our own Node if needed.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    curl \
    ca-certificates \
    xz-utils \
    libcairo2 \
    libpango-1.0-0 \
    libpangocairo-1.0-0 \
    libjpeg62-turbo \
    libgif7 \
    libpixman-1-0 \
    librsvg2-2 \
    # --- CloakBrowser: virtual display + stealth-Chromium runtime libraries ---
    xvfb \
    # Font set matching CloakBrowser's own reference image, so its Windows spoof
    # has coherent font enumeration (weak fonts make Cloudflare escalate the challenge).
    fonts-liberation \
    fonts-noto-color-emoji \
    fonts-unifont \
    fonts-freefont-ttf \
    fonts-ipafont-gothic \
    fonts-wqy-zenhei \
    fonts-tlwg-loma-otf \
    libfontconfig1 \
    fontconfig \
    libgdk-pixbuf-2.0-0 \
    libnss3 \
    libnspr4 \
    libatk1.0-0 \
    libatk-bridge2.0-0 \
    libcups2 \
    libdrm2 \
    libxkbcommon0 \
    libxcomposite1 \
    libxdamage1 \
    libxfixes3 \
    libxrandr2 \
    libgbm1 \
    libasound2 \
    libatspi2.0-0 \
    libx11-6 \
    libxcb1 \
    libxi6 \
    libxtst6 \
    libxcursor1 \
    && rm -rf /var/lib/apt/lists/*

# Install Node.js from official binary (nodesource scripts are unreliable)
RUN ARCH=$(dpkg --print-architecture) \
    && if [ "$ARCH" = "amd64" ]; then NODE_ARCH="x64"; else NODE_ARCH="$ARCH"; fi \
    && curl -fsSL "https://nodejs.org/dist/v20.18.3/node-v20.18.3-linux-${NODE_ARCH}.tar.xz" \
       | tar -xJ -C /usr/local --strip-components=1 \
    && node --version

# Pull the prebuilt bgutil POT server out of the official image: /app contains
# build/, node_modules/, package.json. We also copy the image's Node 25 binary
# under a separate name so the bgutil server runs with the runtime it was
# built and tested against (its native deps were compiled for that ABI).
ENV BGUTIL_DIR=/opt/bgutil
COPY --from=bgutil /app ${BGUTIL_DIR}
COPY --from=bgutil /usr/local/bin/node /usr/local/bin/node-bgutil
RUN test -f ${BGUTIL_DIR}/build/main.js \
    && /usr/local/bin/node-bgutil --version

# Copy virtual env from builder and make writable for runtime upgrades
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1

# Copy application code
COPY . .

# Register the bundled caption fonts (Anton, Montserrat ExtraBold) and the
# UI-name -> real-font aliases with fontconfig so libass resolves the presets.
RUN mkdir -p /usr/local/share/fonts/openshorts \
    && cp fonts/*.ttf /usr/local/share/fonts/openshorts/ \
    && cp fonts/openshorts-fontmap.conf /etc/fonts/conf.d/60-openshorts.conf \
    && fc-cache -f

# Create a non-root user (Moved up)
RUN groupadd -r appuser && useradd -r -g appuser -d /app -s /sbin/nologin appuser

# Create directories including Ultralytics cache config
RUN mkdir -p /app/uploads /app/output /tmp/Ultralytics

# Symlink bgutil into appuser's home so the Python plugin's script-mode
# fallback lookup (~/bgutil-ytdlp-pot-provider/server/*) resolves to our
# /opt/bgutil install. The HTTP provider is the primary path, but script
# mode is a useful safety net when the server probe fails.
RUN mkdir -p /app/bgutil-ytdlp-pot-provider \
    && ln -s /opt/bgutil /app/bgutil-ytdlp-pot-provider/server

# Fix permissions: /app for code/uploads, /tmp/Ultralytics for AI cache,
# /opt/venv for runtime upgrades, /opt/bgutil so the bgutil HTTP server can
# be started by appuser.
RUN chown -R appuser:appuser /app /tmp/Ultralytics /opt/venv /opt/bgutil \
    && chown -hR appuser:appuser /app/bgutil-ytdlp-pot-provider

# Switch to non-root user
USER appuser

# Fail the build, not a customer's clip, if face tracking cannot run.
RUN python -c "import numpy as np, mediapipe as mp; f = np.zeros((240, 320, 3), np.uint8); \
mp.solutions.face_detection.FaceDetection(model_selection=1).process(f); \
mp.solutions.face_mesh.FaceMesh(static_image_mode=True).process(f); print('face tracking ok', mp.__version__)"

# Pre-download YOLO model on build (now running as appuser)
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

# Pre-download the default faster-whisper model ("small", ~460MB int8 —
# transcription.DEFAULT_WHISPER_MODEL) so the first job after a deploy does not
# stall on the download. A WHISPER_MODEL override still downloads at runtime.
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8')" \
    || echo "[build] whisper model pre-download failed; will download on first job"

# Pre-download the CloakBrowser stealth Chromium (~200MB) at build time so the
# first /api/transcribe request doesn't stall on it — and a runtime network blip
# can't break the download path. Cached under appuser's writable /app home.
ENV CLOAKBROWSER_CACHE_DIR=/app/.cloakbrowser
RUN python -m cloakbrowser install \
    || echo "[build] cloakbrowser install failed; will lazy-download at runtime"

# Expose FastAPI port
EXPOSE 8000

# Container start: starts Xvfb for CloakBrowser, then execs uvicorn.
# `exec` keeps uvicorn as PID 1 so SIGTERM still shuts the container down.
# (The bgutil POT server copied above is no longer launched — it only served
# the unreachable yt-dlp path; the stage can be dropped in a later cleanup.)
# start.sh came in via `COPY . .` above; we already chowned /app to appuser.
USER root
RUN chmod +x /app/start.sh
USER appuser
CMD ["/app/start.sh"]
