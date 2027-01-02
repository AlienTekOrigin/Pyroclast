# Pyroclast in Docker (Linux)

Runs the server without installing ROCm or Rust on the host. The host needs the `amdgpu` driver and Docker with Compose.

The default Compose file uses a published runtime image: Ubuntu 24.04 with the HIP runtime, Pyroclast, Python with Pillow for pictures, and `curl` for UI downloads. Without Python it was about 440 MB; Python should add about 50 MB. A local build needs AMD's `rocm/dev-ubuntu-24.04:10.2.0-full`, a download of about 9 GB and about 23 GB on disk. Docker keeps that image until you remove it.

## Start

1. Put the model in a folder, for example `/home/you/models`. See [MODELS.md](MODELS.md).
2. Write the settings for your PC, here with a model that lies in `/home/you/models`:

   ```sh
   tools/docker_env.sh /home/you/models NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf
   ```

   It fills in the card, the groups that may use it, your user, the chip, and how much RAM the model gets. It says so if the driver or a supported card is missing, if the card or the model may not be used by you, or if the model is a link out of its folder, which the container could not follow. Settings that `.env` already has stay as they are.
   Then look through `.env`, above all at `DRAFT` and `EYES`. Each setting is explained there. By hand it works too: `cp .env.example .env`, and change it.

3. Create the UI data folder and make it writable by `PUID`/`PGID`, with appropriate permissions. The example uses `/home/you/pyroclast/ui-data`:

   ```sh
   mkdir -p /home/you/pyroclast/ui-data
   ```

   If you use another `UI_DATA_DIR`, create that folder instead. The UI bind mount uses `create_host_path: false`, so Docker will not create a missing folder for you.

4. Start with the published image:

   ```sh
   docker compose pull
   docker compose up -d
   curl http://127.0.0.1:8083/health
   ```

   The default `compose.yaml` uses `ghcr.io/AlienTekOrigin/Pyroclast:latest`. The image is published when a `v*` tag is pushed to `AlienTekOrigin/Pyroclast`; until then, use the local-build instructions below. Loading a big model can take minutes. `docker compose ps` shows `starting` until it is done, then `healthy`.

   For a local build instead, include `compose.build.yaml`:

   ```sh
   COMPOSE_FILE=compose.yaml:compose.build.yaml docker compose up -d --build
   ```

The server answers at `http://127.0.0.1:8083/v1`.

## Paths and folders

| Setting | Applies to | Meaning |
| --- | --- | --- |
| `UI_DATA_DIR` | Host and Compose | Host folder mounted at `/data`; defaults to `/home/you/pyroclast/ui-data` when unset. |
| `PYROCLAST_DATA_ROOT` | Container | Root for UI settings, chats, logs, and download state; Compose sets it to `/data`. |
| `DOWNLOADS_DIR` | Host, optional | Host folder for a separate downloads mount; used only when you add the example below. |
| `PYROCLAST_DOWNLOADS` | Container, optional | Separate downloads directory; when unset, downloads use `<data-root>/downloads`. |
| `MODELS` | Host and Compose | Host folder `/home/you/models`, mounted read-only at `/models`; do not use it as a downloads destination. |

## Published images

The default `compose.yaml` uses `ghcr.io/AlienTekOrigin/Pyroclast:latest`. When a `v*` tag is pushed to `AlienTekOrigin/Pyroclast`, `.github/workflows/publish-docker.yml` builds the runtime image for all supported chips and publishes it to GHCR with SBOM and provenance attestations. Tags pushed to a fork do not publish an image.

For the main repository, choose a released tag:

```sh
docker pull ghcr.io/AlienTekOrigin/Pyroclast:latest
docker pull ghcr.io/AlienTekOrigin/Pyroclast:v0.7.6
```

To use the published image with the default Compose file:

```sh
docker compose pull
docker compose up -d
```

To build locally instead, include `compose.build.yaml`:

```sh
COMPOSE_FILE=compose.yaml:compose.build.yaml docker compose up -d --build
```

To use a specific release, change the `image` value or provide an override. The publishing workflow uses `GITHUB_TOKEN` with `packages: write`; no separate registry password is required.

## Good to know

- **Memory:** set `RAM` and `MEM_LIMIT` to what your PC can spare. If the container reaches its limit it is stopped, and the rest of the PC stays usable. Keep `MEM_LIMIT` well above `RAM`, because parked chats and other buffers come on top of it, as in the example above.
- **Full image:** for a local build, set `TARGET=full` in `.env` and include `compose.build.yaml`. That keeps the whole ROCm image, about 23 GB. The prebuilt runtime image does not use `TARGET`.
- **Build size and time:** for a local build, keep `CHIPS=gfx1100` for your card and `TARGET=runtime` (the default) to limit compilation and keep the final image small. Without `CHIPS`, all 13 supported chips are built. These settings are used only with `compose.build.yaml`; the prebuilt image is already compiled. Use `docker system df -v` to distinguish images from build cache; `docker builder prune` empties the cache, not your models or UI data.
- **Build metadata:** for a local build, with a BuildKit driver that supports attestations, use `COMPOSE_FILE=compose.yaml:compose.build.yaml docker compose build --sbom=true --provenance=mode=max` to generate an SBOM and provenance attestation. Attestations require a compatible image store or builder, such as `docker-container` or the containerd image store.
- **Network:** the container uses the host's network, which needs Linux. A `ports:` entry does not go together with that; change `PORT` instead. For a network of its own, see [below](#network).
- **Card:** the container gets the one card that `RENDER_NODE` names, for example `/dev/dri/renderD128`. `/dev/dri` gives it all cards. If the start fails after you have changed a card, take the line out of `.env` and run the script again.
- **User:** the container runs as user 1000. Set `PUID` and `PGID` if yours differ, so that it can read the model.
- **Container name:** the base Compose file sets `container_name: pyroclast`. A second stack with the same name on the same Docker host will conflict; use a different name in your own override if you need multiple instances.
- **Notes:** what Pyroclast notes for its next start lies in the volume `notes`: how much RAM the driver copes with, and with experts on the SSD, which of them your chats use. `PYROCLAST_NOTES` also names the folder for `saved-chats`. `docker compose down -v` deletes it.
- **Other commands:** stop the server first (`docker compose down`), then for example:

  ```sh
  docker compose run --rm pyroclast probe
  M="--model /models/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf --draft /models/mtp --eyes off --ram 42"
  docker compose run --rm pyroclast check --at 3000 --n 12 $M
  docker compose run --rm pyroclast bench --pp 8000 --tg 256 $M
  ```
- **Health:** Docker asks `/health` every 30 seconds. While the model loads, for up to 30 minutes, a failure does not count. After that, three failures in a row make the container `unhealthy`. Docker only shows this; it does not restart the container for it.
- **Rights:** the container has no Linux capabilities and cannot get new rights. It can write to `/tmp`, which is in RAM, to its notes, and to `/data` for UI data. The model folder is read-only.
- **Tested** in version 0.6.5 on an RX 7900 XTX with Arch Linux as the host, with NemoChonk. The health check, pictures and the network of its own came later; they work for [a user](https://github.com/AlienTekOrigin/Pyroclast/issues/143) with 0.7.1. Reports are welcome.
- **Web UI:** the default Compose file includes `serve --ui` and persistent UI data in the `UI_DATA_DIR` host folder. Set `UI=off` for API-only mode; see [Web UI](#web-ui).

## Web UI

The default Compose file enables `serve --ui`, sets `PYROCLAST_DATA_ROOT=/data`, and bind-mounts the `UI_DATA_DIR` host folder at `/data`. UI settings, chats, logs, and download state persist in that host folder. When the UI is enabled, Pyroclast creates `/data/downloads` and uses it as the default download folder unless the user selects another folder or passes `--models`. Downloaded models therefore persist in `UI_DATA_DIR/downloads` on the host; engine notes remain in `notes`. Set `UI_DATA_DIR` to an existing folder writable by `PUID`/`PGID`; if it is unset, `/home/you/pyroclast/ui-data` is used. The image includes `curl` for downloads.

To store downloaded model files separately, set `PYROCLAST_DOWNLOADS` in the container and bind-mount that directory from the host. For example, add this to your existing Compose service configuration:

```yaml
services:
  pyroclast:
    environment:
      PYROCLAST_DOWNLOADS: /downloads
    volumes:
      - type: bind
        source: ${DOWNLOADS_DIR:?set DOWNLOADS_DIR to your downloads folder}
        target: /downloads
        bind: { create_host_path: false }
```

Set `DOWNLOADS_DIR` in `.env` to an existing host folder writable by `PUID`/`PGID`, for example:

```dotenv
DOWNLOADS_DIR=/home/you/pyroclast/downloads
```

Downloads then go to `/downloads` in the container and `/home/you/pyroclast/downloads` on the host. UI settings, chats, logs, and `downloads.json` remain in `UI_DATA_DIR` at `/data`. If you use an override, include it in `COMPOSE_FILE`. This optional setting is not enabled by default.

Set `UI=off` in `.env` for API-only mode. Set `UI=on` or leave it unset to enable the UI again. Bridge networking works with either setting; use `COMPOSE_FILE=compose.yaml:compose.bridge.yaml` and `BIND=0.0.0.0` as described below.

The page is served on the configured address and port, at `/`; the API remains under `/v1`. As with the API, the UI has no encryption. Set a long `API_KEY` before exposing it, and remember that `HOSTS` is not an access-control mechanism. `docker compose down -v` deletes the `notes` volume, but not the `UI_DATA_DIR` host folder.

## Troubleshooting

- **Bind mount fails because the host folder is missing:** create `UI_DATA_DIR` or `DOWNLOADS_DIR` first. Both UI and downloads mounts use `create_host_path: false`.
- **Permission denied writing `/data` or `/downloads`:** check the host folder ownership and `PUID`/`PGID`. Do not use the read-only `/models` mount for downloads.
- **`curl` cannot find the CA certificate bundle:** use a published image with `ca-certificates` installed or rebuild locally with `compose.build.yaml`; changing `.env` alone does not update an existing image.
- **The container name is already in use:** stop or rename the other container, or use a different `container_name` in your own override.

## Pictures

Pictures are off at first. To switch them on, put the model's picture reader (its `mmproj` file, see [MODELS.md](MODELS.md)) into your model folder and name it in `.env`, as the container sees it:

```sh
EYES=/models/mmproj-BF16.gguf
```

Then run `docker compose up -d` with the published image, or `COMPOSE_FILE=compose.yaml:compose.build.yaml docker compose up -d --build` for a local build. The picture reader needs up to its own size in RAM on top of `RAM`, so leave room for it in `MEM_LIMIT`. If it does not fit the model, the server starts without pictures and says why in `docker compose logs`. PNG, JPEG, WebP, GIF, BMP and TIFF can be read, HEIC cannot.

## Network

**Pyroclast has no encryption, and no password unless you set one.** Everyone who can reach its port can use the model. As it comes, only programs on your PC can. With `API_KEY=` and a long key in `.env`, programs have to send [that key](USAGE.md#a-key-for-page-and-api).

### Host networking (default)

The base `compose.yaml` uses `network_mode: host`. Leave `COMPOSE_FILE` and `PUBLISH` unset for local-only access. `BIND` defaults to `127.0.0.1`.

To allow another machine to reach Pyroclast, set:

```dotenv
BIND=0.0.0.0
PORT=8083
API_KEY=
```

Set a long random API key, and allow port `8083` through the host firewall. Another machine can then use `http://HOST_IP:8083/` for the UI and `http://HOST_IP:8083/v1` for the API. `PUBLISH` is not used with host networking.

For a local build with host networking, also use:

```sh
COMPOSE_FILE=compose.yaml:compose.build.yaml
```

### Bridge networking (optional)

To use Docker bridge networking, include `compose.bridge.yaml`:

```sh
COMPOSE_FILE=compose.yaml:compose.bridge.yaml
BIND=0.0.0.0
PUBLISH=0.0.0.0
```

For a local build with bridge networking, use:

```sh
COMPOSE_FILE=compose.yaml:compose.bridge.yaml:compose.build.yaml
BIND=0.0.0.0
PUBLISH=0.0.0.0
```

- **`BIND`** is the address Pyroclast listens on (`--bind`). In a network of its own it must be `0.0.0.0`, or nothing outside the container reaches it. **With the host's network, `BIND=0.0.0.0` opens Pyroclast to every device in your network.**
- **`PUBLISH`** is the address of your PC where Docker offers the port: `127.0.0.1` if you leave it out, so only your PC. `PUBLISH=0.0.0.0` opens it to every device that can reach your PC. Docker's ports [go past the firewall `ufw`](https://docs.docker.com/engine/network/packet-filtering-firewalls/#docker-and-ufw), so do not rely on that firewall here. With host networking, configure the host firewall instead.
- **Other containers** in the same Docker network reach it at `http://pyroclast:8083/v1`, whatever `PUBLISH` says. Pyroclast answers requests to a name only if it knows the name: set `HOSTS=pyroclast` (`--hosts`), several names separated by commas. Plain addresses and `localhost` always work. A web page that calls Pyroclast from the browser needs its own name in `HOSTS` too.
- **`HOSTS` is not a lock.** It only keeps out web pages and names you did not list. It does not decide which devices may connect.
- `PORT` must be a single number here.
- **This needs Docker Compose 2.18.0 or newer** (`docker compose version`). Older ones do not know `!reset` and say nothing: 2.17.3 leaves the container in the host's network, where `BIND=0.0.0.0` opens it to every device. Without `compose.bridge.yaml`, 2.17.3 also reads the settings.
