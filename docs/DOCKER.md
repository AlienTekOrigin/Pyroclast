# Pyroclast in Docker (Linux)

Runs the server without installing ROCm or Rust on the host. The host needs the `amdgpu` driver and Docker with Compose.

The image that runs is Ubuntu 24.04 with the HIP runtime, Pyroclast, and Python with Pillow for pictures, and `curl` for the page's downloads. Without Python and `curl` it was about 440 MB; they should add about 55 MB, and the GPU code for all 13 chips about 450 MB more than that for one. Building it needs AMD's `rocm/dev-ubuntu-24.04:10.2.0-full`, a download of about 9 GB and about 23 GB on disk. Docker keeps that image until you remove it.

## Start

1. Put the model in a folder, for example `~/models`. See [MODELS.md](MODELS.md).
2. Write the settings for your PC, here with a model that lies in `~/models`:

   ```sh
   tools/docker_env.sh ~/models NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf
   ```

   It fills in the card, the groups that may use it, your user, the chip, and how much RAM the model gets. It says so if the driver or a supported card is missing, if the card or the model may not be used by you, or if the model is a link out of its folder, which the container could not follow. Settings that `.env` already has stay as they are.
   Then look through `.env`, above all at `DRAFT` and `EYES`. Each setting is explained there. By hand it works too: `cp .env.example .env`, and change it.

3. Build and start:

   ```sh
   docker compose up -d --build
   curl http://127.0.0.1:8083/health
   ```

   Loading a big model can take minutes. `docker compose ps` shows `starting` until it is done, then `healthy`.

The server answers at `http://127.0.0.1:8083/v1`.

### Without building

From version 0.7.7 on there is a finished image for all supported cards. Name it in `.env`, and step 3 becomes:

```sh
echo 'IMAGE=ghcr.io/alientekorigin/pyroclast:latest' >> .env
docker compose pull
docker compose up -d --no-build
```

`latest` is the newest version; `:v0.7.7` stays at that one. GitHub builds the image from the version's tag, [in the open](../.github/workflows/release.yml).

## The page in the browser

`UI=on` in `.env` serves [the page](USAGE.md#page-in-the-browser) on the same address as the API: `http://127.0.0.1:8083`. Everyone who can reach that address can do all that the page can, so set `API_KEY` before you open it to others.

Its settings, its chats and the models it downloads lie in the volume `data`, in the container `/data`, and outlast a new container. By default, downloads go in `/data/downloads`; an explicitly chosen model folder or `--models` takes precedence and must be writable. `DATA=` with a folder of yours puts them there; it has to exist, and the user `PUID` has to be able to write to it. Your models in `MODELS` stay read-only.
Web UI login sessions are kept in `sessions-PORT.json` in that data root and survive container replacement when the volume persists. `docker compose down -v` deletes the volume with everything in it.

## Good to know

- **Memory:** set `RAM` and `MEM_LIMIT` to what your PC can spare. If the container reaches its limit it is stopped, and the rest of the PC stays usable. Keep `MEM_LIMIT` well above `RAM`, because parked chats and other buffers come on top of it, as in the example above.
- **Several agents or people at once:** `SLOTS=4` in `.env` lets Pyroclast write up to four answers at the same time ([more](USAGE.md#several-agents-at-once)). Without it, requests wait in line. All of them share the context, so give `CTX` room for that.
- **Full image:** if the small image lacks something your card or your use needs, set `TARGET=full` in `.env` and build again. That keeps the whole ROCm image, about 23 GB.
- **Build time:** without `CHIPS` the GPU code is built for all 13 supported chips, which takes longer. Docker keeps finished GPU code in its build cache, which makes the next builds faster. `docker builder prune` empties that cache.
- **Network:** the container uses the host's network, which needs Linux. A `ports:` entry does not go together with that; change `PORT` instead. For a network of its own, see [below](#network).
- **Card:** the container gets the one card that `RENDER_NODE` names, for example `/dev/dri/renderD128`. `/dev/dri` gives it all cards. If the start fails after you have changed a card, take the line out of `.env` and run the script again.
- **User:** the container runs as user 1000. Set `PUID` and `PGID` if yours differ, so that it can read the model.
- **Notes:** what Pyroclast notes for its next start lies in the volume `notes`: how much RAM the driver copes with, and with experts on the SSD, which of them your chats use. `docker compose down -v` deletes it.
- **Other commands:** stop the server first (`docker compose down`), then for example:

  ```sh
  docker compose run --rm pyroclast probe
  M="--model /models/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf --draft /models/mtp --eyes off --ram 42"
  docker compose run --rm pyroclast check --at 3000 --n 12 $M
  docker compose run --rm pyroclast bench --pp 8000 --tg 256 $M
  ```
- **Health:** Docker asks `/health` every 30 seconds. While the model loads, for up to 30 minutes, a failure does not count. After that, three failures in a row make the container `unhealthy`. Docker only shows this; it does not restart the container for it.
- **Logs:** application messages use `YYYY-MM-DDTHH:MM:SSZ LEVEL message`. Set `PYROCLAST_LOG_LEVEL=error`, `warn`, `info` (default), or `debug` to control verbosity. Docker log rotation does not rotate Pyroclast's `engine.log` and `server.log` files in the data volume.
- **Rights:** the container has no Linux capabilities, cannot get new rights, and can write only to `/tmp`, which is in RAM, to its notes, and to `/data` for the page. The model folder is read-only.
- **Tested** in version 0.6.5 on an RX 7900 XTX with Arch Linux as the host, with NemoChonk. The health check, pictures and the network of its own came later; they work for [a user](https://github.com/AlienTekOrigin/Pyroclast/issues/143) with 0.7.1. Reports are welcome.
- **Not tried yet:** the page and the finished image have not been run on a card in Docker. Please [tell us](https://github.com/AlienTekOrigin/Pyroclast/issues/143) whether they work for you.

## Pictures

Pictures are off at first. To switch them on, put the model's picture reader (its `mmproj` file, see [MODELS.md](MODELS.md)) into your model folder and name it in `.env`, as the container sees it:

```sh
EYES=/models/mmproj-BF16.gguf
```

Then run `docker compose up -d --build`. The picture reader needs up to its own size in RAM on top of `RAM`, so leave room for it in `MEM_LIMIT`. If it does not fit the model, the server starts without pictures and says why in `docker compose logs`. PNG, JPEG, WebP, GIF, BMP and TIFF can be read, HEIC cannot.

## Network

**Pyroclast has no encryption, and no password unless you set one.** Everyone who can reach its port can use the model. As it comes, only programs on your PC can. With `API_KEY=` and a long key in `.env`, programs have to send [that key](USAGE.md#a-key-for-page-and-api).

With the default host networking, another machine can reach the API at `http://HOST_IP:8083/v1` when `BIND=0.0.0.0`, `PORT=8083`, and the host firewall allows that port. With `UI=on`, the UI is also available at `http://HOST_IP:8083/`. `PUBLISH` is not used with host networking; configure the host firewall instead. Set a long `API_KEY` before exposing either address.

To give the container a network of its own, for example so that other containers can reach it, add this to `.env` and run `docker compose up -d` again:

```sh
COMPOSE_FILE=compose.yaml:compose.bridge.yaml
BIND=0.0.0.0
```

- **`BIND`** is the address Pyroclast listens on (`--bind`). In a network of its own it must be `0.0.0.0`, or nothing outside the container reaches it. **With the host's network, `BIND=0.0.0.0` opens Pyroclast to every device in your network.**
- **`PUBLISH`** is the address of your PC where Docker offers the port: `127.0.0.1` if you leave it out, so only your PC. `PUBLISH=0.0.0.0` opens it to every device that can reach your PC. Docker's ports [go past the firewall `ufw`](https://docs.docker.com/engine/network/packet-filtering-firewalls/#docker-and-ufw), so do not rely on that firewall here.
- **Other containers** in the same Docker network reach it at `http://pyroclast:8083/v1`, whatever `PUBLISH` says. Pyroclast answers requests to a name only if it knows the name: set `HOSTS=pyroclast` (`--hosts`), several names separated by commas. Plain addresses and `localhost` always work. A web page that calls Pyroclast from the browser needs its own name in `HOSTS` too.
- **`HOSTS` is not a lock.** It only keeps out web pages and names you did not list. It does not decide which devices may connect.
- `PORT` must be a single number here.
- **This needs Docker Compose 2.18.0 or newer** (`docker compose version`). Older ones do not know `!reset` and say nothing: 2.17.3 leaves the container in the host's network, where `BIND=0.0.0.0` opens it to every device. Without `compose.bridge.yaml`, 2.17.3 also reads the settings.
