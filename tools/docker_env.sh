#!/bin/sh
# Writes .env for docs/DOCKER.md with what this PC can tell by itself: the card and the groups that may use it, the user, the chip,
# and how much RAM there is. What an .env that is there already says stays as it is.
#   tools/docker_env.sh [MODELS [MODEL]]     the folder with models, and the model's file or folder in it
set -eu
[ $# = 0 ] || [ -d "$1" ] || { echo "$1: there is no such folder" >&2; exit 1; }
[ $# -lt 2 ] || [ -e "$1/$2" ] || { echo "$1/$2 is not there" >&2; exit 1; }
models=; [ $# = 0 ] || models=$(cd "$1" && pwd)
model=${2:-}
cd "$(dirname "$0")/.."
sys=${SYS_ROOT:-} # another / for tests
bad=0
problem() { echo "PROBLEM: $*" >&2; bad=1; }
old=$( [ -f .env ] && cat .env || true )
said() { printf '%s\n' "$old" | sed -n "s/^$1=//p" | tail -n 1; }

# the user: the container runs as whoever starts this script, unless .env says something else
me=$(id -u); as=$(said PUID)
[ "$me" != 0 ] || [ -z "${SUDO_UID:-}" ] || problem "start this without sudo: the container is to run as you, not as root"
if [ -n "$models" ] && [ "${as:-$me}" = "$me" ]; then
    [ -r "$models" ] && [ -x "$models" ] || problem "$models: your user may not read this folder"
fi
# the model: the container sees only what lies in the folder, so a link out of it leads nowhere
if [ -n "$model" ]; then
    in=$(readlink -f "$models")
    for f in "$models/$model" "$models/$model"/*.gguf; do
        [ -e "$f" ] || continue
        case "$(readlink -f "$f")" in "$in"/*) ;; *) problem "${f#"$models"/} is a link to $(readlink -f "$f"). The container sees only what lies in $models" ;; esac
        [ "${as:-$me}" != "$me" ] || [ -r "$f" ] || problem "${f#"$models"/}: your user may not read it"
    done
fi

# the card
kfd=$sys/dev/kfd; render=
for d in "$sys"/dev/dri/renderD*; do if [ -e "$d" ]; then render=$d; break; fi; done
[ -e "$kfd" ] || problem "/dev/kfd is missing. Is the amdgpu driver loaded? Pyroclast cannot calculate on the card without it"
[ -n "$render" ] || problem "there is no /dev/dri/renderD*: the system has no driver for a graphics card"
# the chip with the most memory: the graphics inside a processor have little of their own
chip=; most=-1; minor=
for n in "$sys"/sys/class/kfd/kfd/topology/nodes/*; do
    v=$(awk '$1 == "gfx_target_version" { print $2 }' "$n/properties" 2>/dev/null || true)
    [ "${v:-0}" -gt 0 ] || continue
    size=$(cat "$n"/mem_banks/*/properties 2>/dev/null | awk '$1 == "size_in_bytes" { s += $2 } END { printf "%d", s / 1048576 }')
    if [ "$size" -gt "$most" ]; then most=$size; chip=$(printf 'gfx%d%x%x' $((v / 10000)) $((v / 100 % 100)) $((v % 100))); minor=$(awk '$1 == "drm_render_minor" { print $2 }' "$n/properties"); fi
done
case "$chip" in
    gfx103[012]|gfx110[0123]|gfx115[0123]|gfx120[01]) ;; # as in build.rs
    "") [ $bad = 1 ] || problem "ROCm's driver knows no card here" ;;
    *) problem "the card is a $chip. Pyroclast needs RDNA 2 (8 GB or more), 3 or 4" ;;
esac
# its own file, so that the container gets no other card. If the driver does not name it: all there are
node=/dev/dri
if [ "${minor:-0}" -gt 0 ] && [ -e "$sys/dev/dri/renderD$minor" ]; then node=/dev/dri/renderD$minor; render=$sys$node; fi
for d in "$kfd" "$render"; do
    [ -e "$d" ] || continue
    case "$(stat -c %A "$d")" in ????rw*|???????rw*) ;; *) problem "${d#"$sys"}: its group may not read and write it, so the container may not either. A rule for udev is missing, such as KERNEL==\"${d##*/}\", GROUP=\"render\", MODE=\"0660\"" ;; esac
done
[ $bad = 0 ] || { echo ".env was not written" >&2; exit 1; }

# The groups of the two kinds of devices. They mostly have the same one, render, and then the other place is for video
a=$(stat -c %g "$kfd"); b=$(stat -c %g "$render")
[ "$a" != "$b" ] || b=$(getent group video | cut -d: -f3)

# nine tenths of the RAM for the container, and 12 GiB less for the model, as in .env.example
total=$(awk '$1 == "MemTotal:" { printf "%d", $2 / 1048576 }' "$sys/proc/meminfo")
limit=$((total * 9 / 10)); ram=$((limit - 12))
[ "$ram" -ge 8 ] || { ram=8; echo "Note: $total GiB of RAM are little. Look at RAM and MEM_LIMIT in .env" >&2; }

new=.env.new; trap 'rm -f "$new" "$new.2"' EXIT
if [ -f .env ]; then cp .env "$new"; else cp .env.example "$new"; fi
# put NAME VALUE: not if .env has said something else
put() {
    [ -n "$2" ] || return 0
    was=$(said "$1")
    if [ -n "$was" ]; then echo "  $1=$was (as before)"; return 0; fi
    case "$2" in *\'*) echo "$1: a ' in the name does not work here" >&2; exit 1 ;; *[!A-Za-z0-9_./:+-]*) set -- "$1" "'$2'" ;; esac
    VALUE=$2 awk -v n="$1" 'index($0, n "=") == 1 { if (!done) print n "=" ENVIRON["VALUE"]; done = 1; next } { print } END { if (!done) print n "=" ENVIRON["VALUE"] }' "$new" > "$new.2"
    mv "$new.2" "$new"; echo "  $1=$2"
}
put VIDEO_GID "${b:-$a}"; put RENDER_GID "$a"
put PUID "$(id -u)"; put PGID "$(id -g)"
put RENDER_NODE "$node"; put CHIPS "$chip"; put RAM "$ram"; put MEM_LIMIT "${limit}g"
put MODELS "$models"; put MODEL "$model"; put UI_DATA_DIR '/home/you/pyroclast/ui-data'
mv "$new" .env
echo "Written to .env. Now set what is missing there, such as MODELS, MODEL, DRAFT and EYES, and start with: docker compose up -d --build"
