#!/bin/sh
# Installs Pyroclast for this user, or brings it up to date:
#
#   curl -fsSL https://raw.githubusercontent.com/AlienTekOrigin/Pyroclast/main/install.sh | sh
#
# It loads the ready-made program from the newest release on GitHub, compares its checksum, puts it into ~/.local/share/pyroclast and a link
# into ~/.local/bin. No root and no Rust are needed, only the amdgpu driver; AMD's HIP runtime comes along if there is none. Models, chats
# and settings in that folder stay. To remove Pyroclast, delete the folder and the link.
#
# PYROCLAST_HOME, PYROCLAST_BIN: other folders. PYROCLAST_VERSION: a certain version, such as v0.7.7. PYROCLAST_FEED: another address with the
# files of a release. PYROCLAST_RUNTIME=1 or 0: always or never the HIP runtime. PYROCLAST_START=0: does not open the page.
set -eu

main() {
    home=${PYROCLAST_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/pyroclast}
    bin=${PYROCLAST_BIN:-$HOME/.local/bin}
    releases=https://github.com/AlienTekOrigin/Pyroclast/releases
    if [ -n "${PYROCLAST_FEED:-}" ]; then feed=${PYROCLAST_FEED%/}
    elif [ -n "${PYROCLAST_VERSION:-}" ]; then feed=$releases/download/$PYROCLAST_VERSION
    else feed=$releases/latest/download; fi

    [ "$(uname -s) $(uname -m)" = "Linux x86_64" ] || stop "Pyroclast runs on 64-bit Linux and Windows with an AMD or Intel processor."
    grep -qw avx2 /proc/cpuinfo || stop "This processor has no AVX2, which Pyroclast needs."
    for tool in curl tar sha256sum; do command -v "$tool" >/dev/null || stop "The program $tool is missing."; done

    work=$(mktemp -d)
    trap 'rm -rf "$work"' EXIT
    load SHA256SUMS.txt
    echo "Loading Pyroclast (about 320 MB) ..."
    part pyroclast-linux-x64.tar.gz "$work/new"
    if wanted; then
        echo "Loading AMD's HIP runtime, because this PC has none ..."
        part hip-runtime-linux-x64.tar.gz "$work/rocm"
    fi

    mkdir -p "$home" "$bin"
    # a program that runs cannot be written over, but it can be replaced
    for f in "$work"/new/*; do mv -f "$f" "$home/"; done
    if [ -d "$work/rocm" ]; then rm -rf "$home/rocm"; mv "$work/rocm" "$home/rocm"; fi
    ln -sf "$home/pyroclast" "$bin/pyroclast"
    echo "$("$home/pyroclast" --version) is installed in $home"

    if [ ! -w /dev/kfd ]; then echo "You may not use the graphics card yet: /dev/kfd. Usually this helps, after logging in again: sudo usermod -aG render,video \$USER"; fi
    python3 -c "import PIL" 2>/dev/null || echo "To show pictures to a model, Python needs Pillow: python3-pil on Ubuntu and Debian, python3-pillow on Fedora, python-pillow on Arch."
    case ":$PATH:" in *":$bin:"*) start=pyroclast ;; *) start=$bin/pyroclast; echo "$bin is not in your PATH, so write the whole name:" ;; esac
    echo "Start it with: $start"
    if [ "${PYROCLAST_START:-1}" != 0 ] && [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && [ -t 1 ]; then exec "$home/pyroclast" ui </dev/null; fi
}

stop() { echo "$1" >&2; exit 1; }
load() { curl -fSL --proto '=https,file' --proto-redir '=https' --retry 3 -o "$work/$1" "$feed/$1" || stop "$1 could not be loaded. Nothing was installed."; }
# Loads an archive, compares it with its checksum and unpacks it into a folder.
part() {
    load "$1"
    sum=$(awk -v f="$1" '$2 == f || $2 == "*" f { print $1 }' "$work/SHA256SUMS.txt")
    [ -n "$sum" ] || stop "The list of checksums does not name $1. Nothing was installed."
    echo "$sum  $work/$1" | sha256sum -c - >/dev/null 2>&1 || stop "The download $1 is damaged: its checksum is wrong. Nothing was installed."
    mkdir "$2"
    tar -C "$2" -xzf "$work/$1"
}
# Whether the HIP runtime has to come along. One that came along before is brought up to date.
wanted() {
    case ${PYROCLAST_RUNTIME:-} in 1) return 0 ;; 0) return 1 ;; esac
    [ ! -d "$home/rocm" ] || return 0
    [ -z "${PYROCLAST_ROCM:-}${PYROCLAST_HIP:-}" ] || return 1
    for lib in /opt/rocm/lib/libamdhip64.so.7 /opt/rocm/core-*/lib/libamdhip64.so.7 /usr/lib/libamdhip64.so.7 /usr/lib64/libamdhip64.so.7 /usr/lib/x86_64-linux-gnu/libamdhip64.so.7; do
        [ ! -e "$lib" ] || return 1
    done
    return 0
}

main
