#!/usr/bin/env bash
# Install Ubuntu's SoX runtime into the local venv only. No sudo required.
set -euo pipefail
: "${VIRTUAL_ENV:?Activate gap-env before preparing SoX}"
mkdir -p "$VIRTUAL_ENV/sox"
cd "$VIRTUAL_ENV/sox"
lib="usr/lib/$(uname -m)-linux-gnu"
if [[ ! -e $lib/libsox.so ]]; then
    for pkg in libgsm1 libsox3 libsox-fmt-base sox; do
        meta=$(apt-cache show "$pkg")
        file=$(awk '/^Filename:/ {print $2;exit}' <<<"$meta")
        sum=$(awk '/^SHA256:/ {print $2;exit}' <<<"$meta")
        test -n "$file" && test -n "$sum" || exit 1
        curl -fsSL --retry 2 "${UBUNTU_MIRROR:-https://mirrors.aliyun.com/ubuntu}/$file" -o "$pkg.deb"
        echo "$sum  $pkg.deb" | sha256sum -c -
        dpkg-deb -x "$pkg.deb" .
    done
    ln -s libsox.so.3 "$lib/libsox.so"
fi
LD_LIBRARY_PATH="$PWD/$lib:${LD_LIBRARY_PATH:-}" ./usr/bin/sox --version
