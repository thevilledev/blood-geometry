#!/bin/sh
# Installs the Blood toolchain this repository is pinned to (see workspace.blood) into
# ~/.blood, using Blood's own installer at the matching tag. The installer checks the
# download against the release's SHA-256 list before unpacking anything.
set -eu

version=$(sed -n 's/.*toolchain: *"\([0-9.]*\)".*/\1/p' "$(dirname "$0")/../workspace.blood")
[ -n "$version" ] || { echo "install-blood: no toolchain version in workspace.blood" >&2; exit 1; }

if [ -x "$HOME/.blood/toolchains/v$version/blood" ]; then
    echo "Blood $version is already installed"
else
    script=$(mktemp)
    trap 'rm -f "$script"' EXIT
    curl --proto '=https' --tlsv1.2 -fsSL --retry 3 \
        "https://raw.githubusercontent.com/anomalyco/blood/v$version/tools/install/install.sh" -o "$script"
    sh "$script" --version "$version"
fi

echo "Add it to your PATH:  export PATH=\"\$HOME/.blood/bin:\$PATH\""
echo "Then fetch the locked dependencies once:  make deps"
