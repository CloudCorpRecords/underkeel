#!/bin/sh
# Underkeel one-line installer (macOS / Linux)
#
#   curl -fsSL https://raw.githubusercontent.com/CloudCorpRecords/underkeel/main/install.sh | sh
#
# Downloads the pinned release binary for your OS/arch from GitHub Releases,
# verifies it against the release SHA256SUMS file, and installs it as
# `underkeel`. Fails closed: any missing asset, missing checksum entry, or
# checksum mismatch aborts the install and nothing is written to the
# install directory.
#
# Overrides:
#   UNDERKEEL_VERSION=0.3.0        release tag to install (default: 0.3.0)
#   UNDERKEEL_INSTALL_DIR=~/.local/bin   install location

set -eu

REPO="CloudCorpRecords/underkeel"
VERSION="${UNDERKEEL_VERSION:-0.3.0}"
INSTALL_DIR="${UNDERKEEL_INSTALL_DIR:-$HOME/.local/bin}"
BASE="https://github.com/${REPO}/releases/download/v${VERSION}"

fail() {
  echo "install.sh: error: $*" >&2
  exit 1
}

# --- detect OS / arch -------------------------------------------------------

OS="$(uname -s)"
ARCH="$(uname -m)"

case "$OS" in
  Darwin)
    case "$ARCH" in
      arm64) ASSET="underkeel-${VERSION}-macos-arm64" ;;
      *) fail "v${VERSION} ships a macOS arm64 binary only (your arch: ${ARCH}). Build from source instead: https://github.com/${REPO}#developers-build-from-source" ;;
    esac
    ;;
  Linux)
    case "$ARCH" in
      x86_64|amd64) ASSET="underkeel-${VERSION}-linux-x64" ;;
      *) fail "v${VERSION} ships a Linux x64 binary only (your arch: ${ARCH}). Build from source instead: https://github.com/${REPO}#developers-build-from-source" ;;
    esac
    ;;
  *)
    fail "unsupported OS '${OS}'. On Windows use install.ps1: https://github.com/${REPO}#install"
    ;;
esac

# --- pick a downloader and a sha256 tool ------------------------------------

if command -v curl >/dev/null 2>&1; then
  download() { curl -fsSL -o "$2" "$1"; }
elif command -v wget >/dev/null 2>&1; then
  download() { wget -q -O "$2" "$1"; }
else
  fail "neither curl nor wget found; install one and re-run."
fi

if command -v sha256sum >/dev/null 2>&1; then
  sha256_of() { sha256sum "$1" | awk '{print $1}'; }
elif command -v shasum >/dev/null 2>&1; then
  sha256_of() { shasum -a 256 "$1" | awk '{print $1}'; }
else
  fail "no sha256 tool found (need sha256sum or shasum); refusing to install unverified."
fi

# --- download binary + checksums into a temp dir ----------------------------

TMPDIR_WORK="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_WORK"' EXIT INT TERM

echo "Downloading ${ASSET} (v${VERSION})..."
download "${BASE}/${ASSET}" "${TMPDIR_WORK}/${ASSET}" \
  || fail "download failed: ${BASE}/${ASSET}"

echo "Downloading SHA256SUMS..."
download "${BASE}/SHA256SUMS" "${TMPDIR_WORK}/SHA256SUMS" \
  || fail "download failed: ${BASE}/SHA256SUMS (cannot verify; aborting)"

# --- verify checksum (fail closed) ------------------------------------------

EXPECTED="$(awk -v a="$ASSET" '$2 == a {print $1}' "${TMPDIR_WORK}/SHA256SUMS")"
[ -n "$EXPECTED" ] || fail "no checksum entry for ${ASSET} in SHA256SUMS; refusing to install unverified."

ACTUAL="$(sha256_of "${TMPDIR_WORK}/${ASSET}")"
if [ "$ACTUAL" != "$EXPECTED" ]; then
  fail "checksum mismatch for ${ASSET}: expected ${EXPECTED}, got ${ACTUAL}. Aborting; nothing installed."
fi
echo "Checksum verified: ${ASSET} sha256 ${ACTUAL}"

# --- install -----------------------------------------------------------------

mkdir -p "$INSTALL_DIR"
install -m 0755 "${TMPDIR_WORK}/${ASSET}" "${INSTALL_DIR}/underkeel" \
  || fail "could not write to ${INSTALL_DIR} (set UNDERKEEL_INSTALL_DIR to a writable directory)"

echo "Installed: ${INSTALL_DIR}/underkeel"

case ":$PATH:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo "Note: ${INSTALL_DIR} is not on your PATH. Add it with:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac

echo "Verify the install with:"
echo "  underkeel list"
echo "Then pull a model and run it:"
echo "  underkeel pull phi4:mini"
echo "  underkeel run phi4:mini \"The capital of France is\""
