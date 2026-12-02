#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DIST_DIR="$ROOT_DIR/desktop/dist"
APP_NAME="Underkeel"
APP_BUNDLE="$DIST_DIR/${APP_NAME}.app"
VERSION="0.2.0"
DMG_PATH="$DIST_DIR/Underkeel-${VERSION}-arm64.dmg"

echo "==> [1/5] Building Underkeel Metal runtime binary (release)..."
cd "$ROOT_DIR"
cargo build --release --bin underkeel

echo "==> [2/5] Preparing ${APP_NAME}.app bundle..."
rm -rf "$APP_BUNDLE" "$DMG_PATH"
mkdir -p "$APP_BUNDLE/Contents/MacOS" "$APP_BUNDLE/Contents/Resources"

echo "==> [3/5] Compiling native Swift desktop shell (AppKit + WKWebView)..."
swiftc -O \
  -target arm64-apple-macos13.0 \
  -framework AppKit \
  -framework WebKit \
  -framework UniformTypeIdentifiers \
  "$ROOT_DIR/desktop/UnderkeelApp.swift" \
  -o "$APP_BUNDLE/Contents/MacOS/${APP_NAME}"

cp "$ROOT_DIR/target/release/underkeel" "$APP_BUNDLE/Contents/Resources/underkeel"
chmod +x "$APP_BUNDLE/Contents/Resources/underkeel"

echo "==> [4/5] Generating macOS AppIcon.icns & Info.plist..."
ICONSET_DIR="$DIST_DIR/AppIcon.iconset"
rm -rf "$ICONSET_DIR"
mkdir -p "$ICONSET_DIR"

python3 - "$ICONSET_DIR" <<'PY'
import math, os, struct, sys, zlib

out_dir = sys.argv[1]

def write_png(path, w, h, rgba):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    raw = bytearray()
    row_bytes = w * 4
    for y in range(h):
        raw.append(0)
        raw.extend(rgba[y*row_bytes:(y+1)*row_bytes])
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)

def render_icon(size):
    buf = bytearray(size * size * 4)
    cx = cy = (size - 1) * 0.5
    rad = size * 0.44
    for y in range(size):
        ny = (y - cy) / rad
        for x in range(size):
            nx = (x - cx) / rad
            # Superellipse squircle mask
            d_sq = (abs(nx) ** 4.2 + abs(ny) ** 4.2) ** (1.0 / 4.2)
            idx = (y * size + x) * 4
            if d_sq > 1.02:
                continue
            aa = max(0.0, min(1.0, (1.02 - d_sq) * size * 0.14))
            # Deep obsidian-navy radial background
            t = max(0.0, min(1.0, 0.5 * (nx + ny) + 0.5))
            r = 12 + 14 * (1 - t)
            g = 18 + 22 * (1 - t)
            b = 32 + 38 * (1 - t)
            # Subtle inner rim
            if d_sq > 0.94:
                rim = (d_sq - 0.94) / 0.08
                r += 40 * rim; g += 90 * rim; b += 140 * rim
            # Layered geometric "Keel" chevron emblem (3 crisp cyan-indigo bands)
            for k, (oy, c_rgb) in enumerate([
                (-0.22, (56.0, 189.0, 248.0)),
                ( 0.04, (99.0, 140.0, 248.0)),
                ( 0.30, (129.0, 102.0, 241.0)),
            ]):
                # V-shaped keel hull line: y = oy + 0.42 * (1 - |x|/0.62)
                if abs(nx) <= 0.62:
                    vy = oy + 0.28 * (0.62 - abs(nx))
                    dist = abs(ny - vy)
                    if dist < 0.095:
                        blend = max(0.0, min(1.0, (0.095 - dist) * 28.0))
                        r = r * (1 - blend) + c_rgb[0] * blend
                        g = g * (1 - blend) + c_rgb[1] * blend
                        b = b * (1 - blend) + c_rgb[2] * blend
            buf[idx] = int(max(0, min(255, r)))
            buf[idx + 1] = int(max(0, min(255, g)))
            buf[idx + 2] = int(max(0, min(255, b)))
            buf[idx + 3] = int(max(0, min(255, aa * 255)))
    return buf

for s in [16, 32, 64, 128, 256, 512]:
    px = render_icon(s)
    write_png(os.path.join(out_dir, f"icon_{s}x{s}.png"), s, s, px)
    if s >= 32:
        half = s // 2
        write_png(os.path.join(out_dir, f"icon_{half}x{half}@2x.png"), s, s, px)
PY

iconutil -c icns "$ICONSET_DIR" -o "$APP_BUNDLE/Contents/Resources/AppIcon.icns"
rm -rf "$ICONSET_DIR"

cat > "$APP_BUNDLE/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key><string>en</string>
  <key>CFBundleDisplayName</key><string>Underkeel Studio</string>
  <key>CFBundleExecutable</key><string>${APP_NAME}</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundleIdentifier</key><string>dev.underkeel.studio</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>CFBundleName</key><string>Underkeel Studio</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>${VERSION}</string>
  <key>CFBundleVersion</key><string>${VERSION}</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSAppTransportSecurity</key>
  <dict>
    <key>NSAllowsLocalNetworking</key><true/>
  </dict>
  <key>CFBundleDocumentTypes</key>
  <array>
    <dict>
      <key>CFBundleTypeName</key><string>GGUF Language Model</string>
      <key>CFBundleTypeExtensions</key><array><string>gguf</string></array>
      <key>CFBundleTypeRole</key><string>Viewer</string>
    </dict>
  </array>
</dict>
</plist>
PLIST

codesign --force --deep --sign - "$APP_BUNDLE" >/dev/null 2>&1 || true

echo "==> [5/5] Packaging macOS installer DMG..."
STAGE_DIR="$DIST_DIR/dmg_stage"
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"
cp -R "$APP_BUNDLE" "$STAGE_DIR/"
ln -s /Applications "$STAGE_DIR/Applications"
hdiutil create -volname "Underkeel Studio" -srcfolder "$STAGE_DIR" -ov -format UDZO "$DMG_PATH" >/dev/null
rm -rf "$STAGE_DIR"

APP_SIZE="$(du -sh "$APP_BUNDLE" | awk '{print $1}')"
DMG_SIZE="$(du -sh "$DMG_PATH" | awk '{print $1}')"
echo ""
echo "Built Underkeel Studio Desktop Release:"
echo "  App bundle: $APP_BUNDLE ($APP_SIZE)"
echo "  Installer:  $DMG_PATH ($DMG_SIZE)"
