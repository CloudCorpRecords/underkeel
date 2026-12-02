# Releasing

Maintainer notes for publishing Underkeel to npm.

```bash
# 1. Build & copy the release Apple Silicon binary
cargo build --release
cp target/release/underkeel npm/darwin-arm64/bin/underkeel
chmod +x npm/darwin-arm64/bin/underkeel

# 2. Publish platform binary package first, then the main CLI/SDK package
(cd npm/darwin-arm64 && npm publish --access public)
(cd npm/underkeel && npm publish)
```
