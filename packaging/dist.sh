#!/usr/bin/env bash
# Build release packages for the current platform into dist/.
#
#   packaging/dist.sh linux     .tar.gz, .deb, .rpm   (needs cargo-deb, cargo-generate-rpm)
#   packaging/dist.sh macos     .dmg with Lumberjack.app (Intel + Apple Silicon), .tar.gz
#   packaging/dist.sh windows   .zip, .msi            (needs the WiX v5 `wix` tool; run from Git Bash)
#
# Run from anywhere; paths are resolved from the repository root. Written for
# bash 3.2 (macOS's /bin/bash), so no associative arrays or ${x,,}.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PLATFORM="${1:?usage: packaging/dist.sh linux|macos|windows}"
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)"
DIST="$ROOT/dist"
mkdir -p "$DIST"
echo "Lumberjack $VERSION for $PLATFORM"

# Files every archive carries next to the programs.
copy_docs() {
    cp README.md "$1/README.md"
    cp LICENSE "$1/LICENSE"
}

case "$PLATFORM" in
linux)
    ARCH="$(uname -m)"
    cargo build --release --locked --workspace
    NAME="lumberjack-$VERSION-linux-$ARCH"
    STAGE="$(mktemp -d)/$NAME"
    mkdir -p "$STAGE/share"
    cp target/release/lumberjack target/release/lumberjack-cli "$STAGE/"
    cp packaging/linux/io.github.basantakhakurel.Lumberjack.desktop "$STAGE/share/"
    cp packaging/icons/png/256.png "$STAGE/share/io.github.basantakhakurel.Lumberjack.png"
    copy_docs "$STAGE"
    tar -C "$(dirname "$STAGE")" -czf "$DIST/$NAME.tar.gz" "$NAME"
    cargo deb -p lumberjack --no-build --output "$DIST/"
    cargo generate-rpm -p crates/lumberjack-gui --output "$DIST/"
    ;;

macos)
    export MACOSX_DEPLOYMENT_TARGET=11.0
    TARGETS="aarch64-apple-darwin x86_64-apple-darwin"
    for t in $TARGETS; do
        rustup target add "$t"
        cargo build --release --locked --workspace --target "$t"
    done
    UNI="target/universal-apple-darwin/release"
    mkdir -p "$UNI"
    for bin in lumberjack lumberjack-cli; do
        lipo -create -output "$UNI/$bin" \
            "target/aarch64-apple-darwin/release/$bin" "target/x86_64-apple-darwin/release/$bin"
    done

    STAGE="$(mktemp -d)"
    APP="$STAGE/Lumberjack.app"
    mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
    cp "$UNI/lumberjack" "$UNI/lumberjack-cli" "$APP/Contents/MacOS/"
    cp packaging/icons/lumberjack.icns "$APP/Contents/Resources/"
    sed "s/@VERSION@/$VERSION/g" packaging/macos/Info.plist > "$APP/Contents/Info.plist"
    printf 'APPL????' > "$APP/Contents/PkgInfo"
    # Ad-hoc signature: required for Apple Silicon. Not a Developer ID, so
    # Gatekeeper still asks on first launch (see README).
    codesign --force --deep --sign - "$APP"

    ln -s /Applications "$STAGE/Applications"
    copy_docs "$STAGE"
    hdiutil create -volname "Lumberjack $VERSION" -srcfolder "$STAGE" -ov -format UDZO \
        "$DIST/Lumberjack-$VERSION-macos-universal.dmg"

    NAME="lumberjack-$VERSION-macos-universal"
    ARCHIVE="$(mktemp -d)/$NAME"
    mkdir -p "$ARCHIVE"
    cp -R "$APP" "$ARCHIVE/"
    cp "$UNI/lumberjack-cli" "$ARCHIVE/"
    copy_docs "$ARCHIVE"
    tar -C "$(dirname "$ARCHIVE")" -czf "$DIST/$NAME.tar.gz" "$NAME"
    ;;

windows)
    cargo build --release --locked --workspace
    NAME="lumberjack-$VERSION-windows-x64"
    STAGE="$(mktemp -d)/$NAME"
    mkdir -p "$STAGE"
    cp target/release/lumberjack.exe target/release/lumberjack-cli.exe "$STAGE/"
    copy_docs "$STAGE"
    (cd "$(dirname "$STAGE")" && 7z a -tzip "$DIST/$NAME.zip" "$NAME" > /dev/null)
    wix build packaging/windows/lumberjack.wxs -arch x64 \
        -d "Version=$VERSION" -d "BinDir=target\\release" -d "Root=." \
        -o "$DIST/Lumberjack-$VERSION-windows-x64.msi"
    ;;

*)
    echo "unknown platform: $PLATFORM" >&2
    exit 2
    ;;
esac

echo "Packages in $DIST:"
ls -l "$DIST"
