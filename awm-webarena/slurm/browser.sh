#!/bin/bash
# Install Chromium. If the node lacks system libraries, put them next to it (no administrator rights).
set -euo pipefail
try() {
    python -c "
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    page = p.chromium.launch().new_page()
    page.set_content('<h1>ok</h1>')
    page.screenshot()"
}
playwright install chromium ||   # second address, in case the old one is closed
    PLAYWRIGHT_DOWNLOAD_HOST=https://cdn.playwright.dev/dbazure/download/playwright playwright install chromium
if ! try 2>/dev/null; then
    echo "Adding the missing libraries..."
    CHROME=$(python -c "
from playwright.sync_api import sync_playwright
with sync_playwright() as p: print(p.chromium.executable_path)")
    LIBS=$TOOLS_DIR/browser-libs
    if [ ! -f "$LIBS/done" ]; then
        curl -fsSL https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.10.0-1.tar.bz2 |
            python -c "import sys, tarfile; [t.extract(m, sys.argv[1]) for t in [tarfile.open(fileobj=sys.stdin.buffer, mode='r|bz2')] for m in t if m.name == 'bin/micromamba']" "$TOOLS_DIR"
        MAMBA_ROOT_PREFIX=$TOOLS_DIR/mamba "$TOOLS_DIR/bin/micromamba" create -y -q -p "$LIBS" --override-channels -c conda-forge \
            nss nspr atk-1.0 at-spi2-atk at-spi2-core libcups libdrm libgbm libxkbcommon dbus expat glib pango cairo alsa-lib \
            xorg-libx11 xorg-libxcomposite xorg-libxdamage xorg-libxext xorg-libxfixes xorg-libxrandr libxcb \
            fontconfig fonts-conda-forge
        touch "$LIBS/done"
    fi
    [ -f "$CHROME.bin" ] || mv "$CHROME" "$CHROME.bin"
    cat > "$CHROME" <<WRAP
#!/bin/bash
export LD_LIBRARY_PATH="$LIBS/lib" FONTCONFIG_PATH="$LIBS/etc/fonts"
exec "$CHROME.bin" "\$@"
WRAP
    chmod +x "$CHROME"
    try || { echo "Libraries still missing:"; LD_LIBRARY_PATH=$LIBS/lib ldd "$CHROME.bin" | grep "not found"; exit 1; } >&2
fi
echo "The browser starts correctly."
