#!/bin/bash
#SBATCH --job-name=awm-cms
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=V100-32GB
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --dependency=singleton

# WebArena CMS (the shop's administration, called shopping_admin in WebArena's code): runs the site, the models and the agent on one GPU. This file needs no other script.
# Submit it from the project folder; the options go to run.py:
#   sbatch slurm/cms.sbatch --memory none      without AWM
#   sbatch slurm/cms.sbatch --memory lm        with AWM
#   sbatch slurm/cms.sbatch --rescore          only score the saved answers again, without running the agent
# The models and the other settings of the experiment are in config.yml. The scorer runs at the end of the job.
# The first job also installs what is missing (up to 40 GB in all). Jobs of this site run one after the other.
# reddit.sbatch, cms.sbatch and shopping.sbatch share parts 1, 2 and 4: change them in the three files.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

######## 1. Settings
module purge
module load python/3.11.13 apptainer/1.4.1
ENV_DIR=${ENV_DIR:-$HOME/envs/awm}
TOOLS_DIR=${TOOLS_DIR:-$HOME/awm-tools}
LLAMA_SERVER=${LLAMA_SERVER:-$TOOLS_DIR/llama/bin/llama-server}

SITE=shopping_admin
IMAGE=docker://am1n3e/webarena-verified-shopping_admin:1.0.0   # 1.2 GB to download
SITE_IMAGE=$TOOLS_DIR/shopping_admin.sif
PORT=7780
export WA_SHOPPING_ADMIN=http://localhost:$PORT/admin
SITE_DIR=/tmp/$USER-$SITE-$SLURM_JOB_ID   # this job's own copy of the site, on the node's disk
NAME=awm-$SITE LIVE=$SITE_DIR/live RUN=$SITE_DIR/live/run/awm
MODEL_PORT=$((20000 + SLURM_JOB_ID % 10000 * 4))   # depends on the job, because nodes can be shared
export NO_PROXY=localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY} no_proxy=localhost,127.0.0.1${no_proxy:+,$no_proxy}

######## 2. Installation: only what is missing
conda_install() {   # conda_install FOLDER PACKAGE...
    local folder=$1 tmp=$SITE_DIR/mamba; shift
    mkdir -p "$tmp"
    curl -fsSL https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.10.0-1.tar.bz2 -o "$tmp/m.tar.bz2"
    python -c "import sys, tarfile; tarfile.open(sys.argv[1]).extract('bin/micromamba', sys.argv[2])" "$tmp/m.tar.bz2" "$tmp"
    MAMBA_ROOT_PREFIX=$tmp "$tmp/bin/micromamba" create -y -q -p "$folder" --override-channels -c conda-forge "$@"
    rm -rf "$tmp"
}

browser_works() {
    python -c "
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    page = p.chromium.launch().new_page()
    page.set_content('<h1>ok</h1>')
    page.screenshot()"
}

install_browser() {
    playwright install chromium ||   # second address, in case the old one is closed
        PLAYWRIGHT_DOWNLOAD_HOST=https://cdn.playwright.dev/dbazure/download/playwright playwright install chromium
    browser_works 2>/dev/null && return
    echo "Adding the system libraries that the browser needs..."
    local chrome libs=$TOOLS_DIR/browser-libs
    chrome=$(python -c "
from playwright.sync_api import sync_playwright
with sync_playwright() as p: print(p.chromium.executable_path)")
    if [ ! -f "$libs/done" ]; then
        conda_install "$libs" nss nspr atk-1.0 at-spi2-atk at-spi2-core libcups libdrm libgbm libxkbcommon dbus expat glib pango cairo alsa-lib \
            xorg-libx11 xorg-libxcomposite xorg-libxdamage xorg-libxext xorg-libxfixes xorg-libxrandr libxcb \
            fontconfig fonts-conda-forge
        touch "$libs/done"
    fi
    [ -f "$chrome.bin" ] || mv "$chrome" "$chrome.bin"
    cat > "$chrome" <<WRAP
#!/bin/bash
export LD_LIBRARY_PATH="$libs/lib" FONTCONFIG_PATH="$libs/etc/fonts"
exec "$chrome.bin" "\$@"
WRAP
    chmod +x "$chrome"
    browser_works
}

download() {   # download FILE REPOSITORY
    [ ! -f "$1" ] || return 0
    echo "Downloading $(basename "$1")..."
    curl -fsSL -C - -o "$1.part" "https://huggingface.co/$2/resolve/main/$(basename "$1")"
    mv "$1.part" "$1"
}

install() {
    [ -d "$ENV_DIR" ] || python -m venv "$ENV_DIR"
    source "$ENV_DIR/bin/activate"
    python -c "import browsergym.core, openai, yaml, nltk; nltk.data.find('tokenizers/punkt_tab')" 2>/dev/null || {
        echo "Installing the Python packages..."
        pip install -q -r requirements.txt
        python -c "import nltk; nltk.download('punkt_tab', raise_on_error=True)"
    }
    browser_works 2>/dev/null || install_browser
    if [ ! -x "$LLAMA_SERVER" ]; then
        echo "Installing llama.cpp..."
        conda_install "$TOOLS_DIR/llama" "llama.cpp=13751=cuda129*" cuda-version=12
    fi
    local role file repository
    while read -r role file repository; do
        MODEL_FILE[$role]=$file
        [[ " $ROLES scorer " != *" $role "* ]] || download "$TOOLS_DIR/$file" "$repository"
    done < <(python -m workflow_agent.config)
    [ -n "${MODEL_FILE[scorer]:-}" ] || { echo "config.yml cannot be read." >&2; exit 1; }
    [ -n "$ROLES" ] || return 0   # --rescore: the site is not needed
    if [ ! -f "$SITE_IMAGE" ]; then
        echo "Downloading the site..."
        mkdir -p "$SITE_DIR/tmp"
        APPTAINER_CACHEDIR=$SITE_DIR/cache APPTAINER_TMPDIR=$SITE_DIR/tmp apptainer build --fix-perms "$SITE_DIR/site.sif" "$IMAGE"
        cp "$SITE_DIR/site.sif" "$SITE_IMAGE.part" && mv "$SITE_IMAGE.part" "$SITE_IMAGE"
        rm -rf "$SITE_DIR/tmp" "$SITE_DIR/cache" "$SITE_DIR/site.sif"
    fi
}

######## 3. The site, without Docker or administrator rights
MYSQL=$((PORT + 1)) REDIS=$((PORT + 2)) SEARCH=$((PORT + 3))   # visible from this machine only, like the site

configure_site() {
    mkdir -p "$RUN" "$LIVE/run/mysqld"
    cp "$LIVE/etc/nginx/fastcgi_params" "$RUN/"
    sed -i "s/'host' => '[^']*'/'host' => '127.0.0.1:$MYSQL'/; s/'port' => '6379'/'port' => '$REDIS'/" \
        "$LIVE/var/www/magento2/app/etc/env.php"
    cat > "$RUN/php.conf" <<CONF
[global]
error_log = /run/awm/php.log
[www]
listen = /run/awm/php.sock
pm = static
pm.max_children = 4
clear_env = no
php_value[memory_limit] = 2G
CONF
    cat > "$RUN/nginx.conf" <<CONF
worker_processes 2;
pid /run/awm/nginx.pid;
error_log /run/awm/nginx.log;
events { worker_connections 256; }
http {
  include /etc/nginx/mime.types;
  access_log off;
  client_body_temp_path /run/awm/body;
  fastcgi_temp_path /run/awm/fastcgi;
  proxy_temp_path /run/awm/proxy;
  uwsgi_temp_path /run/awm/uwsgi;
  scgi_temp_path /run/awm/scgi;
  fastcgi_buffers 16 32k;
  fastcgi_buffer_size 64k;
  upstream fastcgi_backend { server unix:/run/awm/php.sock; }
  server {
    listen 127.0.0.1:$PORT;
    set \$MAGE_ROOT /var/www/magento2;
    include /var/www/magento2/nginx.conf.sample;
  }
}
CONF
    cat > "$RUN/start.sh" <<CONF
cd /run/awm
sql() { mysql -h127.0.0.1 -P$MYSQL -umagentouser -pMyPassword magentodb -e "\$1"; }
mysqld --datadir=/var/lib/mysql --port=$MYSQL --bind-address=127.0.0.1 --socket=/run/mysqld/mysqld.sock > mysql.log 2>&1 &
redis-server --port $REDIS --bind 127.0.0.1 --save "" --daemonize yes --dir /run/awm > redis.log
ES_JAVA_HOME=/usr ES_JAVA_OPTS="-Xms512m -Xmx512m" elasticsearch -d -p /run/awm/es.pid -E http.port=$SEARCH \
  -E transport.port=$((PORT + 4)) -E network.host=127.0.0.1 -E discovery.type=single-node \
  -E cluster.routing.allocation.disk.threshold_enabled=false > es.log 2>&1
for i in \$(seq 90); do sql "select 1" >/dev/null 2>&1 && break; sleep 1; done
set -e
sql "UPDATE core_config_data SET value='http://localhost:$PORT/' WHERE path IN ('web/unsecure/base_url','web/secure/base_url');
  INSERT INTO core_config_data (scope, scope_id, path, value) VALUES
    ('default', 0, 'catalog/search/engine', 'opensearch'),
    ('default', 0, 'catalog/search/opensearch_server_hostname', '127.0.0.1'),
    ('default', 0, 'catalog/search/opensearch_server_port', '$SEARCH')
  ON DUPLICATE KEY UPDATE value = VALUES(value);"
php-fpm --daemonize --fpm-config /run/awm/php.conf
nginx -c /run/awm/nginx.conf -g "daemon on;"
CONF
}

start_site() {
    for port in $PORT $MYSQL $REDIS $SEARCH $((PORT + 4)); do
        (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null && { echo "Port $port is already used on this node." >&2; exit 1; }
    done
    echo "Unpacking a clean site..."
    apptainer build --sandbox "$LIVE" "$SITE_IMAGE" 2>"$SITE_DIR/build.log" || { cat "$SITE_DIR/build.log" >&2; exit 1; }
    chmod -R u+rwX "$LIVE"
    configure_site
    apptainer instance start --writable --contain --cleanenv --no-home "$LIVE" "$NAME" >/dev/null 2>"$SITE_DIR/instance.log" ||
        { cat "$SITE_DIR/instance.log" >&2; exit 1; }
    apptainer exec --cleanenv "instance://$NAME" sh /run/awm/start.sh > "$SITE_DIR/start.log" 2>&1 || { cat "$SITE_DIR/start.log" >&2; exit 1; }
    # The first pages are slow: they fill the caches.
    for _ in $(seq 20); do
        curl -fsL -o /dev/null -m 120 "http://localhost:$PORT/" && curl -fsL -o /dev/null -m 120 "http://localhost:$PORT/admin" &&
            { echo "Ready on $(hostname), at http://localhost:$PORT"; return; }
        sleep 3
    done
    echo "The site does not answer." >&2; tail -n 20 "$RUN"/*.log >&2
    exit 1
}

stop_site() { apptainer instance stop "$NAME" >/dev/null 2>&1 || true; }

######## 4. The job
declare -A MODEL_FILE=() MODEL_URL=()   # role -> file, file -> address of its server
MODELS=()                               # the servers that are running

# The models this job needs before the scorer.
MEMORY=lm JUDGE=model ROLES=agent previous=""
for arg in "$@"; do
    case "$previous" in --memory) MEMORY=$arg ;; --judge) JUDGE=$arg ;; esac
    previous=$arg
done
[ "$MEMORY" != lm ] || ROLES+=" workflows"
[ "$MEMORY" = none ] || [ "$JUDGE" != model ] || ROLES+=" judge"
[[ " $* " != *" --rescore "* ]] || ROLES=""

start_model() {   # start_model ROLE: roles with the same file share one server
    local file=${MODEL_FILE[$1]} name log
    if [ -z "${MODEL_URL[$file]:-}" ]; then
        name=${file%.gguf} log=llama_${SLURM_JOB_ID}_${file%.gguf}.log
        "$LLAMA_SERVER" -m "$TOOLS_DIR/$file" --alias "$name" -c "$(python -m workflow_agent.config context_tokens)" \
            -np 1 -ngl 99 --device CUDA0 --cache-ram 2048 --host 127.0.0.1 --port "$MODEL_PORT" > "$log" 2>&1 &
        MODELS+=($!)
        for _ in $(seq 300); do
            curl -fs -o /dev/null "http://127.0.0.1:$MODEL_PORT/health" && break
            kill -0 "${MODELS[-1]}" 2>/dev/null || break
            sleep 2
        done
        curl -fs -o /dev/null "http://127.0.0.1:$MODEL_PORT/health" || { echo "$name did not start; see $log" >&2; exit 1; }
        echo "$name is ready"
        MODEL_URL[$file]=http://127.0.0.1:$MODEL_PORT/v1
        MODEL_PORT=$((MODEL_PORT + 1))
    fi
    export "${1^^}_BASE_URL=${MODEL_URL[$file]}"
}

stop_models() {
    [ ${#MODELS[@]} -eq 0 ] || { kill "${MODELS[@]}" 2>/dev/null || true; wait "${MODELS[@]}" 2>/dev/null || true; }
    MODELS=() MODEL_URL=()
}

cleanup() {
    stop_models
    stop_site
    rm -rf "$SITE_DIR"
}
trap cleanup EXIT

echo "Job $SLURM_JOB_ID (cms) started on $(hostname) at $(date)"
nvidia-smi
mkdir -p "$TOOLS_DIR" "$SITE_DIR" && chmod 700 "$SITE_DIR"
exec 9> "$TOOLS_DIR/install.lock"
# If several jobs start together, only one installs at a time.
flock -n 9 || { echo "Another job is installing: waiting for it..."; flock 9; }
install
exec 9>&-

if [ -n "$ROLES" ]; then
    start_site
    for role in $ROLES; do start_model "$role"; done
    python -u run.py --website "$SITE" "$@"
    stop_models
fi

# Every result of this site gets the same scorer. Answers that it has already scored are skipped.
echo "Final scores"
start_model scorer
python -u run.py --website "$SITE" --rescore
echo "Job finished at $(date)"
