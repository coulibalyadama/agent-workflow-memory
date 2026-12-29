#!/usr/bin/env bash
# The WebArena Reddit site without Docker or administrator rights (Singularity).
#   bash slurm/reddit_singularity.sh start    clean site: run it before every full experiment
#   bash slurm/reddit_singularity.sh resume   start again, keeping the changes made by the tasks
#   bash slurm/reddit_singularity.sh stop
# Uses about 20 GB on the machine's local disk (SITE_DIR). The first start downloads 4.6 GB.
set -euo pipefail
command -v singularity >/dev/null || singularity() { apptainer "$@"; }   # same program, new name
IMAGE=docker://am1n3e/webarena-verified-reddit:0.1.0
SITE_IMAGE=${SITE_IMAGE:-}   # the same image, already downloaded (used by the Slurm jobs)
SITE_DIR=${SITE_DIR:-/tmp/$USER-webarena}
PORT=${PORT:-9999}      # the website; the database uses PORT+1. Both are visible from this machine only.
NAME=awm-reddit
CLEAN=$SITE_DIR/clean LIVE=$SITE_DIR/live

stop() {
    if [ -n "$(singularity instance list 2>/dev/null | awk -v name="$NAME" '$1 == name')" ]; then
        # Close the database properly before stopping the container.
        singularity exec "instance://$NAME" pg_ctl -D /usr/local/pgsql/data -m fast -w stop >/dev/null 2>&1 || true
        singularity instance stop "$NAME" >/dev/null 2>&1
    fi
}

configure() {
    mkdir -p "$LIVE/run/awm" "$LIVE/run/postgresql"
    cat > "$LIVE/run/awm/php.conf" <<CONF
[global]
error_log = /run/awm/php.log
[www]
listen = /run/awm/php.sock
pm = static
pm.max_children = 4
clear_env = no
php_value[memory_limit] = 2G
CONF
    cat > "$LIVE/run/awm/nginx.conf" <<CONF
worker_processes 2;
pid /run/awm/nginx.pid;
error_log /run/awm/nginx.log;
events { worker_connections 256; }
http {
  include /etc/nginx/mime.types;
  access_log off;
  client_max_body_size 50m;
  client_body_temp_path /run/awm/body;
  fastcgi_temp_path /run/awm/fastcgi;
  proxy_temp_path /run/awm/proxy;
  uwsgi_temp_path /run/awm/uwsgi;
  scgi_temp_path /run/awm/scgi;
  server {
    listen 127.0.0.1:$PORT;
    root /var/www/html/public;
    location / { try_files \$uri /index.php\$is_args\$args; }
    location ~ ^/index\.php(/|\$) {
      fastcgi_pass unix:/run/awm/php.sock;
      fastcgi_split_path_info ^(.+\.php)(/.*)\$;
      include /etc/nginx/fastcgi_params;
      fastcgi_param APP_ENV prod;
      fastcgi_param DATABASE_URL "pgsql://postmill:postmill@127.0.0.1:$((PORT + 1))/postmill?serverVersion=14.7";
      fastcgi_param SCRIPT_FILENAME \$realpath_root\$fastcgi_script_name;
      fastcgi_param DOCUMENT_ROOT \$realpath_root;
      internal;
    }
    location ~ \.php\$ { return 404; }
  }
}
CONF
    cat > "$LIVE/run/awm/start.sh" <<CONF
set -e
rm -f /usr/local/pgsql/data/postmaster.pid
pg_ctl -D /usr/local/pgsql/data -l /run/awm/postgres.log -w -t 120 \
  -o "-p $((PORT + 1)) -c listen_addresses=127.0.0.1 -c unix_socket_directories=/run/postgresql" start
php-fpm --daemonize --fpm-config /run/awm/php.conf
nginx -c /run/awm/nginx.conf -g "daemon on;"
CONF
}

start() {
    if curl -s -o /dev/null -m 3 "http://127.0.0.1:$PORT"; then
        echo "Port $PORT is already used on this machine; choose another one: PORT=12345 $0 ..." >&2
        exit 1
    fi
    configure
    singularity instance start --writable --contain --cleanenv --no-home "$LIVE" "$NAME" >/dev/null 2>"$SITE_DIR/singularity.log" ||
        { cat "$SITE_DIR/singularity.log" >&2; exit 1; }
    singularity exec "instance://$NAME" sh /run/awm/start.sh > "$SITE_DIR/start.log" 2>&1 || { cat "$SITE_DIR/start.log" >&2; stop; exit 1; }
    for _ in $(seq 60); do
        if curl -fs -o /dev/null -m 30 "http://127.0.0.1:$PORT"; then
            echo "Ready on $(hostname), at http://localhost:$PORT"
            return
        fi
        sleep 1
    done
    echo "The site does not answer; see the logs in $LIVE/run/awm" >&2
    exit 1
}

case "${1:-}" in
    start)
        stop
        mkdir -p "$SITE_DIR" && chmod 700 "$SITE_DIR"
        if [ -n "$SITE_IMAGE" ]; then
            echo "Unpacking a clean site..."
            rm -rf "$LIVE"
            singularity build --sandbox "$LIVE" "$SITE_IMAGE" 2>"$SITE_DIR/singularity.log" ||
                { cat "$SITE_DIR/singularity.log" >&2; exit 1; }
            chmod -R u+rwX "$LIVE"
            start
            exit
        fi
        if [ ! -d "$CLEAN" ]; then
            export SINGULARITY_CACHEDIR=$SITE_DIR/cache SINGULARITY_TMPDIR=$SITE_DIR/tmp
            rm -rf "$CLEAN.part" && mkdir -p "$SINGULARITY_TMPDIR"
            singularity build --sandbox "$CLEAN.part" "$IMAGE"
            chmod -R u+rwX "$CLEAN.part"  # otherwise some folders cannot be deleted later
            mv "$CLEAN.part" "$CLEAN"
            rm -rf "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR"
        fi
        echo "Copying a clean site..."
        rm -rf "$LIVE" && cp -a "$CLEAN" "$LIVE"
        start ;;
    resume) stop; [ -d "$LIVE" ] || { echo "Nothing to resume; use: $0 start" >&2; exit 1; }; start ;;
    stop)
        if [ -n "$(singularity instance list 2>/dev/null | awk -v name="$NAME" '$1 == name')" ]; then
            stop; echo "Stopped on $(hostname)."
        else
            echo "The site is not running on $(hostname). Run this on the machine where you started it."
        fi ;;
    *) sed -n '2,6p' "$0"; exit 1 ;;
esac
