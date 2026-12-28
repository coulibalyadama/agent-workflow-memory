#!/usr/bin/env bash
# Start a clean WebArena Reddit site with Docker, on port 9999. Run it before every
# full experiment: it replaces the old container, because tasks change the site.
# Without Docker, use slurm/reddit_singularity.sh.
set -euo pipefail
IMAGE=am1n3e/webarena-verified-reddit:0.1.0
NAME=awm-reddit
PORT=${PORT:-9999}

docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run --name "$NAME" -p "127.0.0.1:$PORT:80" -d "$IMAGE" >/dev/null
for _ in $(seq 60); do
    curl -fs -o /dev/null "http://localhost:$PORT" && { echo "Ready. Now run: export WA_REDDIT=http://localhost:$PORT"; exit 0; }
    sleep 2
done
echo "The site did not start; see: docker logs $NAME" >&2
exit 1
