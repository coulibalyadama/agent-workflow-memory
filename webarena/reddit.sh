#!/usr/bin/env bash
# Start a clean WebArena Reddit site on port 9999. Run it before every full
# experiment: it replaces the old container, because tasks change the site.
set -euo pipefail
IMAGE=postmill-populated-exposed-withimg
NAME=awm-forum
PORT=${PORT:-9999}

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    [ -f "$IMAGE.tar" ] || curl -fL -C - -o "$IMAGE.tar" "http://metis.lti.cs.cmu.edu/webarena-images/$IMAGE.tar"
    docker load --input "$IMAGE.tar"
fi
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run --name "$NAME" -p "$PORT:80" -d "$IMAGE" >/dev/null
for _ in $(seq 60); do
    curl -fs -o /dev/null "http://localhost:$PORT" && { echo "Ready. Now run: export WA_REDDIT=http://localhost:$PORT"; exit 0; }
    sleep 2
done
echo "The site did not start; see: docker logs $NAME" >&2
exit 1
