#!/bin/bash
# Read-only check: can the Reddit site run on this cluster?
# Login node:   bash slurm/check.sh
# Compute node: srun --partition=P100 --gres=gpu:1 --time=5 bash slurm/check.sh
echo "== Node: $(hostname)"
grep PRETTY_NAME /etc/os-release
echo "== Container tools"
for tool in apptainer singularity podman docker udocker enroot; do
    command -v $tool >/dev/null && echo "$tool: $($tool --version 2>&1 | head -1)"
done
(module avail 2>&1 | grep -oiE "(apptainer|singularity|podman|udocker|enroot|charliecloud)[^ ]*" | sort -u) || echo "no container module found"
echo "== Rights needed by containers"
echo "user namespaces: $(cat /proc/sys/user/max_user_namespaces 2>/dev/null || echo unknown)"
unshare -Ur true 2>/dev/null && echo "can create one: yes" || echo "can create one: no"
grep -qs "^$(id -un):" /etc/subuid && echo "subuid range: yes" || echo "subuid range: no"
echo "== Space"
for dir in "$HOME" "${SCRATCH:-}" "${WORK:-}" "${TMPDIR:-/tmp}"; do [ -d "$dir" ] && df -h "$dir" | tail -1; done
quota -s 2>/dev/null
echo "== Internet"
for url in http://metis.lti.cs.cmu.edu/webarena-images/postmill-populated-exposed-withimg.tar https://huggingface.co https://github.com; do
    curl -sIL -m 15 -o /dev/null -w "%{http_code} %{url_effective}\n" "$url"
done
echo "Reddit image size: $(curl -sIL -m 15 http://metis.lti.cs.cmu.edu/webarena-images/postmill-populated-exposed-withimg.tar | awk 'tolower($1)=="content-length:"{s=$2} END{if (s>10^6) printf "%.0f GB", s/1e9; else print "unknown"}')"
echo "== GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "none on this node"
exit 0
