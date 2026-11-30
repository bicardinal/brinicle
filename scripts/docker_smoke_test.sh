#!/usr/bin/env bash
# End-to-end check of the brinicle Docker image through a published port
# (docker run -p), as users will run it. Needs: docker, curl, python3 with
# numpy (uses brinicle/client.py from this checkout; no extension needed).
#
#   docker build -t brinicle .
#   scripts/docker_smoke_test.sh [image]        # default image: brinicle
#
# Prints PASS/FAIL per step and writes the same to docker_smoke_test.log.
set -u

IMAGE="${1:-brinicle}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$REPO/docker_smoke_test.log"
NAME=brinicle_smoke
VOL=brinicle_smoke_data
PORT=19990
FAILED=0

exec > >(tee "$LOG") 2>&1

pass() { echo "PASS  $*"; }
fail() { echo "FAIL  $*"; FAILED=1; }

cleanup() {
	docker rm -f "$NAME" >/dev/null 2>&1
	docker volume rm "$VOL" >/dev/null 2>&1
}

wait_health() {
	for _ in $(seq 100); do
		curl -fsS -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0
		sleep 0.2
	done
	return 1
}

echo "brinicle docker smoke test, $(date -Is)"
echo "image: $IMAGE ($(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null | cut -c8-19))"
echo "docker: $(docker version -f '{{.Server.Version}}' 2>/dev/null)"
cleanup

# 1. start with a published port and a named volume (the documented setup)
if docker run -d --name "$NAME" -p "127.0.0.1:$PORT:1984" -v "$VOL:/data" "$IMAGE" >/dev/null; then
	pass "container started"
else
	fail "docker run"; exit 1
fi

# 2. reachable through the published port
if wait_health; then
	pass "health through published port: $(curl -fsS "http://127.0.0.1:$PORT/health")"
else
	fail "port $PORT not reachable from the host"
	echo "--- container log"; docker logs "$NAME" 2>&1 | tail -20
	echo "--- docker port"; docker port "$NAME"
	cleanup; exit 1
fi

# 3. API round trip with the Python client
python3 - "$PORT" "$REPO/brinicle/client.py" <<'EOF' || FAILED=1
import importlib.util, sys, time
import numpy as np

# Load the client file on its own: importing the brinicle package would need
# the compiled extension, which this check does not.
spec = importlib.util.spec_from_file_location("brinicle_client", sys.argv[2])
client = importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)
c = client.Client(f"http://127.0.0.1:{sys.argv[1]}")

def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + (f": {detail}" if detail else ""))
    if not ok:
        sys.exit(1)

rng = np.random.default_rng(0)
X = rng.standard_normal((5000, 64)).astype(np.float32)
ids = [f"v{i}" for i in range(len(X))]
c.create_index("smoke", 64, n_shards=2)
j = c.ingest("smoke", ids[:4000], X[:4000], mode="build")
check("build job", j["state"] == "done" and j["main_size"] == 4000, j)
check("search", c.search("smoke", X[123], k=1) == ["v123"])
j = c.ingest("smoke", ids[4000:], X[4000:], mode="insert")
check("insert job", j["state"] == "done", j)
check("search inserted", c.search("smoke", X[4567], k=1) == ["v4567"])
d, nf = c.delete_items("smoke", ["v1", "nope"])
check("delete", d == 1 and nf == ["nope"])
check("batch search", len(c.search_batch("smoke", X[:50], k=5)) == 50)
t = time.time(); r = c.search("smoke", X[9], k=10); lat = (time.time() - t) * 1000
check("search latency", lat < 50, f"{lat:.1f} ms")
EOF

# 4. data survives a restart, and stop is clean (SIGTERM handled)
t0=$(date +%s.%N); docker restart "$NAME" >/dev/null; t1=$(date +%s.%N)
secs=$(python3 -c "print(f'{$t1 - $t0:.1f}')")
if python3 -c "import sys; sys.exit(0 if $t1 - $t0 < 8 else 1)"; then
	pass "restart took ${secs}s (clean SIGTERM shutdown)"
else
	fail "restart took ${secs}s (stop probably hit the SIGKILL timeout)"
fi
if wait_health && curl -fsS "http://127.0.0.1:$PORT/indexes/smoke" | grep -q '"main_size"'; then
	pass "index present after restart: $(curl -fsS "http://127.0.0.1:$PORT/indexes/smoke" | head -c 200)"
else
	fail "index missing after restart"
fi

# 5. Docker's own health check
for _ in $(seq 40); do
	h=$(docker inspect -f '{{.State.Health.Status}}' "$NAME")
	[ "$h" != "starting" ] && break
	sleep 1
done
[ "$h" = "healthy" ] && pass "docker health: $h" || fail "docker health: $h"

# 6. runs as the non-root user
u=$(docker exec "$NAME" id -u)
[ "$u" = "10001" ] && pass "runs as uid $u" || fail "runs as uid $u"

cleanup
echo
if [ "$FAILED" = 0 ]; then echo "ALL PASSED"; else echo "SOME CHECKS FAILED"; fi
echo "log: $LOG"
exit "$FAILED"
