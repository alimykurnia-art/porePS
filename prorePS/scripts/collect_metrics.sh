#!/bin/bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: bash scripts/collect_metrics.sh <results_dir>"
  exit 1
fi

RESULTS_DIR="$1"
mkdir -p "$RESULTS_DIR"

dump_list() {
  local key="$1"
  local outfile="$2"
  # Store list items as newline-delimited JSON (jsonl).
  docker exec redis redis-cli lrange "$key" 0 -1 2>/dev/null > "$outfile" || true
}

echo "[METRICS] Collecting Redis metrics into: $RESULTS_DIR"

# Parameter-server metrics
dump_list "metrics:ps_primary" "$RESULTS_DIR/metrics_ps_primary.jsonl"

# Worker metrics (docker-compose defines WORKER_ID=1..3)
dump_list "metrics:worker1" "$RESULTS_DIR/metrics_worker1.jsonl"
dump_list "metrics:worker2" "$RESULTS_DIR/metrics_worker2.jsonl"
dump_list "metrics:worker3" "$RESULTS_DIR/metrics_worker3.jsonl"

# Handover / disruption / degradation / monitor metrics
dump_list "metrics:handover_events" "$RESULTS_DIR/metrics_handover_events.jsonl"
dump_list "metrics:disruption"     "$RESULTS_DIR/metrics_disruption.jsonl"
dump_list "metrics:degrade_event"  "$RESULTS_DIR/metrics_degrade_event.jsonl"
dump_list "metrics:reputation"     "$RESULTS_DIR/metrics_reputation.jsonl"
dump_list "metrics:handover_trigger" "$RESULTS_DIR/metrics_handover_trigger.jsonl"

# Save final coordination state for quick inspection.
docker exec redis redis-cli get ps:iter 2>/dev/null | tr -d '\r' > "$RESULTS_DIR/ps_iter.txt" || true
docker exec redis redis-cli get ps:leader 2>/dev/null | tr -d '\r' > "$RESULTS_DIR/ps_leader.txt" || true
docker exec redis redis-cli get ps:status 2>/dev/null | tr -d '\r' > "$RESULTS_DIR/ps_status.txt" || true

echo "[METRICS] Done."
