#!/bin/bash
# Inject degradasi CPU ke ps-primary saat iterasi 500
DEGRADE_AT=${1:-500}

echo "[DEGRADE] Waiting for iteration $DEGRADE_AT..."
while true; do
    iter=$(docker exec redis redis-cli get ps:iter 2>/dev/null \
           | tr -d '\r')
    if [ ! -z "$iter" ] && [ "$iter" -ge "$DEGRADE_AT" ] \
       2>/dev/null; then
        echo "[DEGRADE] Iteration $iter reached. " \
             "Throttling ps-primary to 0.1 CPU..."
        docker update --cpus 0.1 ps-primary
        echo "[DEGRADE] Done. Timestamp: $(date +%s%3N)ms"
        # Log ke Redis
        docker exec redis redis-cli rpush metrics:degrade_event \
            "{\"iter\":$iter,\"timestamp\":$(date +%s%3N), \
              \"new_cpu\":0.1}"
        break
    fi
    sleep 0.5
done
