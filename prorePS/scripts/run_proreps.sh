#!/bin/bash
echo "============================================"
echo " SCENARIO 1: ProRePS"
echo "============================================"

export SCENARIO=prorePS
RUN_ID=${1:-1}
RESULTS_DIR="results/prorePS/run_${RUN_ID}"
mkdir -p $RESULTS_DIR

# Bersihkan state sebelumnya
docker compose down -v 2>/dev/null
docker volume prune -f 2>/dev/null

echo "[RUN] Starting containers..."
docker compose up -d

# Tunggu semua container healthy
echo "[RUN] Waiting for system ready..."
sleep 5

# Catat waktu mulai
START_TIME=$(date +%s%3N)
echo $START_TIME > $RESULTS_DIR/start_time.txt

# Jalankan degradasi di background
bash scripts/degrade.sh 500 &
DEGRADE_PID=$!

# Tunggu training selesai
echo "[RUN] Training in progress..."
while true; do
    iter=$(docker exec redis redis-cli get ps:iter \
           2>/dev/null | tr -d '\r')
    leader=$(docker exec redis redis-cli get ps:leader \
             2>/dev/null | tr -d '\r')
    status=$(docker exec redis redis-cli get ps:status \
             2>/dev/null | tr -d '\r')
    echo "  iter=$iter | leader=$leader | status=$status"
    
    if [ ! -z "$iter" ] && [ "$iter" -ge "999" ] 2>/dev/null
    then
        echo "[RUN] Training complete at iter $iter"
        break
    fi
    sleep 10
done

END_TIME=$(date +%s%3N)
echo $END_TIME > $RESULTS_DIR/end_time.txt

# Kumpulkan metrics
echo "[RUN] Collecting metrics..."
bash scripts/collect_metrics.sh $RESULTS_DIR

kill $DEGRADE_PID 2>/dev/null
docker compose down

echo "[RUN] Scenario ProRePS Run $RUN_ID complete."
echo "      Results saved to $RESULTS_DIR"
