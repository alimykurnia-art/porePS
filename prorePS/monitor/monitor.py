import os, time, json, redis
import numpy as np

r = redis.Redis(host=os.getenv('REDIS_HOST', 'redis'),
                decode_responses=False)

SCENARIO       = os.getenv('SCENARIO', 'prorePS')
INTERVAL       = float(os.getenv('MONITOR_INTERVAL', 1))
W_CONFIRM      = int(os.getenv('W_CONFIRM', 3))
LAMBDA         = float(os.getenv('LAMBDA_DECAY', 0.85))
ALPHA          = float(os.getenv('ALPHA', 0.25))
BETA           = float(os.getenv('BETA', 0.25))
GAMMA          = float(os.getenv('GAMMA', 0.25))
DELTA          = float(os.getenv('DELTA', 0.25))
THETA_BASE     = float(os.getenv('THETA_BASE', 0.6))
TAU_MAX        = int(os.getenv('TAU_MAX', 5))

R_ema          = 1.0    # inisialisasi optimis
below_count    = 0      # consecutive intervals below θ
handover_done  = False

def compute_R(metrics_window):
    """Hitung R(t) dari window metrics terbaru PS Primary."""
    if not metrics_window:
        return 1.0

    latencies = [m['latency'] for m in metrics_window]
    errors    = [m['error']   for m in metrics_window]
    staleness = [m['staleness_ratio'] for m in metrics_window]

    # Normalisasi: latency target < 0.1s, max 1.0s
    avg_lat = np.mean(latencies)
    norm_lat = min(avg_lat / 1.0, 1.0)

    # Throughput: gradients per second
    # Estimasi dari jumlah entries per interval
    norm_tput = min(len(metrics_window) / 10.0, 1.0)

    avg_err  = np.mean(errors)
    avg_stal = np.mean(staleness)

    R = (ALPHA * (1 - norm_lat) +
         BETA  * norm_tput      +
         GAMMA * (1 - avg_err)  +
         DELTA * (1 - avg_stal))
    return float(np.clip(R, 0.0, 1.0))

def compute_theta(c_alloc=1.0, c_nominal=1.0):
    return THETA_BASE - 0.1 * (c_alloc / c_nominal)

def get_recent_metrics(n=10):
    """Ambil n metrics terbaru dari Redis."""
    raw = r.lrange('metrics:ps_primary', -n, -1)
    return [json.loads(x) for x in raw]

def trigger_handover():
    """Instruksikan PS Primary untuk memulai Phase 1."""
    r.set('ps:monitor:handover_trigger', '1')
    r.rpush('metrics:handover_trigger', json.dumps({
        'timestamp': time.time(),
        'R_ema':     R_ema,
        'iter':      int(r.get('ps:iter') or 0)
    }))
    print(f"[MONITOR] ⚡ Handover triggered! "
          f"R_ema={R_ema:.3f} < θ={theta:.3f}")

if __name__ == '__main__':
    print(f"[MONITOR] Starting. Scenario={SCENARIO}, "
          f"θ_base={THETA_BASE}, W_confirm={W_CONFIRM}")
    
    # Tunggu PS Primary aktif
    while not r.get('ps:status'):
        time.sleep(0.5)

    while not handover_done:
        time.sleep(INTERVAL)

        if SCENARIO != 'prorePS':
            continue  # Monitor hanya aktif di skenario ProRePS

        metrics = get_recent_metrics(10)
        if not metrics:
            continue

        # Hitung R(t) dan update EMA
        R_t = compute_R(metrics)
        R_ema = LAMBDA * R_ema + (1 - LAMBDA) * R_t

        # Adaptive theta
        theta = compute_theta()

        # Log reputation score
        r.rpush('metrics:reputation', json.dumps({
            'timestamp': time.time(),
            'R_t':       round(R_t, 4),
            'R_ema':     round(R_ema, 4),
            'theta':     round(theta, 4),
            'iter':      int(r.get('ps:iter') or 0)
        }))

        print(f"[MONITOR] iter={int(r.get('ps:iter') or 0)}, "
              f"R(t)={R_t:.3f}, R_ema={R_ema:.3f}, θ={theta:.3f}")

        # Cek trigger condition
        if R_ema < theta:
            below_count += 1
            print(f"[MONITOR] Below θ: {below_count}/{W_CONFIRM}")
            if below_count >= W_CONFIRM:
                trigger_handover()
                handover_done = True
        else:
            below_count = 0  # reset jika naik kembali
