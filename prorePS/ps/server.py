import os, time, json, hashlib, redis, torch, numpy as np
from model import SimpleCNN

r = redis.Redis(host=os.getenv('REDIS_HOST', 'redis'), 
                decode_responses=False)

ROLE          = os.getenv('ROLE', 'primary')
TAU_MAX       = int(os.getenv('TAU_MAX', 5))
SCENARIO      = os.getenv('SCENARIO', 'prorePS')
TOTAL_ITER    = int(os.getenv('TOTAL_ITERATIONS', 1000))

model = SimpleCNN()
params = {k: v.numpy() for k, v in model.state_dict().items()}

# ── Inisialisasi state di Redis ──────────────────────────────
def init_primary():
    pipe = r.pipeline()
    pipe.set('ps:status', 'ACTIVE')
    pipe.set('ps:leader', 'ps-primary')
    pipe.set('ps:iter', 0)
    # Tulis parameter awal
    for key, val in params.items():
        pipe.set(f'params:{key}', val.tobytes())
    pipe.execute()
    print(f"[PS-{ROLE.upper()}] Initialized. Status: ACTIVE")

def init_backup():
    # Backup subscribe ke leader:announce
    pubsub = r.pubsub()
    pubsub.subscribe('leader:announce')
    print(f"[PS-BACKUP] Waiting for handover announcement...")
    return pubsub

# ── Fungsi agregasi gradients ────────────────────────────────
def aggregate_gradients(iteration):
    t_start = time.time()
    gradients = []
    timeout   = time.time() + 5.0  # tunggu max 5 detik

    while len(gradients) < 3 and time.time() < timeout:
        for wid in range(1, 4):
            grad_key = f'grad:worker{wid}:iter{iteration}'
            data = r.get(grad_key)
            if data:
                grad = np.frombuffer(data, dtype=np.float32)
                gradients.append(grad)
                r.delete(grad_key)
        time.sleep(0.01)

    if not gradients:
        return None, time.time() - t_start, True  # error

    # Rata-rata gradients
    avg_grad = np.mean(gradients, axis=0)
    latency  = time.time() - t_start
    return avg_grad, latency, False

# ── Update parameter ─────────────────────────────────────────
def update_params(avg_grad, lr=0.01):
    flat_params = np.concatenate(
        [v.flatten() for v in params.values()]
    )
    flat_params -= lr * avg_grad

    # Reshape kembali
    idx = 0
    pipe = r.pipeline()
    for key, val in params.items():
        size = val.size
        params[key] = flat_params[idx:idx+size].reshape(val.shape)
        pipe.set(f'params:{key}', params[key].tobytes())
        idx += size
    pipe.execute()

# ── Metrics logging ─────────────────────────────────────────
def log_metrics(iteration, latency, error, staleness_ratio):
    entry = {
        'iter':     iteration,
        'latency':  round(latency, 4),
        'error':    int(error),
        'staleness_ratio': round(staleness_ratio, 4),
        'timestamp': time.time()
    }
    r.rpush('metrics:ps_primary', json.dumps(entry))
    r.set('ps:iter', iteration)

# ── Phase 1: Parameter Snapshot ─────────────────────────────
def write_snapshot(iteration):
    pipe = r.pipeline()
    snap_data = {}
    for key, val in params.items():
        snap_data[key] = val.tobytes()
        pipe.set(f'snapshot:params:{key}', val.tobytes())

    # Hitung checksum
    all_bytes = b''.join(snap_data.values())
    checksum  = hashlib.sha256(all_bytes).hexdigest()

    wal_entry = json.dumps({
        'version_id':     f'v{iteration}',
        'iteration_index': iteration,
        'checksum':        checksum,
        'timestamp':       time.time()
    })
    pipe.rpush('wal:log', wal_entry)
    pipe.set('ps:status', 'HANDOVER_PENDING')
    pipe.execute()
    print(f"[PS-PRIMARY] Snapshot written at iter {iteration}. "
          f"Checksum: {checksum[:8]}...")
    return checksum, iteration

# ── Phase 2: Lock Transfer ───────────────────────────────────
def transfer_lock(snap_iter, checksum):
    # Atomic SET NX
    acquired = r.set('leader:lock', 'ps-backup', 
                      nx=True, ex=10)
    if acquired:
        announce = json.dumps({
            'new_leader':       'ps-backup',
            'snapshot_version': f'v{snap_iter}',
            'snapshot_iter':     snap_iter,
            'checksum':          checksum,
            'timestamp':         time.time()
        })
        r.publish('leader:announce', announce)
        r.set('ps:leader', 'ps-backup')
        r.set('ps:status', 'STANDBY')
        print(f"[PS-PRIMARY] Lock transferred. Now STANDBY.")
        return True
    return False

# ── PS Backup: Phase 3 Verification ─────────────────────────
def backup_verify_and_serve(pubsub):
    for msg in pubsub.listen():
        if msg['type'] != 'message':
            continue

        ann = json.loads(msg['data'])
        snap_iter = ann['snapshot_iter']
        expected_checksum = ann['checksum']
        print(f"[PS-BACKUP] Received handover. "
              f"Snapshot iter: {snap_iter}")

        # Load snapshot
        loaded = {}
        all_bytes = b''
        for key in params.keys():
            data = r.get(f'snapshot:params:{key}')
            loaded[key] = np.frombuffer(data, dtype=np.float32)
            all_bytes  += data

        # Verifikasi checksum
        actual_checksum = hashlib.sha256(all_bytes).hexdigest()
        assert actual_checksum == expected_checksum, \
            "CHECKSUM MISMATCH — snapshot corrupt!"

        # Hitung tau_served
        current_iter = int(r.get('ps:iter') or snap_iter)
        tau_served   = current_iter - snap_iter
        print(f"[PS-BACKUP] τ_served = {tau_served}, "
              f"τ_max = {TAU_MAX}")

        # Loop sampai tau_served <= tau_max
        while tau_served > TAU_MAX:
            print(f"[PS-BACKUP] τ_served {tau_served} > τ_max "
                  f"{TAU_MAX}. Applying WAL entries...")
            wal_entry = r.lpop('wal:log')
            if wal_entry:
                entry = json.loads(wal_entry)
                snap_iter  = entry['iteration_index']
                tau_served = int(r.get('ps:iter')) - snap_iter
            time.sleep(0.1)

        # Update params ke backup
        params.update(loaded)
        r.set('ps:status', 'ACTIVE')
        r.set('ps:leader', 'ps-backup')

        # Announce readiness ke workers
        r.publish('leader:ready', json.dumps({
            'leader':    'ps-backup',
            'iter':       snap_iter,
            'tau_served': tau_served,
            'timestamp':  time.time()
        }))
        print(f"[PS-BACKUP] Ready. τ_served={tau_served} "
              f"≤ τ_max={TAU_MAX}. Serving workers.")

        # Mulai serve workers
        run_backup_server(snap_iter)
        break

def run_backup_server(start_iter):
    iteration = start_iter
    while iteration < TOTAL_ITER:
        avg_grad, latency, error = aggregate_gradients(iteration)
        if avg_grad is not None:
            update_params(avg_grad)
            r.set('ps:iter', iteration)
        log_metrics(iteration, latency, error, 0.0)
        iteration += 1

# ── Main ─────────────────────────────────────────────────────
if __name__ == '__main__':
    if ROLE == 'primary':
        init_primary()
        iteration      = 0
        error_count    = 0
        latency_window = []

        while iteration < TOTAL_ITER:
            # Cek apakah handover sudah di-trigger oleh monitor
            status = r.get('ps:status')
            if status and status.decode() == 'HANDOVER_PENDING':
                time.sleep(0.1)
                continue
            if status and status.decode() == 'STANDBY':
                print("[PS-PRIMARY] Handed over. Exiting.")
                break

            avg_grad, latency, error = aggregate_gradients(
                iteration)
            if avg_grad is not None:
                update_params(avg_grad)
            else:
                error_count += 1

            latency_window.append(latency)
            staleness_ratio = min(
                max(0, (latency - 0.05) / 0.5), 1.0)
            log_metrics(iteration, latency, error,
                        staleness_ratio)
            iteration += 1

        print(f"[PS-PRIMARY] Completed {iteration} iterations.")

    elif ROLE == 'backup':
        pubsub = init_backup()
        if SCENARIO == 'prorePS':
            backup_verify_and_serve(pubsub)
        elif SCENARIO == 'reactive':
            # Reactive: tunggu heartbeat timeout
            last_heartbeat = time.time()
            while True:
                hb = r.get('ps:heartbeat')
                if hb:
                    last_heartbeat = float(hb)
                    r.delete('ps:heartbeat')
                if time.time() - last_heartbeat > 0.2:
                    print("[PS-BACKUP] Heartbeat timeout. "
                          "Taking over WITHOUT staleness check.")
                    r.set('ps:leader', 'ps-backup')
                    r.set('ps:status', 'ACTIVE')
                    r.publish('leader:ready', json.dumps({
                        'leader': 'ps-backup',
                        'tau_served': -1,  # tidak diverifikasi
                        'timestamp': time.time()
                    }))
                    run_backup_server(
                        int(r.get('ps:iter') or 0))
                    break
                time.sleep(0.01)
