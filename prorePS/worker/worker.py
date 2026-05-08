import os, time, json, redis, numpy as np
from model import SimpleCNN
import torch, torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

r = redis.Redis(host=os.getenv('REDIS_HOST', 'redis'),
                decode_responses=False)

WORKER_ID   = int(os.getenv('WORKER_ID', 1))
SHARD_START = int(os.getenv('DATA_SHARD_START', 0))
SHARD_END   = int(os.getenv('DATA_SHARD_END', 20000))
BATCH_SIZE  = int(os.getenv('BATCH_SIZE', 64))
LR          = float(os.getenv('LEARNING_RATE', 0.01))
TOTAL_ITER  = int(os.getenv('TOTAL_ITERATIONS', 1000))
TAU_MAX     = int(os.getenv('TAU_MAX', 5))

# ── Load MNIST ───────────────────────────────────────────────
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
full_dataset = datasets.MNIST(
    '/data', train=True, download=True, transform=transform)
shard  = Subset(full_dataset, range(SHARD_START, SHARD_END))
loader = DataLoader(shard, batch_size=BATCH_SIZE, shuffle=True)

model    = SimpleCNN()
criterion = nn.CrossEntropyLoss()

def get_leader():
    leader = r.get('ps:leader')
    return leader.decode() if leader else 'ps-primary'

def pull_params(iteration):
    """Pull parameter dari PS aktif, hitung staleness."""
    ps_iter = int(r.get('ps:iter') or 0)
    tau     = iteration - ps_iter
    
    state = {}
    for key in model.state_dict().keys():
        data = r.get(f'params:{key}')
        if data:
            shape = model.state_dict()[key].shape
            arr   = np.frombuffer(data, dtype=np.float32
                                  ).reshape(shape).copy()
            state[key] = torch.tensor(arr)
    if state:
        model.load_state_dict(state)
    return tau

def push_gradient(gradient_flat, iteration):
    """Push gradient ke PS aktif."""
    r.set(f'grad:worker{WORKER_ID}:iter{iteration}',
          gradient_flat.tobytes())

def log_worker_metrics(iteration, loss, tau, latency):
    entry = {
        'worker_id': WORKER_ID,
        'iter':      iteration,
        'loss':      round(float(loss), 6),
        'tau':       tau,
        'latency':   round(latency, 4),
        'timestamp': time.time()
    }
    r.rpush(f'metrics:worker{WORKER_ID}', json.dumps(entry))

# ── Subscribe ke leader:ready untuk deteksi handover ────────
pubsub = r.pubsub()
pubsub.subscribe('leader:ready')
handover_iter = None

def check_handover():
    global handover_iter
    msg = pubsub.get_message()
    if msg and msg['type'] == 'message':
        data = json.loads(msg['data'])
        handover_iter = data.get('iter')
        tau_served    = data.get('tau_served', -1)
        print(f"[Worker-{WORKER_ID}] Handover detected at iter "
              f"{handover_iter}. τ_served={tau_served}")
        r.rpush('metrics:handover_events', json.dumps({
            'worker_id':   WORKER_ID,
            'iter':        handover_iter,
            'tau_served':  tau_served,
            'timestamp':   time.time()
        }))

# ── Training loop ────────────────────────────────────────────
if __name__ == '__main__':
    # Tunggu PS Primary siap
    while not r.get('ps:status'):
        time.sleep(0.1)
    print(f"[Worker-{WORKER_ID}] Starting training loop.")

    data_iter = iter(loader)
    for iteration in range(TOTAL_ITER):
        check_handover()

        # Cek leader:ready announcement (blocking jika handover)
        status = r.get('ps:status')
        if status and status.decode() == 'HANDOVER_PENDING':
            t_wait_start = time.time()
            while r.get('ps:status').decode() != 'ACTIVE':
                time.sleep(0.05)
            wait_time = time.time() - t_wait_start
            r.rpush('metrics:disruption', json.dumps({
                'worker_id':       WORKER_ID,
                'iter':            iteration,
                'disruption_time': round(wait_time, 4),
                'timestamp':       time.time()
            }))

        t_pull = time.time()
        tau    = pull_params(iteration)
        
        try:
            images, labels = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            images, labels = next(data_iter)

        # Forward + backward
        model.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()

        # Kumpulkan gradients
        grads = []
        for p in model.parameters():
            if p.grad is not None:
                grads.append(p.grad.numpy().flatten())
        grad_flat = np.concatenate(grads).astype(np.float32)

        t_push = time.time()
        push_gradient(grad_flat, iteration)
        latency = time.time() - t_pull

        log_worker_metrics(iteration, loss.item(), tau, latency)

        if iteration % 100 == 0:
            print(f"[Worker-{WORKER_ID}] iter={iteration}, "
                  f"loss={loss.item():.4f}, τ={tau}")
