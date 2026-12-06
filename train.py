"""Training loop (cross-entropy and knowledge distillation) and prediction."""
import time

import torch, torch.nn.functional as F

from config import RUNS, SR, DEV
from data import Clips, fit


@torch.no_grad()
def predict(model, clips):
    model.eval(); out = []
    for x in clips:
        with torch.autocast('cuda', torch.float16):
            out.append(model(torch.from_numpy(fit(x, max(len(x), SR)))[None].to(DEV)).float().softmax(1).cpu())
    return torch.cat(out)


def metrics(p, y):
    hit = (p.topk(3, 1).indices == y[:, None]).float()
    return {'acc': hit[:, 0].mean().item(), 'map3': (hit / torch.tensor([1., 2., 3.])).sum(1).mean().item()}


def train(model, out, a, teacher=None):
    torch.manual_seed(a.seed)
    dl = torch.utils.data.DataLoader(Clips('train', a.corrupt), a.batch, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=True, pin_memory=True)
    steps = min(len(dl), a.limit or len(dl))
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * steps, pct_start=0.1)
    scaler, val, best = torch.amp.GradScaler(), Clips('val').full(), -1
    log = open(RUNS / f'{out.stem}.log', 'a')
    for ep in range(a.epochs):
        model.train(); t0, tot = time.time(), 0.
        for i, batch in enumerate(dl):
            if i == steps: break
            w, ws, y = batch if a.corrupt > 0 else (batch[0], batch[0], batch[1])  # the teacher always hears clean w
            w, ws, y = w.to(DEV, non_blocking=True), ws.to(DEV, non_blocking=True), y.to(DEV)
            with torch.autocast('cuda', torch.float16):
                z = model(ws); loss = F.cross_entropy(z, y)
                if teacher is not None and a.alpha > 0:
                    with torch.no_grad(): zt = teacher(w)
                    kl = F.kl_div(F.log_softmax(z.float() / a.T, 1), F.log_softmax(zt.float() / a.T, 1), log_target=True, reduction='batchmean')
                    loss = (1 - a.alpha) * loss + a.alpha * a.T ** 2 * kl
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        t1 = time.time(); m = metrics(predict(model, val[0]), val[1])
        msg = f'epoch {ep + 1}/{a.epochs} loss {tot / steps:.3f} val_acc {m["acc"]:.4f} val_map3 {m["map3"]:.4f} train {t1 - t0:.0f}s val {time.time() - t1:.0f}s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GB'
        print(msg); log.write(msg + '\n'); log.flush()
        if m['acc'] > best: best = m['acc']; torch.save(model.state_dict(), out)
