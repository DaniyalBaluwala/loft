"""SSD scheduler. Every SSD read in the system goes through here.

Two classes of work share one SSD:
  * KV chunk fetches (Part C): latency-critical, the answer waits for them -> priority 0
  * expert-weight loads (Part E, an MoE streaming engine such as Colibri) -> priority 1
KV fetches always jump the queue. An expert-streaming engine plugs in by registering a
loader with register_expert_loader(fn); prefetch_experts() then queues its reads behind
any pending KV fetch. For a dense model nothing is registered and only KV reads occur.
"""
import itertools
import queue
import threading
import time
from concurrent.futures import Future

KV, EXPERT = 0, 1


class SSDScheduler:
    def __init__(self, workers=4, tel=None):
        self.tel = tel
        self.q = queue.PriorityQueue()
        self.seq = itertools.count()
        self.expert_loader = None
        self.stats = {"kv_jobs": 0, "expert_jobs": 0, "kv_wait_s": 0.0, "expert_wait_s": 0.0}
        self.lock = threading.Lock()
        self.threads = [threading.Thread(target=self._worker, daemon=True) for _ in range(workers)]
        for t in self.threads:
            t.start()

    def _worker(self):
        while True:
            prio, _, t_in, fut, fn, args = self.q.get()
            wait = time.perf_counter() - t_in
            with self.lock:
                self.stats["kv_wait_s" if prio == KV else "expert_wait_s"] += wait
            if self.tel:
                self.tel.emit("sched_job", prio="kv" if prio == KV else "expert", queue_wait_ms=wait * 1e3,
                              queued=self.q.qsize())
            try:
                fut.set_result(fn(*args))
            except Exception as e:  # surface errors to the caller
                fut.set_exception(e)

    def _submit(self, prio, fn, *args):
        fut = Future()
        with self.lock:
            self.stats["kv_jobs" if prio == KV else "expert_jobs"] += 1
        self.q.put((prio, next(self.seq), time.perf_counter(), fut, fn, args))
        return fut

    def submit_kv(self, fn, *args):
        return self._submit(KV, fn, *args)

    # ------------------------------------------------ Part E hook (expert streaming)
    def register_expert_loader(self, fn):
        """fn(layer, expert_id) -> loads that expert's weights from SSD (e.g. Colibri)."""
        self.expert_loader = fn

    def prefetch_experts(self, layer, expert_ids):
        if self.expert_loader is None:
            return []
        return [self._submit(EXPERT, self.expert_loader, layer, e) for e in expert_ids]
