from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import time

from .bfv import masked_dot


def _initialize(payload):
    import tenseal as ts
    from .runtime.data import guard_partition
    guard_partition(None)
    global context
    context = ts.context_from(payload, n_threads=1)
    if context.is_private():
        raise ValueError('Expected public BFV context')


def _load_tree(gradients, hessians):
    import tenseal as ts
    global encrypted_gradients, encrypted_hessians
    encrypted_gradients = [ts.bfv_vector_from(context, block) for block in gradients]
    encrypted_hessians = [ts.bfv_vector_from(context, block) for block in hessians]
    return time.process_time()


def _evaluate(column, degree, gradient_mask, hessian_mask):
    gradient = masked_dot(encrypted_gradients, column, degree, gradient_mask).serialize()
    hessian = masked_dot(encrypted_hessians, column, degree, hessian_mask).serialize()
    return gradient, hessian, time.process_time()


class CandidatePool:
    def __init__(self, stack, count, payload):
        self.workers = [stack.enter_context(ProcessPoolExecutor(
            max_workers=1, mp_context=get_context('spawn'), initializer=_initialize,
            initargs=(payload,))) for _ in range(count)]
        self._broadcast(time.process_time)

    def _broadcast(self, operation, *args):
        futures = [worker.submit(operation, *args) for worker in self.workers]
        self.clocks = [future.result() for future in futures]

    def load_tree(self, gradients, hessians):
        self._broadcast(_load_tree, gradients, hessians)

    def cpu_seconds(self):
        return sum(self.clocks)

    def evaluate(self, candidates, public_context, degree):
        import tenseal as ts
        pending = deque()

        def consume():
            key, worker, future = pending.popleft()
            gradient, hessian, self.clocks[worker] = future.result()
            return (*key, ts.bfv_vector_from(public_context, gradient),
                    ts.bfv_vector_from(public_context, hessian))

        for index, (key, column, gradient_mask, hessian_mask) in enumerate(candidates):
            worker = index % len(self.workers)
            future = self.workers[worker].submit(_evaluate, column, degree, gradient_mask, hessian_mask)
            pending.append((key, worker, future))
            if len(pending) >= 2 * len(self.workers):
                yield consume()
        while pending:
            yield consume()
