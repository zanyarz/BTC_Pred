"""Single-flight worker; publication occurs only on the serving thread."""
from concurrent.futures import ThreadPoolExecutor

class TrainingWorker:
    def __init__(self):
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.job=None
    def submit(self, fn, *args):
        if self.job is not None: return False
        self.job=self.pool.submit(fn,*args)
        return True
    def poll(self):
        if self.job is None or not self.job.done(): return None
        job,self.job=self.job,None
        return job.result()
    def close(self):
        self.pool.shutdown(wait=True)
