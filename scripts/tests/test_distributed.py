import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import errno
import socket
import tempfile
import unittest
from pathlib import Path

import torch
from torch import distributed as dist
from torch.multiprocessing import ProcessRaisedException, spawn
from torch.nn.parallel import DistributedDataParallel

from scripts.generate import seeded_noise
from scripts.models import Generator, Discriminator, initialize
from scripts.train import train_step


def worker(rank, root):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    rendezvous = (Path(root) / "rendezvous").as_uri()
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        generator = DistributedDataParallel(Generator(4, 4).apply(initialize))
        discriminator = DistributedDataParallel(Discriminator(4).apply(initialize))
        opt_g = torch.optim.Adam(generator.parameters(), lr=0.0002)
        opt_d = torch.optim.Adam(discriminator.parameters(), lr=0.0001)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        for step in range(2):
            real = torch.rand(2, 3, 64, 64, generator=torch.Generator().manual_seed(80 + rank + step))
            result = train_step(real, seeded_noise(2, 4, 42 + rank + step),
                                generator, discriminator, opt_g, opt_d, scaler)
            assert torch.isfinite(result).all()
            assert discriminator.module.training
            # Running stats may diverge per rank mid-epoch, while parameters must agree.
            for model in (generator, discriminator):
                values = torch.cat([parameter.detach().flatten() for parameter in model.parameters()])
                peers = [torch.empty_like(values) for _ in range(2)]
                dist.all_gather(peers, values)
                torch.testing.assert_close(peers[0], peers[1], atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


class DistributedTests(unittest.TestCase):
    @unittest.skipUnless(dist.is_gloo_available(), "Gloo backend unavailable")
    def test_two_cpu_ranks_with_frozen_discriminator(self):
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
        except OSError as exc:
            if exc.errno in (errno.EPERM, errno.EACCES):
                self.skipTest("Sandbox blocks loopback sockets required by Gloo")
            raise
        with tempfile.TemporaryDirectory() as temp:
            try:
                spawn(worker, args=(temp,), nprocs=2, join=True)
            except ProcessRaisedException as exc:
                message = str(exc)
                if "gloo/transport/tcp/device.cc" in message and "Operation not permitted" in message:
                    self.skipTest("Sandbox denied Gloo TCP device initialization")
                raise

    @unittest.skipUnless(torch.cuda.device_count() == 2, "requires two CUDA GPUs and Kaggle CelebA input")
    def test_kaggle_gpu_preflight(self):
        from scripts.kaggle_run import preflight
        self.assertEqual(len(preflight()["gpu_names"]), 2)
