import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

import dengine.bin.simulation as simulation

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / 'examples' / 'LabelFlip'
UNBALANCED = 'Unbalanced Corruption,DecAvg,CNNMnist'
BALANCED = 'Balanced Corruption,DecAvg,CNNMnist'


def _load_labelflip_main():
    # main.py imports `corruption` as a top-level module, as when run from its folder
    if str(EXAMPLE_DIR) not in sys.path:
        sys.path.insert(0, str(EXAMPLE_DIR))
    spec = importlib.util.spec_from_file_location('labelflip_main', EXAMPLE_DIR / 'main.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LABELFLIP = _load_labelflip_main()
CORRUPTION = sys.modules['corruption']


class EngineStub:
    """Stands in for dengine's load_engine: records configurations, trains nothing."""

    def __init__(self, error=None):
        self.error = error
        self.loaded = []
        self.ran = []

    def load_engine(self, args, cfg, *_, **__):
        self.loaded.append(cfg)
        if self.error is not None:
            raise self.error
        engine = MagicMock()
        engine.run.side_effect = lambda: self.ran.append(cfg.name)
        return engine


def run_main(*argv, stub=None):
    stub = stub or EngineStub()
    with tempfile.TemporaryDirectory() as output_directory:
        argv = ['main.py', '--seed', '123', '--gpu', '-1', '--output_directory', output_directory, *argv]
        with (
            patch.object(sys, 'argv', argv),
            patch.object(simulation, 'load_engine', stub.load_engine),
            patch.object(LABELFLIP, 'load_engine', stub.load_engine, create=True),
        ):
            LABELFLIP.main()
    return stub


class TestLabelFlipMain(unittest.TestCase):
    def test_runs_both_configurations_in_order(self):
        stub = run_main()
        self.assertEqual(stub.ran, [UNBALANCED, BALANCED])

    def test_sanity_check_loads_every_configuration_without_training(self):
        stub = run_main('--sanity_check')
        self.assertEqual([cfg.name for cfg in stub.loaded], [UNBALANCED, BALANCED])
        self.assertEqual(stub.ran, [])

    def test_keyboard_interrupt_stops_all_configurations(self):
        stub = EngineStub()
        original = stub.load_engine

        def interrupted_engine(*args, **kwargs):
            engine = original(*args, **kwargs)
            engine.run.side_effect = KeyboardInterrupt
            return engine

        stub.load_engine = interrupted_engine
        run_main(stub=stub)
        self.assertEqual([cfg.name for cfg in stub.loaded], [UNBALANCED])

    def test_debug_runs_a_single_round_without_training_or_testing(self):
        stub = run_main('--debug')
        self.assertEqual(len(stub.loaded), 2)
        for cfg in stub.loaded:
            self.assertEqual(cfg.scenario.arguments['max_communication_rounds'], 1)
            self.assertTrue(cfg.client.arguments['debug_skip_training'])
            self.assertTrue(cfg.client.arguments['debug_skip_test'])

    def test_without_debug_runs_1000_rounds_with_training(self):
        stub = run_main()
        for cfg in stub.loaded:
            self.assertEqual(cfg.scenario.arguments['max_communication_rounds'], 1000)
            self.assertNotIn('debug_skip_training', cfg.client.arguments)
            self.assertNotIn('debug_skip_test', cfg.client.arguments)

    def test_concurrent_runs_is_not_accepted(self):
        # The flag was accepted but never read; the configurations always ran one after the other
        with self.assertRaises(SystemExit):
            run_main('--concurrent_runs', '2')

    def test_dotlist_overrides_reach_every_configuration(self):
        stub = run_main(
            'scenario.arguments.max_communication_rounds=2',
            'graph.arguments.n=10',
            'client.training_engine.arguments.lr=1e-3',
        )
        self.assertEqual(len(stub.loaded), 2)
        for cfg in stub.loaded:
            self.assertEqual(cfg.scenario.arguments['max_communication_rounds'], 2)
            self.assertEqual(cfg.graph.arguments['n'], 10)
            self.assertEqual(cfg.client.training_engine.arguments['lr'], 0.001)
            # The example's own overrides are kept
            self.assertEqual(cfg.client.training_engine.arguments['patience'], 5)
            self.assertEqual(cfg.dataset.train.target, 'load_corrupted_mnist')
            self.assertFalse(cfg.client.arguments['include_myself'])

    def test_dotlist_overrides_take_precedence_over_flags(self):
        stub = run_main(
            '--debug', '--num_parallel_clients', '4',
            'scenario.arguments.max_communication_rounds=3',
            'scenario.arguments.num_parallel_clients=2',
        )
        for cfg in stub.loaded:
            self.assertEqual(cfg.scenario.arguments['max_communication_rounds'], 3)
            self.assertEqual(cfg.scenario.arguments['num_parallel_clients'], 2)
            self.assertTrue(cfg.dataset.train.arguments['use_cache'])
            self.assertTrue(cfg.client.arguments['debug_skip_training'])

    def test_unknown_options_are_rejected(self):
        for argument in ('--not_an_option', 'graph.arguments.n'):
            with self.subTest(argument=argument), self.assertRaises(SystemExit):
                run_main(argument)

    def test_failure_names_only_the_failing_configuration(self):
        with self.assertRaises(RuntimeError) as raised:
            run_main(stub=EngineStub(error=ValueError('boom')))
        message = str(raised.exception)
        self.assertEqual(message, f'Config {UNBALANCED} failed: boom')


class TestCorruptedSupervisedDataset(unittest.TestCase):
    def setUp(self):
        data = torch.zeros(4, 1, 2, 2, dtype=torch.uint8)
        data[2:] = 255  # samples 2 and 3 are the white "4"s
        self.targets = torch.tensor([9, 9, 4, 4])
        self.data = data

    def make_dataset(self, use_cache):
        return CORRUPTION.CorruptedSupervisedDataset(
            data=self.data.clone(), targets=self.targets, use_cache=use_cache, alpha=1.0, collateral_label=4
        )

    def test_corruption_after_the_cache_is_built_is_visible(self):
        dataset = self.make_dataset(use_cache=True)
        self.assertEqual(float(dataset[0][0].max()), 0.0)  # reading a sample builds the cache
        dataset.corrupt_in_place_by_index([0])
        self.assertEqual(int(dataset.data[0].max()), 255)
        self.assertTrue(torch.equal(dataset[0][0], dataset.data[0]))

    def test_cached_and_uncached_reads_agree_after_corruption(self):
        cached, uncached = self.make_dataset(use_cache=True), self.make_dataset(use_cache=False)
        _ = cached[0], uncached[0]
        torch.manual_seed(0)
        cached.corrupt_in_place_by_index([0, 1])
        torch.manual_seed(0)
        uncached.corrupt_in_place_by_index([0, 1])
        for i in range(4):
            self.assertTrue(torch.equal(cached[i][0], uncached[i][0]))
