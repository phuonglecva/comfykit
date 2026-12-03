import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from scripts.edit_image import WORKFLOW, build_edit_workflow, download_images
from comfy_client import ComfyError


class EditWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.template = json.loads(WORKFLOW.read_text())

    def test_single_image_preserves_template_and_sampling(self):
        original = copy.deepcopy(self.template)
        graph = build_edit_workflow(self.template, 'uploaded/person.png', 'Red shirt', seed=123)
        self.assertEqual(self.template, original)
        self.assertNotIn('475', graph)
        self.assertNotIn('459:477', graph)
        self.assertNotIn('472', graph)
        self.assertEqual(graph['459:474']['inputs']['prompt'], 'Red shirt')
        self.assertEqual(graph['459:458']['inputs']['latent_image'], ['459:474', 2])
        self.assertEqual(graph['459:458']['inputs']['seed'], 123)
        self.assertEqual(graph['459:458']['inputs']['steps'], 25)
        for node in graph.values():
            for value in node['inputs'].values():
                if isinstance(value, list):
                    self.assertIn(value[0], graph)

    def test_two_images_and_explicit_dimensions(self):
        graph = build_edit_workflow(self.template, 'person.png', 'Transfer shirt',
                                    reference='shirt.png', width=512, height=768)
        self.assertEqual(graph['475']['inputs']['image'], 'shirt.png')
        self.assertEqual(graph['459:474']['inputs']['images.image_2'], ['475', 0])
        self.assertEqual(graph['459:458']['inputs']['latent_image'], ['459:456', 0])
        self.assertEqual(graph['459:456']['inputs']['height'], 768)

    def test_enhancement_receives_both_images_and_seed(self):
        for reference in (None, 'shirt.png'):
            graph = build_edit_workflow(self.template, 'person.png', 'Transfer shirt',
                                        reference=reference, enhance=True, seed=456)
            self.assertEqual(graph['459:474']['inputs']['prompt'], ['459:500', 0])
            self.assertEqual(graph['459:500']['inputs']['sampling_mode.seed'], 456)
            self.assertEqual('images.image1' in graph['459:485']['inputs'], bool(reference))

    def test_invalid_options(self):
        for options in ({'steps': 0}, {'seed': -1}, {'cfg': float('nan')},
                        {'resolution': 513}, {'width': 512},
                        {'width': 513, 'height': 512}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                build_edit_workflow(self.template, 'person.png', 'Red shirt', **options)
        with self.assertRaises(ValueError):
            build_edit_workflow(self.template, 'person.png', ' ')

    def test_download_only_saved_output(self):
        client = MagicMock()
        response = client.request.return_value.__enter__.return_value
        response.iter_content.return_value = [b'PNG bytes']
        history = {'outputs': {'461': {'images': [
            {'filename': '../../edit.png', 'subfolder': 'qwen', 'type': 'output'}]},
            'preview': {'images': [{'filename': 'preview.png', 'type': 'temp'}]}}}
        with tempfile.TemporaryDirectory() as directory:
            files = download_images(client, history, Path(directory))
            self.assertEqual(files[0].name, '01_edit.png')
            self.assertEqual(files[0].read_bytes(), b'PNG bytes')
        with self.assertRaises(ComfyError):
            download_images(client, {'outputs': {}}, Path('.'))


if __name__ == '__main__':
    unittest.main()
