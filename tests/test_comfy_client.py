import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from comfy_client import A2V_WORKFLOW, ComfyClient, ComfyError, WORKFLOW, build_workflow, validate_audio


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.template = json.loads(WORKFLOW.read_text())

    def test_i2v_keeps_two_stages_audio_and_original_template(self):
        original = json.dumps(self.template)
        graph = build_workflow(self.template, image='uploaded/reference.png', prompt='Hello',
                               seconds=5, width=288, height=512, seed=123)
        self.assertEqual(json.dumps(self.template), original)
        self.assertEqual(graph['2004']['inputs']['image'], 'uploaded/reference.png')
        self.assertEqual(graph['5512']['inputs']['value'], 5)
        self.assertEqual(graph['5517:4967']['inputs']['noise_seed'], 123)
        self.assertEqual(graph['5516:4832']['inputs']['noise_seed'], 123)
        self.assertEqual(graph['5014:4990']['inputs']['resize_type.longer_size'], 1024)
        self.assertEqual(graph['5517:4971']['class_type'], 'SamplerCustomAdvanced')
        self.assertIn('audio', graph['5518:4849']['inputs'])
        self.assertEqual(graph['5014:5561']['inputs']['expression'], '1 + floor(a*b/8)*8')

    def test_t2v_has_no_image_dependency_or_dangling_links(self):
        graph = build_workflow(self.template, image=None, prompt='A landscape', mode='t2v')
        self.assertNotIn('2004', graph)
        self.assertEqual(graph['5514:4528']['inputs']['video_latent'], ['5514:3059', 0])
        self.assertEqual(graph['5517:4969']['inputs']['video_latent'], ['5517:4975', 0])
        for node in graph.values():
            for value in node['inputs'].values():
                if isinstance(value, list):
                    self.assertIn(str(value[0]), graph)

    def test_invalid_dimensions_duration_and_audio_fps(self):
        for options in ({'seconds': 0}, {'seconds': float('nan')}, {'width': 289},
                        {'fps': 23.976}, {'fps': 0}, {'seed': -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                build_workflow(self.template, image='x.png', prompt='test', **options)

    def test_a2v_conditions_both_stages_on_input_audio_and_muxes_original(self):
        template = json.loads(A2V_WORKFLOW.read_text())
        original = json.dumps(template)
        graph = build_workflow(template, image='reference.png', audio='voice.mp3',
                               audio_start=1.5, prompt='Follow the audio', mode='a2v')
        self.assertEqual(json.dumps(template), original)
        self.assertEqual(graph['5600']['inputs']['audio'], 'voice.mp3')
        self.assertEqual(graph['5601']['inputs']['value'], 1.5)
        self.assertTrue(graph['5014:5506']['inputs']['value'])
        self.assertEqual(graph['5514:4528']['inputs']['audio_latent'], ['5514:6004', 0])
        self.assertEqual(graph['5517:6006']['inputs']['samples'], ['5514:6004', 0])
        self.assertEqual(graph['5517:4969']['inputs']['audio_latent'], ['5517:6006', 0])
        self.assertEqual(graph['5518:4849']['inputs']['audio'], ['5514:6001', 0])
        for mask in ('5514:6003', '5517:6005'):
            self.assertEqual(graph[mask]['inputs']['value'], 0)

    def test_a2v_rejects_missing_audio_wrong_workflow_and_negative_offset(self):
        template = json.loads(A2V_WORKFLOW.read_text())
        for graph, options in [
            (template, {'mode': 'a2v'}),
            (self.template, {'mode': 'a2v', 'audio': 'x.mp3'}),
            (template, {'mode': 'i2v'}),
            (template, {'mode': 'a2v', 'audio': 'x.mp3', 'audio_start': -1}),
        ]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                build_workflow(graph, image='x.png', prompt='test', **options)

    @patch('comfy_client.shutil.which', return_value='/usr/bin/ffprobe')
    @patch('comfy_client.subprocess.check_output')
    def test_audio_validation_rejects_short_segment_or_missing_stream(self, probe, which):
        with tempfile.NamedTemporaryFile() as audio:
            probe.return_value = json.dumps({'format': {'duration': '8.36'},
                                            'streams': [{'codec_type': 'audio'}]})
            self.assertEqual(validate_audio(audio.name, 1, 5), 8.36)
            with self.assertRaisesRegex(ValueError, 'segment'):
                validate_audio(audio.name, 4, 5)
            probe.return_value = json.dumps({'format': {'duration': '8.36'}, 'streams': []})
            with self.assertRaisesRegex(ValueError, 'No audio stream'):
                validate_audio(audio.name, 0, 5)


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.client = ComfyClient('http://test:8888/')

    def test_upload_uses_server_assigned_name_and_subfolder(self):
        self.client.request = Mock(return_value=Mock(json=lambda: {
            'name': 'reference (1).png', 'subfolder': 'incoming'}))
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / 'reference.png'
            image.write_bytes(b'test')
            self.assertEqual(self.client.upload(image), 'incoming/reference (1).png')

    def test_submit_reports_validation_errors(self):
        self.client.request = Mock(return_value=Mock(json=lambda: {
            'error': {'message': 'invalid prompt'}, 'node_errors': {'123': 'missing model'}}))
        with self.assertRaisesRegex(ComfyError, 'missing model'):
            self.client.submit({})
        self.assertEqual(self.client.request.call_count, 1)

    def test_execution_error_saved_before_raise(self):
        history = {'status': {'status_str': 'error', 'completed': False,
                             'messages': [['execution_error', {'exception_message': 'OOM'}]]}}
        self.client.request = Mock(return_value=Mock(json=lambda: {'job': history}))
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with self.assertRaisesRegex(ComfyError, 'OOM'):
                self.client.wait('job', out)
            self.assertEqual(json.loads((out / 'history.json').read_text()), history)

    def test_download_supports_savevideo_images_history_and_deduplicates(self):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=None)
        response.iter_content.return_value = [b'video bytes']
        self.client.request = Mock(return_value=response)
        item = {'filename': 'video.mp4', 'subfolder': 'test', 'type': 'output'}
        history = {'outputs': {'4852': {'images': [item], 'videos': [item]}}}
        with tempfile.TemporaryDirectory() as directory:
            files = self.client.download_videos(history, Path(directory))
            self.assertEqual(len(files), 1)
            self.assertEqual(files[0].read_bytes(), b'video bytes')
            self.assertEqual(self.client.request.call_args.kwargs['params'], item)

    def test_completed_without_video_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ComfyError, 'no video'):
                self.client.download_videos({'outputs': {}}, Path(directory))


if __name__ == '__main__':
    unittest.main()
