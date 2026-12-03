import json
import unittest

from scripts.upscale_video import WORKFLOW, build_upscale_workflow, plan_chunks


class RelayWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.template = json.loads(WORKFLOW.read_text())

    def test_segment_reaches_both_frames_and_audio_without_mutating_template(self):
        original = json.dumps(self.template)
        graph = build_upscale_workflow(self.template, 'uploaded.mp4', start=2, duration=1)
        self.assertEqual(json.dumps(self.template), original)
        self.assertEqual(graph['1']['inputs']['file'], 'uploaded.mp4')
        self.assertEqual(graph['202']['inputs']['video'], ['1', 0])
        self.assertEqual(graph['108:2']['inputs']['video'], ['202', 0])
        self.assertTrue(graph['202']['inputs']['strict_duration'])
        self.assertEqual(graph['108:105']['inputs']['audio'], ['108:2', 1])
        self.assertEqual(graph['108:105']['inputs']['fps'], ['108:2', 2])
        self.assertEqual(graph['108:5']['inputs']['images'], graph['108:104']['inputs']['images'])

    def test_invalid_intervals_and_detail_rejected(self):
        for options in ({'start': -1}, {'duration': 0}, {'duration': float('nan')},
                        {'detail': -0.1}, {'detail': 1.1}, {'seed': -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                build_upscale_workflow(self.template, 'test.mp4', **options)

    def test_chunk_cores_cover_every_frame_once_with_context(self):
        chunks = plan_chunks(53, 24, overlap=3)
        self.assertEqual([c['length'] for c in chunks], [24, 24, 5])
        frames = [i for c in chunks for i in range(c['start'], c['start']+c['length'])]
        self.assertEqual(frames, list(range(53)))
        self.assertEqual(chunks[0]['window_start'], 0)
        self.assertEqual(chunks[-1]['window_end'], 53)
        for chunk in chunks:
            self.assertEqual(chunk['window_start']+chunk['trim'], chunk['start'])
            self.assertLessEqual(chunk['window_end']-chunk['window_start'], 30)

    def test_chunks_trim_context_before_encoding_and_mux_audio_only_once(self):
        graph = build_upscale_workflow(self.template, 'source.mp4', duration=1.25,
                                       trim_frames=(3, 24))
        self.assertEqual(graph['client:core']['inputs'],
                         {'image': ['108:104', 0], 'batch_index': 3, 'length': 24})
        self.assertEqual(graph['108:105']['inputs']['images'], ['client:core', 0])
        self.assertNotIn('audio', graph['108:105']['inputs'])


if __name__ == '__main__':
    unittest.main()
