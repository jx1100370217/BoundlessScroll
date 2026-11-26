"""Contracts for independent H3 performance shots; no service, GPU or artist assets required."""
import unittest

from run_workflow import build_graph, reference_take


class ReferenceOnlyTests(unittest.TestCase):
    def graph(self, **changes):
        shot = dict(num_frames=124, native_sound_reference='room.wav', guide_audio='room.wav',
                    prompt='integrated_multimodal_description: actor moves\noverall_soundscape: room',
                    identity_references=[dict(name='actor', face={'file':'face.png'},
                                               voice={'file':'voice.wav'}, speaking=False)])
        shot.update(changes)
        base = build_graph(dict(width=1088, height=1920, native_audio=True), shot,
                           'scene.png', 'last.png', 'test', 1, 10, None)
        return reference_take(base, shot)

    def test_existing_hybrid_is_unchanged(self):
        graph = self.graph()
        self.assertEqual([graph[k]['inputs']['frame_idx'] for k in ('27','28')], [0,-1])
        self.assertEqual(graph['11']['inputs']['sampler_name'], 'euler')
        self.assertEqual(graph['12']['class_type'], 'BasicScheduler')

    def test_no_timed_picture_data_and_native_sound(self):
        graph = self.graph(conditioning_mode='reference_only', reference_prompt='two actors',
                           ref_sampling='flex_renoise', lock_native_ambience=True)
        guides = [v['inputs'] for v in graph.values() if v['class_type']=='MiniMaxH3AddGuide']
        self.assertEqual(len(guides), 1)
        self.assertNotIn('image', guides[0]); self.assertIn('audio', guides[0])
        self.assertEqual(graph['8']['inputs']['ref_images.ref_image_0'], ['6',0])
        self.assertEqual(graph['8']['inputs']['prompt'], 'two actors')
        self.assertIn('ref_audios.ref_audio_1', graph['8']['inputs'])
        self.assertEqual(graph['11']['inputs']['sampler_name'], 'lcm')
        self.assertEqual(graph['12']['class_type'], 'ManualSigmas')
        sigmas = list(map(float,graph['12']['inputs']['sigmas'].split(',')))
        for sigma,t in zip(sigmas, (1,.75,.5,.25,.1,.04,0), strict=True):
            self.assertAlmostEqual(sigma,12*t/(1+11*t),places=7)
        self.assertEqual(graph['15']['inputs']['samples'],graph['22']['inputs']['samples'])
        self.assertEqual(graph['17']['inputs']['audio'],['16',1])

    def test_independent_shot_cannot_retain_timed_picture(self):
        for extra in [dict(motion_anchor={'frame':25,'image':'pose.png'}),dict(first_from_previous=True),
                      dict(lock_native_ambience=True,native_sound_reference=None)]:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.graph(conditioning_mode='reference_only', reference_prompt='two actors', **extra)

    def test_blender_keeps_actor_motion_in_separate_reference_slot(self):
        actor = dict(name='actor', face={'file': 'face.png'}, motion={'file': 'face-motion.mp4'}, speaking=False)
        rehearsal = dict(file='blocking.mp4', role_en='Light grey is the actor beside the counter.')
        graph = self.graph(identity_references=[actor], performance_motion_reference=rehearsal)
        refs = graph['8']['inputs']
        self.assertEqual(refs['ref_videos.ref_video_0'], ['101', 0])
        self.assertEqual(graph['100']['inputs']['file'], 'face-motion.mp4')
        self.assertEqual(refs['ref_videos.ref_video_1'], ['103', 0])
        self.assertEqual(graph['102']['inputs']['file'], 'blocking.mp4')
        self.assertIn('<Video 2> is the silent Blender rehearsal.', refs['prompt'])
        self.assertNotIn('ref_videos.ref_video_2', refs)
        self.assertEqual(graph['17']['inputs']['audio'], ['16', 1])

    def test_blender_alone_uses_ref2va_and_preserves_native_audio(self):
        graph = self.graph(identity_references=[], native_sound_reference=None, guide_audio=None,
                           performance_motion_reference=dict(file='empty-set.mp4', role_en='Empty room dolly.'))
        refs = graph['8']['inputs']
        self.assertEqual(refs['ref_videos.ref_video_0'], ['101', 0])
        self.assertIn('<Video 1> is the silent Blender rehearsal.', refs['prompt'])
        self.assertNotIn('<Audio 1>', refs['prompt'])
        self.assertEqual(graph['17']['inputs']['audio'], ['16', 1])


if __name__ == '__main__':
    unittest.main()
