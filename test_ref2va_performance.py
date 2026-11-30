"""Contracts for independent H3 performance shots; no service, GPU or artist assets required."""
import unittest

from run_workflow import build_graph, reference_take
from episode_review import validate_proof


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

    def test_detailed_blender_view_has_its_own_slot_and_label(self):
        actor = dict(name='actor', face={'file': 'face.png'}, motion={'file': 'actor.mp4'},
                     voice={'file': 'voice.wav'}, speaking=False)
        rehearsal = dict(file='body.mp4', role_en='The actor looks toward the gown.')
        detail = dict(file='detail.mp4', role_en='a closer view of the hand and the same beads.')
        prompt = 'subject_definitions: the actor\n\nsummary: a fitting\n\ndetailed_description: she looks'
        for mode in ({}, dict(conditioning_mode='reference_only', reference_prompt=prompt)):
            with self.subTest(mode=mode):
                graph = self.graph(identity_references=[actor], performance_motion_reference=rehearsal,
                                   performance_detail_reference=detail, **mode)
                inputs = graph['8']['inputs']
                for slot, filename in enumerate(('actor.mp4', 'body.mp4', 'detail.mp4')):
                    components = inputs[f'ref_videos.ref_video_{slot}'][0]
                    loader = graph[components]['inputs']['video'][0]
                    self.assertEqual(graph[loader]['inputs']['file'], filename)
                self.assertIn('<Video 2> is the silent Blender rehearsal.', inputs['prompt'])
                self.assertIn('<Video 3> is '+detail['role_en'], inputs['prompt'])
        with self.assertRaises(ValueError):
            self.graph(performance_detail_reference=detail)

    def test_silent_blender_rehearsal_keeps_only_room_sound_and_its_performance_direction(self):
        rehearsal = dict(file='looking-at-dress.mp4', role_en='Her eyes follow the beading.')
        prompt = ('subject_definitions: the bride\n\nsummary: she studies the dress'
                  '\n\ndetailed_description: she reaches toward the beads')
        graph = self.graph(conditioning_mode='reference_only', reference_prompt=prompt,
                           performance_motion_reference=rehearsal, lock_native_ambience=True,
                           eyeline='the pearls below her right hand')
        inputs = graph['8']['inputs']
        self.assertEqual(inputs['ref_audios.ref_audio_0'], ['23', 0])
        self.assertNotIn('ref_audios.ref_audio_1', inputs)
        self.assertIn('Her eyes follow the beading.', inputs['prompt'])
        self.assertIn('neck and shoulders', inputs['prompt'])
        self.assertIn('the pearls below her right hand', inputs['prompt'])


    def test_three_visible_actors_keep_only_the_active_speaker_and_timing_guide(self):
        roles = [dict(name=name, face={'file': name + '.png'}, voice={'file': name + '.wav'},
                      speaking=name == '苏蔓') for name in ('林小满', '苏蔓', '艾米')]
        graph = self.graph(identity_references=roles, conditioning_mode='reference_only',
                           active_speaker_voices_only=True, guide_audio='timing.wav',
                           reference_prompt='subject_definitions: cast\n\nsummary: a conversation\n\ndetailed_description: Amy listens')
        inputs = graph['8']['inputs']
        bindings = [link for key, link in inputs.items() if key.startswith('ref_audios.')]
        self.assertEqual(len(bindings), 2)
        self.assertEqual(graph[bindings[1][0]]['inputs']['audio'], '苏蔓.wav')


class EyelineEvidenceTests(unittest.TestCase):
    def test_directed_shot_requires_observed_head_and_shoulder_motion(self):
        target = '小满看左下方的珠绣'
        shot = dict(path='dress.mp4', group=1, segment=1, start_frame=0, end_frame_exclusive=39)
        timeline = dict(fps=24, total_frames=39, segments=[shot])
        note = dict(path=shot['path'], used_frames=[0, 39], visual='已复放实图')
        proof = dict(fps=24, frames=39, sha256='cut', shots=[note], joins=[], checks={'picture': True})
        groups = [dict(segments=[{}])]
        validate_proof(proof, timeline, 'cut', groups=groups)
        groups[0]['segments'][0]['eyeline'] = target
        with self.assertRaises(ValueError):
            validate_proof(proof, timeline, 'cut', groups=groups)
        note['eyeline_review'] = dict(target=target, observed_target='近侧裙面',
            neck_and_shoulders='上身转向珠绣后略微俯视', head_motion='触摸时目光仍在手边')
        validate_proof(proof, timeline, 'cut', groups=groups)
        del note['eyeline_review']['neck_and_shoulders']
        with self.assertRaises(ValueError):
            validate_proof(proof, timeline, 'cut', groups=groups)
        groups[0]['segments'][0] = dict(performance_motion_reference=dict(eyeline_track=dict(target=target)))
        with self.assertRaises(ValueError):
            validate_proof(proof, timeline, 'cut', groups=groups)
        note['eyeline_review']['neck_and_shoulders'] = '目光与手指同向，肩颈自然前俯。'
        validate_proof(proof, timeline, 'cut', groups=groups)


if __name__ == '__main__':
    unittest.main()
