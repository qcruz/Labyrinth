import unittest

import torch

from scripts.fast_wm_prep import build, sums, TokenGraphWorldModel


class Prep(unittest.TestCase):
    def test_topology(self):
        rows = [['sun','sun','moon'],['mars','venus','sun'],['🌎','moon']]
        for limits in [(1000,1000),(1000,7)]:
            graph = build(rows, limits)
            reference = build(rows, limits, fast=False)
            self.assertEqual(graph.vocab,reference.vocab)
            self.assertEqual(graph._edges,reference._edges)
            self.assertEqual(graph._token_pos_sequences,reference._token_pos_sequences)
            self.assertEqual(graph.byte_shutter.counts,reference.byte_shutter.counts)
            self.assertLessEqual(len(graph._edges),limits[1])
            restored = TokenGraphWorldModel()
            restored.load_state_dict(graph.state_dict())
            self.assertTrue(torch.equal(torch.stack(graph._nb_embedding_sum),
                                        torch.stack(restored._nb_embedding_sum)))
            restored.observe_sequence(['moon','mars'])

    def test_rebuild(self):
        graph = TokenGraphWorldModel()
        graph.observe_sequence(['a','a','b','c'])
        graph.register_prompt_tokens(['isolated'])
        graph._edges[1,2][0] = -1
        graph._rebuild_incremental_sums()
        weights = graph._nb_total_weight
        ref = torch.stack(graph._nb_embedding_sum)
        sums(graph,batch=2)
        self.assertEqual(weights,graph._nb_total_weight)
        self.assertTrue(torch.equal(ref,torch.stack(graph._nb_embedding_sum)))
