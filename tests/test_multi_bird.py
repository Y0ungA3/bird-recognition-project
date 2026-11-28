import unittest
from unittest.mock import patch

import torch
from PIL import Image

from multi_bird import whole_bird_indices
from predict import predict_flock


class MultiBirdTests(unittest.TestCase):
    def test_head_and_body_of_one_bird_are_counted_once(self):
        boxes = torch.tensor([[15, 85, 430, 362], [118, 81, 429, 213], [283, 80, 434, 212]])
        self.assertEqual(whole_bird_indices(boxes, torch.tensor([.92, .96, .97])), [0])

    def test_two_adjacent_birds_are_kept_over_one_enclosing_box(self):
        boxes = torch.tensor([[0, 0, 120, 60], [1, 2, 52, 58], [66, 1, 119, 59]])
        self.assertCountEqual(whole_bird_indices(boxes, torch.tensor([.96, .98, .99])), [1, 2])

    def test_small_overlapping_individual_is_kept(self):
        boxes = torch.tensor([[0, 0, 200, 200], [90, 60, 115, 100]])
        self.assertCountEqual(whole_bird_indices(boxes, torch.tensor([.98, .90])), [0, 1])

    def test_no_detection_produces_no_species(self):
        with patch('multi_bird.detect_birds', return_value=[]), patch('predict.predict_species') as classifier:
            result = predict_flock(Image.new('RGB', (60, 40)), {}, 'cpu', .5)
        classifier.assert_not_called()
        self.assertEqual((result['bird_count'], result['species_counts'], result['birds']), (0, {}, []))

    def test_two_birds_of_one_species_keep_separate_ids_and_crops(self):
        image = Image.new('RGB', (60, 40), 'white')
        boxes = [[2, 4, 12, 8], [28, 6, 20, 13]]
        detections = [dict(bbox=box, detection_score=.95) for box in boxes]
        def classify(crops, checkpoint, device):
            self.assertEqual([crop.size for crop in crops], [(12, 8), (20, 13)])
            return [[{'class': '017.Cardinal', 'score': .91}] for _ in boxes]
        with patch('multi_bird.detect_birds', return_value=detections), patch('predict.predict_species', side_effect=classify):
            result = predict_flock(image, {'config': {'margin': 0}}, 'cpu', .5)
        self.assertEqual(result['bird_count'], 2)
        self.assertEqual(result['species_counts'], {'017.Cardinal': 2})
        self.assertEqual([(b['id'], b['bbox']) for b in result['birds']], [(1, boxes[0]), (2, boxes[1])])


if __name__ == '__main__':
    unittest.main()
