# tests/test_recommender.py
import unittest
from src.data_loader import load_data
from src.similarity import compute_similarity
from src.recommender import predict_recommendations  # ← THIS WAS MISSING OR WRONG


class TestRecommender(unittest.TestCase):
    def setUp(self):
        self.matrix = load_data("data/pharmacy_data.csv")
        self.sim_df = compute_similarity(self.matrix)

    def test_load_data(self):
        self.assertEqual(self.matrix.shape[0], 5)  # 5 users
        self.assertIn("Aspirin", self.matrix.columns)

    def test_similarity_values(self):
        # Similarity between user 1 and user 4 should be very high
        sim_1_4 = self.sim_df.loc[1, 4]
        self.assertGreater(sim_1_4, 0.9)

        # Self-similarity is 0 (we never set diagonal)
        self.assertEqual(self.sim_df.loc[1, 1], 0.0)

    def test_recommendations(self):
        recs = predict_recommendations(
            self.matrix, self.sim_df, user_id=1, k=3, top_n=3
        )
        self.assertTrue(len(recs) > 0)
        self.assertTrue(all(isinstance(item, str) for item, score in recs))
        self.assertTrue(all(score >= 0 for item, score in recs))

        # User 1 never bought "Cough Syrup" → it should appear in recommendations
        recommended_items = [item for item, _ in recs]
        self.assertIn("Cough Syrup", recommended_items)


if __name__ == "__main__":
    unittest.main(verbosity=2)
